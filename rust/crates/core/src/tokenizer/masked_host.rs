//! Host masking primitives from the tokenizer's added-token split and request
//! gap handling.
//!
//! Port of the allocator-independent host logic in
//! `zig/src/core/tokenizer/tokenizer.zig`: `validMasked` (`:55`–`:78`),
//! `encodeMaskedCounted` span validation (`:135`–`:142`) and `refuseAdded`
//! (`:176`–`:181`), plus `splitAdded` (`:379`–`:390`),
//! `splitAddedMasked` (`:392`–`:409`) and `pushAdded` (`:411`–`:438`).
//! The full tokenizer parse/model engine remains outside this module (the
//! Rust crate-backed `Tokenizer` in `tokenizer.rs` is the serving path).
//!
//! Labelled adaptations: owned `Vec` replaces Zig allocators; `split_added_masked`
//! validates its spans up front so short/overlapping spans return
//! `BadRequestSpans` instead of slicing past the text.

use super::trie::{MaskWork, Trie};
use super::unicode::{decode_at, is_space, scan};

/// A request byte span `[start, end)` (`tokenizer.zig:21  pub const Span`).
pub type Span = [usize; 2];

/// One added token's matching and strip flags (`tokenizer.zig:27` `AddedToken`,
/// fields `pushAdded` reads).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AddedToken {
    pub id: u32,
    pub lstrip: bool,
    pub rstrip: bool,
}

/// One added/text split segment (`fast_bpe.zig` `Segment`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Segment {
    pub start: usize,
    pub end: usize,
    pub id: Option<u32>,
}

/// Masking refusals (`tokenizer.zig:18` `Error` variants).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaskError {
    BadRequestSpans,
    UnsafeAddedTokenMask,
    UnsafeNormalizedAddedTokenMask,
}

/// Lossy-UTF-8 text and its request spans after offset mapping
/// (`tokenizer.zig:55` `validMasked` result).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValidMasked {
    pub text: Vec<u8>,
    pub spans: Vec<Span>,
}

/// Lossy UTF-8 replacement keeps unchanged byte offsets and marks replacements
/// that consume request bytes.
///
/// Upstream: `tokenizer.zig:55  fn validMasked`.
pub fn valid_masked(text: &[u8], spans: &[Span]) -> ValidMasked {
    if std::str::from_utf8(text).is_ok() {
        return ValidMasked {
            text: text.to_vec(),
            spans: spans.to_vec(),
        };
    }
    let mut out: Vec<u8> = Vec::new();
    let mut mapped: Vec<Span> = Vec::new();
    let mut at: usize = 0;
    let mut cursor: usize = 0;
    while at < text.len() {
        let step = scan(text, at);
        let offset = out.len();
        if step.cp.is_none() {
            out.extend_from_slice("\u{FFFD}".as_bytes());
        } else {
            out.extend_from_slice(&text[at..][..step.len]);
        }
        while cursor < spans.len() && spans[cursor][1] <= at {
            cursor += 1;
        }
        let mut j = cursor;
        while j < spans.len() && spans[j][0] < at + step.len {
            let p = spans[j];
            let from = if step.cp.is_none() {
                offset
            } else {
                offset + p[0].max(at) - at
            };
            let to = if step.cp.is_none() {
                out.len()
            } else {
                offset + p[1].min(at + step.len) - at
            };
            if let Some(last) = mapped.last_mut() {
                if last[1] >= from {
                    last[1] = last[1].max(to);
                    j += 1;
                    continue;
                }
            }
            mapped.push([from, to]);
            j += 1;
        }
        at += step.len;
    }
    ValidMasked {
        text: out,
        spans: mapped,
    }
}

/// The validation loop of `encodeMaskedCounted` (`tokenizer.zig:135`–`:142`):
/// spans must be ordered, non-empty, and inside `text_len`; each visited span
/// counts toward `work.spans` even when it is refused.
pub fn validate_spans(
    text_len: usize,
    spans: &[Span],
    mut work: Option<&mut MaskWork>,
) -> Result<(), MaskError> {
    let mut previous: usize = 0;
    for p in spans {
        if let Some(w) = work.as_deref_mut() {
            w.spans += 1;
        }
        if p[0] < previous || p[0] >= p[1] || p[1] > text_len {
            return Err(MaskError::BadRequestSpans);
        }
        previous = p[1];
    }
    Ok(())
}

/// Refuses an added id emitted from a masked gap (`tokenizer.zig:176` `refuseAdded`).
pub fn refuse_added(added_ids: &[u64], ids: &[u32]) -> Result<(), MaskError> {
    for &id in ids {
        let word = (id / 64) as usize;
        if word < added_ids.len() && added_ids[word] & (1u64 << (id % 64)) != 0 {
            return Err(MaskError::UnsafeAddedTokenMask);
        }
    }
    Ok(())
}

/// Builds the dense one-bit-per-id added table (`tokenizer.zig:531`–`:536`).
pub fn added_bits(ids: &[u32]) -> Vec<u64> {
    let Some(&max) = ids.iter().max() else {
        return Vec::new();
    };
    let size = max as usize + 1;
    let mut bits = vec![0u64; size / 64 + usize::from(size % 64 != 0)];
    for &id in ids {
        bits[(id / 64) as usize] |= 1u64 << (id % 64);
    }
    bits
}

/// Appends one added hit with `pushAdded`'s lstrip/rstrip whitespace rules
/// (`tokenizer.zig:411`–`:438`), returning the next `done` offset.
pub fn push_added(
    s: &[u8],
    added: &[AddedToken],
    start: usize,
    stop: usize,
    token: u32,
    done: usize,
    out: &mut Vec<Segment>,
) -> usize {
    let entry = &added[token as usize];
    let mut start = start;
    let mut stop = stop;
    if entry.lstrip {
        let mut k = start;
        while k > done {
            let mut c = k - 1;
            while c > 0 && s[c] & 0xC0 == 0x80 {
                c -= 1;
            }
            if !is_space(decode_at(s, c).cp) {
                break;
            }
            k = c;
        }
        start = k;
    }
    if entry.rstrip {
        while stop < s.len() {
            let d = decode_at(s, stop);
            if !is_space(d.cp) {
                break;
            }
            stop += d.len;
        }
    }
    if start > done {
        out.push(Segment {
            start: done,
            end: start,
            id: None,
        });
    }
    out.push(Segment {
        start,
        end: stop,
        id: Some(entry.id),
    });
    stop
}

/// Added-token split with tokenizers' lstrip and rstrip rules.
///
/// Upstream: `tokenizer.zig:379  fn splitAdded`.
pub fn split_added(trie: &Trie, added: &[AddedToken], s: &[u8]) -> Vec<Segment> {
    let mut out = Vec::new();
    let mut done = 0usize;
    let mut at = 0usize;
    while let Some(hit) = trie.next(s, at) {
        at = hit.end;
        done = push_added(s, added, hit.start, hit.end, hit.token, done, &mut out);
    }
    if done < s.len() {
        out.push(Segment {
            start: done,
            end: s.len(),
            id: None,
        });
    }
    out
}

/// Request spans cannot participate in an added spelling, including across
/// adjacent strings.
///
/// Upstream: `tokenizer.zig:392  fn splitAddedMasked`.
pub fn split_added_masked(
    trie: &Trie,
    added: &[AddedToken],
    s: &[u8],
    spans: &[Span],
    mut work: Option<&mut MaskWork>,
) -> Result<Vec<Segment>, MaskError> {
    validate_spans(s.len(), spans, work.as_deref_mut())?;
    let mut hits: Vec<(usize, usize, u32)> = Vec::new();
    let mut run_start = 0usize;
    for i in 0..spans.len() + 1 {
        if let Some(w) = work.as_deref_mut() {
            w.spans += 1;
        }
        let end = if i < spans.len() {
            spans[i][0]
        } else {
            s.len()
        };
        let mut at = 0usize;
        let run = &s[run_start..end];
        while let Some(hit) = trie.next_counted(run, at, work.as_deref_mut()) {
            hits.push((run_start + hit.start, run_start + hit.end, hit.token));
            at = hit.end;
        }
        if i < spans.len() {
            run_start = spans[i][1];
        }
    }
    let mut out = Vec::new();
    let mut done = 0usize;
    for (start, end, token) in hits {
        done = push_added(s, added, start, end, token, done, &mut out);
    }
    if done < s.len() {
        out.push(Segment {
            start: done,
            end: s.len(),
            id: None,
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> (Trie, Vec<AddedToken>) {
        let added = vec![
            AddedToken {
                id: 3,
                lstrip: false,
                rstrip: false,
            },
            AddedToken {
                id: 4,
                lstrip: true,
                rstrip: false,
            },
            AddedToken {
                id: 5,
                lstrip: false,
                rstrip: true,
            },
        ];
        let mut trie = Trie::default();
        trie.insert(b"<S>", 0);
        trie.insert(b"<L>", 1);
        trie.insert(b"<R>", 2);
        (trie, added)
    }

    /// Mirrors `masked_test.zig:27` "masked encode preserves benign ids and
    /// rejects every partly requested added match". The full encode is
    /// represented by the segment split: a requested spelling is never a hit,
    /// and invalid or overlapping spans are refused by name.
    #[test]
    fn masked_added_split_preserves_benign_ids_and_rejects_partial_matches() {
        let (trie, added) = fixture();
        let source = b"<S>a<S>";
        assert_eq!(
            split_added(&trie, &added, source),
            split_added_masked(&trie, &added, source, &[[3, 4]], None).unwrap()
        );
        for i in 0..3 {
            let masked = split_added_masked(&trie, &added, b"<S>", &[[i, i + 1]], None).unwrap();
            assert!(masked.iter().all(|seg| seg.id != Some(3)));
        }
        assert_eq!(
            split_added_masked(&trie, &added, b"<S>", &[[0, 1], [1, 3]], None).unwrap(),
            vec![Segment {
                start: 0,
                end: 3,
                id: None,
            }]
        );
        assert_eq!(
            split_added_masked(&trie, &added, source, &[[4, 3]], None),
            Err(MaskError::BadRequestSpans)
        );
        assert_eq!(
            split_added_masked(&trie, &added, source, &[[1, 4], [3, 5]], None),
            Err(MaskError::BadRequestSpans)
        );
        let mut work = MaskWork::default();
        assert_eq!(
            split_added_masked(&trie, &added, source, &[[1, 4], [3, 5]], Some(&mut work)),
            Err(MaskError::BadRequestSpans)
        );
        assert_eq!(work.spans, 2); // both spans are visited before the second is refused
    }

    /// Mirrors `masked_test.zig:45` "masked added matches retain lstrip and
    /// rstrip across request whitespace".
    #[test]
    fn masked_added_matches_retain_lstrip_and_rstrip_across_request_whitespace() {
        let (trie, added) = fixture();
        let source = b"a   <L>b<R>   a";
        assert_eq!(
            split_added(&trie, &added, source),
            split_added_masked(&trie, &added, source, &[[1, 4], [11, 14]], None).unwrap()
        );
        let segments =
            split_added_masked(&trie, &added, source, &[[1, 4], [11, 14]], None).unwrap();
        assert!(segments.contains(&Segment {
            start: 1,
            end: 7,
            id: Some(4),
        }));
        assert!(segments.contains(&Segment {
            start: 8,
            end: 14,
            id: Some(5),
        }));
    }

    /// Mirrors `masked_test.zig:91` "lossy UTF8 keeps its request mask while
    /// adjacent literal matches survive".
    #[test]
    fn lossy_utf8_keeps_request_mask_while_adjacent_literal_matches_survive() {
        let (trie, added) = fixture();
        let original = b"\xff<S>";
        let masked = valid_masked(original, &[[0, 1]]);
        assert_eq!(masked.text, "\u{FFFD}<S>".as_bytes());
        assert_eq!(masked.spans, vec![[0, 3]]);
        assert_eq!(
            split_added_masked(&trie, &added, &masked.text, &masked.spans, None).unwrap(),
            split_added(&trie, &added, "\u{FFFD}<S>".as_bytes())
        );
        assert_eq!(
            split_added_masked(&trie, &added, &masked.text, &masked.spans, None).unwrap(),
            vec![
                Segment {
                    start: 0,
                    end: 3,
                    id: None,
                },
                Segment {
                    start: 3,
                    end: 6,
                    id: Some(3),
                },
            ]
        );
    }

    /// Mirrors `masked_test.zig:101` "masked gaps refuse added ids emitted by
    /// WordLevel and BPE vocabulary overlap".
    #[test]
    fn masked_gaps_refuse_added_ids_from_vocabulary_overlap() {
        let bits = added_bits(&[1]);
        assert_eq!(
            refuse_added(&bits, &[1]),
            Err(MaskError::UnsafeAddedTokenMask)
        );
        assert_eq!(refuse_added(&bits, &[0]), Ok(()));
        assert_eq!(
            refuse_added(&bits, &[1, 0]),
            Err(MaskError::UnsafeAddedTokenMask)
        );
        let empty = added_bits(&[]);
        assert_eq!(refuse_added(&empty, &[0, 1, 2]), Ok(()));
    }

    /// Port-added fixture check over the byte-identical (`cmp`) copy of
    /// `zig/src/core/tokenizer/fixtures/masked_golden.txt`: all 96 golden
    /// records decode, and `valid_masked` maps their spans into the lossy text.
    #[test]
    fn masked_golden_fixture_records_map_through_valid_masked() {
        let fixture = include_str!("fixtures/masked_golden.txt");
        let mut cases = 0usize;
        for line in fixture.lines() {
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let fields: Vec<&str> = line.split(' ').collect();
            assert_eq!(fields[0], "G");
            let which: usize = fields[1].parse().unwrap();
            assert!(which < 4);
            let hex = fields[2];
            assert_eq!(hex.len() % 2, 0);
            let text: Vec<u8> = (0..hex.len() / 2)
                .map(|i| u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).unwrap())
                .collect();
            let mut spans = Vec::new();
            if fields[3] != "-" {
                for part in fields[3].split(',') {
                    let (from, to) = part.split_once('-').unwrap();
                    spans.push([from.parse().unwrap(), to.parse().unwrap()]);
                }
            }
            let masked = valid_masked(&text, &spans);
            assert!(std::str::from_utf8(&masked.text).is_ok());
            let mut previous = 0usize;
            for span in &masked.spans {
                assert!(span[0] < span[1]);
                assert!(span[0] >= previous);
                assert!(span[1] <= masked.text.len());
                previous = span[1];
            }
            cases += 1;
        }
        assert_eq!(cases, 96);
    }
}
