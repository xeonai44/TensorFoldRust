//! Unicode normalization for the tokenizer: canonical and compatibility forms
//! (UAX #15) over the Unicode 16 / normalization-version 9 tables.
//!
//! Port of `zig/src/core/tokenizer/unicode.zig` lines 101-272 (`combiningClass`,
//! `decomposition`, `composition`, `compatibility`, `decompose`, `Form`,
//! `normalize`), lines 274-300 (`appendLossy`, `appendCodepoint`) and the
//! inline walks at `unicode.zig:305`, `:325`, `:340`. The table values are in
//! `unicode_normalize_data.rs`, extracted from `unicode_data.zig:522-2966`;
//! `unicode_data.rs`'s category runs and ASCII folds are reused as-is.
//!
//! Labelled adaptations: owned `String`/`Vec` replace Zig's allocator out
//! parameters; `normalize` takes `&str` (upstream already requires valid
//! UTF-8); the stable-prefix walk is preserved but allocator scratch is not
//! observable in safe Rust.

use super::unicode::{decode_at, scan};
use super::unicode_normalize_data as data;

/// The normalization form (`unicode.zig:188` `pub const Form`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form {
    Nfc,
    Nfd,
    Nfkc,
    Nfkd,
}

impl Form {
    fn compatibility(self) -> bool {
        matches!(self, Form::Nfkc | Form::Nfkd)
    }

    fn composing(self) -> bool {
        matches!(self, Form::Nfc | Form::Nfkc)
    }
}

const S_BASE: u32 = 0xAC00;
const L_BASE: u32 = 0x1100;
const V_BASE: u32 = 0x1161;
const T_BASE: u32 = 0x11A7;
const T_COUNT: u32 = 28;
const N_COUNT: u32 = 21 * T_COUNT;
const S_COUNT: u32 = 19 * N_COUNT;

/// Canonical combining class (`unicode.zig:101` `pub fn combiningClass`).
pub fn combining_class(cp: u32) -> u8 {
    if cp < 0x300 {
        return 0;
    }
    let mut lo: usize = 0;
    let mut hi: usize = data::COMBINING.len();
    while lo < hi {
        let mid = (lo + hi) / 2;
        let run = data::COMBINING[mid];
        if cp < run[0] {
            hi = mid;
        } else if cp > run[1] {
            lo = mid + 1;
        } else {
            return run[2] as u8;
        }
    }
    0
}

fn decomposition(cp: u32) -> Option<[u32; 2]> {
    let mut lo: usize = 0;
    let mut hi: usize = data::DECOMPOSITIONS.len();
    while lo < hi {
        let mid = (lo + hi) / 2;
        let entry = data::DECOMPOSITIONS[mid];
        if cp < entry[0] {
            hi = mid;
        } else if cp > entry[0] {
            lo = mid + 1;
        } else {
            return Some([entry[1], entry[2]]);
        }
    }
    None
}

fn composition(first: u32, second: u32) -> Option<u32> {
    if (L_BASE..L_BASE + 19).contains(&first) && (V_BASE..V_BASE + 21).contains(&second) {
        return Some(S_BASE + ((first - L_BASE) * 21 + (second - V_BASE)) * T_COUNT);
    }
    if (S_BASE..S_BASE + S_COUNT).contains(&first)
        && (first - S_BASE) % T_COUNT == 0
        && second > T_BASE
        && second < T_BASE + T_COUNT
    {
        return Some(first + (second - T_BASE));
    }
    let key = (u64::from(first) << 21) | u64::from(second);
    let mut lo: usize = 0;
    let mut hi: usize = data::COMPOSITIONS.len();
    while lo < hi {
        let mid = (lo + hi) / 2;
        let entry = data::COMPOSITIONS[mid];
        let at = (u64::from(entry[0]) << 21) | u64::from(entry[1]);
        if key < at {
            hi = mid;
        } else if key > at {
            lo = mid + 1;
        } else {
            return Some(entry[2]);
        }
    }
    None
}

fn compatibility(cp: u32) -> Option<&'static [u32]> {
    let mut lo: usize = 0;
    let mut hi: usize = data::COMPATIBILITY.len();
    while lo < hi {
        let mid = (lo + hi) / 2;
        let entry = data::COMPATIBILITY[mid];
        if cp < entry[0] {
            hi = mid;
        } else if cp > entry[0] {
            lo = mid + 1;
        } else {
            let start = entry[1] as usize;
            let len = entry[2] as usize;
            return Some(&data::COMPATIBILITY_SEQUENCES[start..start + len]);
        }
    }
    None
}

#[derive(Clone, Copy, Debug)]
struct Mark {
    cp: u32,
    ccc: u8,
}

fn decompose(cp: u32, compat: bool, out: &mut Vec<Mark>) {
    if compat {
        if let Some(parts) = compatibility(cp) {
            for &part in parts {
                decompose(part, true, out);
            }
            return;
        }
    }
    if (S_BASE..S_BASE + S_COUNT).contains(&cp) {
        let index = cp - S_BASE;
        out.push(Mark {
            cp: L_BASE + index / N_COUNT,
            ccc: 0,
        });
        out.push(Mark {
            cp: V_BASE + index % N_COUNT / T_COUNT,
            ccc: 0,
        });
        if index % T_COUNT != 0 {
            out.push(Mark {
                cp: T_BASE + index % T_COUNT,
                ccc: 0,
            });
        }
    } else if let Some(parts) = decomposition(cp) {
        decompose(parts[0], compat, out);
        if parts[1] != 0 {
            decompose(parts[1], compat, out);
        }
    } else {
        out.push(Mark {
            cp,
            ccc: combining_class(cp),
        });
    }
}

/// Canonical or compatibility normalization of valid UTF-8 (UAX #15).
///
/// Upstream: `unicode.zig:191  pub fn normalize`.
pub fn normalize(text: &str, form: Form) -> String {
    // Below U+0300 every character is NFC-stable and never the second half of a
    // composition.
    let limit: u8 = if form == Form::Nfc { 0xCC } else { 0x80 };
    let bytes = text.as_bytes();
    let mut suffix = match bytes.iter().position(|&b| b >= limit) {
        Some(offset) => offset,
        None => return text.to_owned(),
    };
    // Keep the preceding starter: a combining mark can change its normalized bytes.
    if suffix > 0 {
        suffix -= 1;
        while suffix > 0 && bytes[suffix] & 0xc0 == 0x80 {
            suffix -= 1;
        }
        // The upstream loop can walk to byte zero on a leading continuation
        // byte, but valid UTF-8 never starts with one; `while` avoids wrapping.
        if bytes[suffix] & 0xc0 == 0x80 {
            suffix = 0;
        }
    }
    let mut marks: Vec<Mark> = Vec::new();
    let mut i = suffix;
    while i < bytes.len() {
        let at = decode_at(bytes, i);
        decompose(at.cp, form.compatibility(), &mut marks);
        i += at.len;
    }
    let items = &mut marks[..];
    let mut start: usize = 0;
    while start < items.len() {
        if items[start].ccc == 0 {
            start += 1;
            continue;
        }
        let mut end = start;
        while end < items.len() && items[end].ccc != 0 {
            end += 1;
        }
        // Stable insertion sort by combining class, as upstream's insertion sort.
        for i in start + 1..end {
            let mut j = i;
            while j > start && items[j - 1].ccc > items[j].ccc {
                items.swap(j - 1, j);
                j -= 1;
            }
        }
        start = end;
    }
    let mut len = items.len();
    if form.composing() && len > 0 {
        let mut starter: usize = 0;
        let mut last: u16 = if items[0].ccc == 0 { 0 } else { 256 };
        len = 1;
        for index in 1..items.len() {
            let item = items[index];
            if last < u16::from(item.ccc) || last == 0 {
                if let Some(composite) = composition(items[starter].cp, item.cp) {
                    items[starter].cp = composite;
                    continue;
                }
            }
            if item.ccc == 0 {
                starter = len;
            }
            last = u16::from(item.ccc);
            items[len] = item;
            len += 1;
        }
    }
    let mut out = String::with_capacity(text.len() + 8);
    out.push_str(&text[..suffix]);
    for item in &items[..len] {
        out.push(char::from_u32(item.cp).expect("normalization yields scalar values"));
    }
    out
}

/// Appends `bytes` as UTF-8, replacing each maximal invalid subpart with
/// U+FFFD like Rust's `from_utf8_lossy`.
///
/// Upstream: `unicode.zig:274  pub fn appendLossy` over `unicode.scan`.
pub fn append_lossy(out: &mut Vec<u8>, bytes: &[u8]) {
    if std::str::from_utf8(bytes).is_ok() {
        out.extend_from_slice(bytes);
        return;
    }
    let mut i: usize = 0;
    while i < bytes.len() {
        let step = scan(bytes, i);
        if step.cp.is_none() {
            out.extend_from_slice("\u{FFFD}".as_bytes());
        } else {
            out.extend_from_slice(&bytes[i..i + step.len]);
        }
        i += step.len;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `unicode.zig:305  test "canonical normalization"`.
    #[test]
    fn canonical_normalization() {
        let cases = [
            ("e\u{301}", "\u{E9}", "e\u{301}"),
            ("\u{1E0B}\u{323}", "\u{1E0D}\u{307}", "d\u{323}\u{307}"),
            (
                "\u{1100}\u{1161}\u{11A8}",
                "\u{AC01}",
                "\u{1100}\u{1161}\u{11A8}",
            ),
            ("\u{212B}", "\u{C5}", "A\u{30A}"),
            ("\u{301}e", "\u{301}e", "\u{301}e"),
            (
                "a\u{315}\u{300}\u{5AE}\u{300}b",
                "\u{E0}\u{5AE}\u{300}\u{315}b",
                "a\u{5AE}\u{300}\u{300}\u{315}b",
            ),
        ];
        for (input, nfc, nfd) in cases {
            assert_eq!(normalize(input, Form::Nfc), nfc);
            assert_eq!(normalize(input, Form::Nfd), nfd);
        }
    }

    /// Mirrors `unicode.zig:325` "stable prefix needs no per-codepoint scratch
    /// before a composing suffix". Labelled adaptation: safe Rust normalizes
    /// into an owned `String`, so the fixed-buffer allocator scratch assertion
    /// becomes byte equality across all four forms on an 8192-byte prefix.
    #[test]
    fn stable_prefix_before_a_composing_suffix() {
        let prefix = "x".repeat(8192);
        for (form, suffix) in [
            (Form::Nfc, "\u{E9}"),
            (Form::Nfd, "e\u{301}"),
            (Form::Nfkc, "\u{E9}"),
            (Form::Nfkd, "e\u{301}"),
        ] {
            let input = format!("{prefix}e\u{301}");
            let result = normalize(&input, form);
            assert_eq!(&result[..prefix.len()], prefix);
            assert_eq!(&result[prefix.len()..], suffix);
        }
    }

    /// Upstream: `unicode.zig:340  test "lossy UTF-8 replaces maximal subparts"`.
    #[test]
    fn lossy_utf8_replaces_maximal_subparts() {
        let mut out = Vec::new();
        append_lossy(
            &mut out,
            b"a\xF0\x9F\x98\xE4\xBD\xA0\xC0\xAF\xED\xA0\x80z\xE4",
        );
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "a\u{FFFD}\u{4F60}\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}z\u{FFFD}"
        );
    }

    /// Upstream: `unicode_nfkc_test.zig:6` "Unicode compatibility forms match
    /// the HF library on sampled compatibility mappings and composed
    /// boundaries". Fixture `fixtures/nfkc.json` is a byte-identical copy
    /// (`cmp`) of `zig/src/core/tokenizer/fixtures/nfkc.json`.
    #[test]
    fn unicode_compatibility_forms_match_hf_goldens() {
        let fixture = include_str!("fixtures/nfkc.json");
        let doc: serde_json::Value = serde_json::from_str(fixture).unwrap();
        assert_eq!(doc["normalization_version"], "9.0");
        let cases = doc["cases"].as_array().unwrap();
        assert!(!cases.is_empty());
        for case in cases {
            let input = case["input"].as_str().unwrap();
            for (form, key) in [
                (Form::Nfc, "nfc"),
                (Form::Nfd, "nfd"),
                (Form::Nfkc, "nfkc"),
                (Form::Nfkd, "nfkd"),
            ] {
                assert_eq!(
                    normalize(input, form),
                    case[key].as_str().unwrap(),
                    "input {input:?} form {key}"
                );
            }
        }
    }

    /// Upstream: `unicode_nfkc_test.zig:24` "NFKC and NFKD change and are
    /// idempotent for every compatibility-mapped code point".
    #[test]
    fn compatibility_forms_change_and_are_idempotent_for_every_mapping() {
        for entry in data::COMPATIBILITY {
            let cp = char::from_u32(entry[0]).unwrap();
            let mut buf = [0u8; 4];
            let encoded = cp.encode_utf8(&mut buf).to_owned();
            for form in [Form::Nfkc, Form::Nfkd] {
                let once = normalize(&encoded, form);
                assert_ne!(once, encoded, "dropped mapping for U+{:04X}", entry[0]);
                let twice = normalize(&once, form);
                assert_eq!(once, twice, "not idempotent for U+{:04X}", entry[0]);
            }
        }
    }
}
