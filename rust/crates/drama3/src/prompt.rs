//! Drama 3 prompt rows in the reference-bracket-v1 layout of SGLang-Omni's
//! prompt.py, each part tokenized on its own.
//!
//! Port of `zig/src/families/drama3/prompt.zig` (269 lines).

use crate::reference_cache::Frame;

pub const CODEBOOKS: usize = 10;
pub const FRAME_WIDTH: usize = 1 + CODEBOOKS;
pub const MAX_REFERENCE_SAMPLES: usize = 30 * 44100;

pub const TTS_INSTRUCTION: &str = "convert the provided text to speech";
pub const REFERENCE_INSTRUCTION: &str =
    "convert the provided text to speech reference to the following:";
const MESSAGE_END: &str = "<|im_end|>\n";
const GENERATION_START: &str = "<|im_start|>assistant\n<|voice|>";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PromptError {
    BadPrompt,
    BadReference,
    NoSemanticToken,
    EmptyReference,
    EncodeFailed,
}

impl std::fmt::Display for PromptError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            PromptError::BadPrompt => "BadPrompt",
            PromptError::BadReference => "BadReference",
            PromptError::NoSemanticToken => "NoSemanticToken",
            PromptError::EmptyReference => "EmptyReference",
            PromptError::EncodeFailed => "EncodeFailed",
        })
    }
}

impl std::error::Error for PromptError {}

pub type Result<T> = std::result::Result<T, PromptError>;

/// A reference transcript and its semantic codes [frames][10].
///
/// Upstream: `prompt.zig:12  pub const Reference`.
pub struct Reference<'a> {
    pub transcript: &'a str,
    pub codes: &'a [[i32; CODEBOOKS]],
}

/// prompt.py's UNICODE_WHITE_SPACE (the White_Space property).
fn is_white(cp: char) -> bool {
    let cp = cp as u32;
    (0x9..=0xD).contains(&cp)
        || cp == 0x20
        || cp == 0x85
        || cp == 0xA0
        || cp == 0x1680
        || (0x2000..=0x200A).contains(&cp)
        || cp == 0x2028
        || cp == 0x2029
        || cp == 0x202F
        || cp == 0x205F
        || cp == 3000
}

fn lstrip_len(s: &str) -> usize {
    let mut i: usize = 0;
    while i < s.len() {
        let Some(ch) = s[i..].chars().next() else {
            return i;
        };
        if !is_white(ch) {
            return i;
        }
        i += ch.len_utf8();
    }
    i
}

/// Length of a leading `<|speaker:N|>` tag (N digits), or 0.
fn speaker_tag(s: &str) -> usize {
    let head = "<|speaker:";
    if !s.starts_with(head) {
        return 0;
    }
    let b = s.as_bytes();
    let mut i = head.len();
    while i < b.len() && b[i].is_ascii_digit() {
        i += 1;
    }
    if i == head.len() {
        return 0;
    }
    if !s[i..].starts_with("|>") {
        return 0;
    }
    i + 2
}

/// with_speaker_tag(text, 0): tag text with speaker 0 unless a tag leads it
/// after white space.
///
/// Upstream: `prompt.zig:56  fn withSpeaker`.
#[must_use]
pub fn with_speaker(text: &str) -> String {
    if speaker_tag(&text[lstrip_len(text)..]) != 0 {
        return text.to_string();
    }
    format!("<|speaker:0|> {text}")
}

/// A reference transcript: the tag must follow "Text: " directly, so a tag
/// behind leading white space moves in front.
///
/// Upstream: `prompt.zig:62  fn refTranscript`.
#[must_use]
pub fn ref_transcript(transcript: &str) -> String {
    let tagged = with_speaker(transcript);
    let lead = lstrip_len(&tagged);
    let body = &tagged[lead..];
    let tl = speaker_tag(body);
    format!("{}{}{}", &body[..tl], &tagged[..lead], &body[tl..])
}

/// Upstream: `prompt.zig:69  pub const Built`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Built {
    pub frames: Vec<Frame>,
    /// End of the invariant reference prompt, before request text (0 without
    /// references).
    pub reference_rows: u32,
    /// Rows of the request's own text, its speaker tag included: the text's
    /// share of `frames`.
    pub text_rows: u32,
}

/// A tokenizer's two calls the prompt builder needs.
pub trait Tokenizer {
    fn special_token_id(&self, token: &str) -> Option<u32>;
    fn encode(&self, text: &str) -> Result<Vec<u32>>;
}

/// Upstream: `prompt.zig:80  pub fn build`.
///
/// # Errors
/// The prompt, reference, token or encode refusal.
pub fn build<T: Tokenizer>(
    tok: &T,
    text: &str,
    refs: &[Reference<'_>],
) -> Result<Built> {
    if text.is_empty() || text.len() > 16384 || refs.len() > 4 {
        return Err(PromptError::BadPrompt);
    }
    for r in refs {
        if r.transcript.is_empty()
            || r.transcript.len() > 4096
            || r.codes.len() > MAX_REFERENCE_SAMPLES.div_ceil(2048)
        {
            return Err(PromptError::BadReference);
        }
        for row in r.codes {
            for (i, &v) in row.iter().enumerate() {
                let limit = if i == 0 { 4096 } else { 1024 };
                if v < 0 || v >= limit {
                    return Err(PromptError::BadReference);
                }
            }
        }
    }
    let sem_begin = tok
        .special_token_id("<|semantic:0|>")
        .ok_or(PromptError::NoSemanticToken)?;
    enum Seg<'a> {
        Text(String),
        Codes(&'a [[i32; CODEBOOKS]]),
        ReferenceEnd,
    }
    let mut segs: Vec<Seg<'_>> = Vec::new();
    segs.push(Seg::Text("<|im_start|>system\n".to_string()));
    segs.push(Seg::Text(if refs.is_empty() {
        TTS_INSTRUCTION.to_string()
    } else {
        REFERENCE_INSTRUCTION.to_string()
    }));
    for (i, r) in refs.iter().enumerate() {
        if r.codes.is_empty() {
            return Err(PromptError::EmptyReference);
        }
        segs.push(Seg::Text(format!(
            "\n\n[Reference {}]\nText: {}\nSpeech: ",
            i + 1,
            ref_transcript(r.transcript)
        )));
        segs.push(Seg::Codes(r.codes));
    }
    segs.push(Seg::Text(MESSAGE_END.to_string()));
    segs.push(Seg::Text("<|im_start|>user\n".to_string()));
    segs.push(Seg::ReferenceEnd);
    let request_segment = segs.len();
    segs.push(Seg::Text(with_speaker(text)));
    segs.push(Seg::Text(MESSAGE_END.to_string()));
    segs.push(Seg::Text(GENERATION_START.to_string()));
    let mut rows: Vec<Frame> = Vec::new();
    let mut reference_rows: u32 = 0;
    let mut text_rows: u32 = 0;
    for (i, seg) in segs.iter().enumerate() {
        match seg {
            Seg::Text(t) => {
                let ids = tok.encode(t)?;
                if i == request_segment {
                    text_rows = ids.len() as u32;
                }
                for id in ids {
                    let mut row: Frame = [0; FRAME_WIDTH];
                    row[0] = id as i32;
                    rows.push(row);
                }
            }
            Seg::Codes(cs) => {
                for f in *cs {
                    let mut row: Frame = [0; FRAME_WIDTH];
                    row[0] = sem_begin as i32 + f[0];
                    row[1..][..CODEBOOKS].copy_from_slice(f);
                    rows.push(row);
                }
            }
            Seg::ReferenceEnd => {
                if !refs.is_empty() {
                    reference_rows = rows.len() as u32;
                }
            }
        }
    }
    Ok(Built {
        frames: rows,
        reference_rows,
        text_rows,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reference_cache::{Prefix, prefill_rows};

    /// Mirrors prompt.zig:125: speaker tags as prompt.py places them.
    #[test]
    fn speaker_tags_as_prompt_py_places_them() {
        assert_eq!("<|speaker:0|> hi", with_speaker("hi"));
        assert_eq!("  <|speaker:1|> hi", with_speaker("  <|speaker:1|> hi"));
        assert_eq!(
            "<|speaker:1|>   hi",
            ref_transcript("  <|speaker:1|> hi")
        );
        assert_eq!("<|speaker:0|> We asked", ref_transcript("We asked"));
    }

    struct ByteTokenizer;

    impl Tokenizer for ByteTokenizer {
        fn special_token_id(&self, _: &str) -> Option<u32> {
            Some(1000)
        }
        fn encode(&self, text: &str) -> Result<Vec<u32>> {
            Ok(text.bytes().map(u32::from).collect())
        }
    }

    fn expect_text_rows(text: &str, rows: &[Frame]) {
        assert_eq!(text.len(), rows.len());
        for (byte, row) in text.bytes().zip(rows) {
            let mut expected = [0i32; FRAME_WIDTH];
            expected[0] = i32::from(byte);
            assert_eq!(&expected, row);
        }
    }

    /// Mirrors prompt.zig:156: reference prompt boundary preserves every row
    /// and ends before request text.
    #[test]
    fn reference_prompt_boundary_preserves_every_row_and_ends_before_request_text() {
        let codes = [[7i32, 1, 2, 3, 4, 5, 6, 7, 8, 9]];
        let refs = [Reference {
            transcript: "Ref.",
            codes: &codes,
        }];
        let built = build(&ByteTokenizer, "One.", &refs).unwrap();
        let before = format!(
            "<|im_start|>system\n{REFERENCE_INSTRUCTION}\n\n[Reference 1]\nText: <|speaker:0|> Ref.\nSpeech: "
        );
        let after = format!("{MESSAGE_END}<|im_start|>user\n");
        let suffix = format!("<|speaker:0|> One.{MESSAGE_END}{GENERATION_START}");
        let boundary = before.len() + codes.len() + after.len();
        assert_eq!(boundary as u32, built.reference_rows);
        assert_eq!(boundary + suffix.len(), built.frames.len());
        expect_text_rows(&before, &built.frames[..before.len()]);
        assert_eq!(
            &[1007, 7, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            &built.frames[before.len()]
        );
        expect_text_rows(
            &after,
            &built.frames[before.len() + 1..boundary],
        );
        expect_text_rows(&suffix, &built.frames[boundary..]);
        assert_eq!("<|speaker:0|> One.".len() as u32, built.text_rows);

        let other = build(&ByteTokenizer, "  <|speaker:1|> Different text.", &refs).unwrap();
        assert_eq!(built.reference_rows, other.reference_rows);
        assert_eq!(
            &built.frames[..boundary],
            &other.frames[..boundary]
        );
        expect_text_rows(
            &format!("  <|speaker:1|> Different text.{MESSAGE_END}{GENERATION_START}"),
            &other.frames[boundary..],
        );
        assert_eq!(
            "  <|speaker:1|> Different text.".len() as u32,
            other.text_rows
        );

        let plain = build(&ByteTokenizer, "One.", &[]).unwrap();
        assert_eq!(0, plain.reference_rows);
        expect_text_rows(
            &format!(
                "<|im_start|>system\n{TTS_INSTRUCTION}{MESSAGE_END}<|im_start|>user\n{suffix}"
            ),
            &plain.frames,
        );
        assert_eq!(built.text_rows, plain.text_rows);
        let spaced = build(&ByteTokenizer, "  One.", &refs).unwrap();
        assert_eq!("<|speaker:0|>   One.".len() as u32, spaced.text_rows);
        assert_eq!(
            spaced.frames.len() - spaced.reference_rows as usize
                - (MESSAGE_END.len() + GENERATION_START.len()),
            spaced.text_rows as usize
        );
    }

    /// Mirrors prompt.zig:193: reference prompt boundary includes all
    /// transcripts, wrappers and multiple references.
    #[test]
    fn reference_prompt_boundary_includes_all_transcripts_wrappers_and_multiple_references() {
        let codes = [[1i32; CODEBOOKS], [2i32; CODEBOOKS]];
        let refs = [
            Reference {
                transcript: "  <|speaker:1|> Ref.",
                codes: &codes,
            },
            Reference {
                transcript: "Second.",
                codes: &codes[..1],
            },
        ];
        let built = build(&ByteTokenizer, "One.", &refs).unwrap();
        let before = format!(
            "<|im_start|>system\n{REFERENCE_INSTRUCTION}\n\n[Reference 1]\nText: <|speaker:1|>   Ref.\nSpeech: "
        );
        let between =
            "\n\n[Reference 2]\nText: <|speaker:0|> Second.\nSpeech: ";
        let after = format!("{MESSAGE_END}<|im_start|>user\n");
        let boundary = before.len() + codes.len() + between.len() + 1 + after.len();
        assert_eq!(boundary as u32, built.reference_rows);
        expect_text_rows(&before, &built.frames[..before.len()]);
        expect_text_rows(
            between,
            &built.frames[before.len() + 2..][..between.len()],
        );
        expect_text_rows(
            &after,
            &built.frames[boundary - after.len()..boundary],
        );
        expect_text_rows(
            &format!("<|speaker:0|> One.{MESSAGE_END}{GENERATION_START}"),
            &built.frames[boundary..],
        );
    }

    /// Mirrors prompt.zig:214: reference cache: last reference code and
    /// equal-length changed tower lookahead both miss.
    #[test]
    fn reference_cache_last_reference_code_and_equal_length_changed_tower_lookahead_both_miss() {
        let mut prefix = Prefix::default();
        let mut codes = [[1i32; CODEBOOKS], [2i32; CODEBOOKS]];
        let mut first = build(
            &ByteTokenizer,
            "One.",
            &[Reference {
                transcript: "Ref.",
                codes: &codes,
            }],
        )
        .unwrap();
        let saved_rows = prefill_rows(first.frames.len(), first.reference_rows as usize, 1);
        assert!(!prefix.begin(&first.frames, saved_rows));
        prefix.saved();

        codes[codes.len() - 1][CODEBOOKS - 1] += 1;
        let changed = build(
            &ByteTokenizer,
            "One.",
            &[Reference {
                transcript: "Ref.",
                codes: &codes,
            }],
        )
        .unwrap();
        assert_eq!(first.reference_rows, changed.reference_rows);
        assert_eq!(
            saved_rows,
            prefill_rows(changed.frames.len(), changed.reference_rows as usize, 1)
        );
        assert!(!prefix.begin(&changed.frames, saved_rows));
        prefix.saved();
        assert!(!prefix.begin(&first.frames, saved_rows));
        prefix.saved();

        // Every processed row is unchanged; only the next row read by the tower
        // differs.
        first.frames[saved_rows][0] += 1;
        assert!(!prefix.begin(&first.frames, saved_rows));
    }

    /// Mirrors prompt.242: reference cache: a reference speaker change misses
    /// while request speaker changes reuse the prefix.
    #[test]
    fn reference_cache_a_reference_speaker_change_misses_while_request_speaker_changes_reuse_the_prefix()
    {
        let mut prefix = Prefix::default();
        let codes = [[1i32; CODEBOOKS]];
        let mut refs = [
            Reference {
                transcript: "<|speaker:1|> First.",
                codes: &codes,
            },
            Reference {
                transcript: "<|speaker:15|> Second.",
                codes: &codes,
            },
        ];
        let first = build(&ByteTokenizer, "<|speaker:1|> One.", &refs).unwrap();
        let saved_rows = prefill_rows(first.frames.len(), first.reference_rows as usize, 1);
        assert!(!prefix.begin(&first.frames, saved_rows));
        prefix.saved();

        let request = build(&ByteTokenizer, "<|speaker:15|> Two. <|speaker:1|> Three.", &refs)
            .unwrap();
        assert_eq!(first.reference_rows, request.reference_rows);
        assert!(prefix.begin(&request.frames, saved_rows));

        refs[0].transcript = "<|speaker:2|> First.";
        let changed = build(&ByteTokenizer, "<|speaker:1|> One.", &refs).unwrap();
        assert_eq!(first.frames.len(), changed.frames.len());
        assert_eq!(first.reference_rows, changed.reference_rows);
        assert!(!prefix.begin(&changed.frames, saved_rows));
    }
}
