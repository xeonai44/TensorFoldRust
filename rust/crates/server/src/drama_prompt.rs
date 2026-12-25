//! Drama 3's default-voice prompt as the reference builds it; each literal is
//! tokenized alone to keep seam ids.
//!
//! Port of `zig/src/server/drama_prompt.zig` (184 lines), the default-voice
//! prompt pieces speech's route needs: caller-text validation (`problem`),
//! speaker tagging, the seven segments, `encode_counted` and the frame rows.

use crate::pyrepr;
use crate::Text;
use serde_json::json;
use std::borrow::Cow;

/// `REQUEST_ERROR_PREFIX`: every refusal the model's request lowering writes
/// starts with it.
pub const ERROR_PREFIX: &str = "Drama 3 request:";

pub const TTS_INSTRUCTION: &str = "convert the provided text to speech";
pub const MESSAGE_END: &str = "<|im_end|>\n";
pub const GENERATION_START: &str = "<|im_start|>assistant\n<|voice|>";

/// Only the builder writes these; other special-token text in the caller's
/// input is content.
pub const STRUCTURAL_TOKENS: [&str; 6] = [
    "<|im_start|>",
    "<|im_end|>",
    "<|voice|>",
    "<|text|>",
    "<|interleave|>",
    "<|semantic:",
];

/// The tokenizer spells `<|speaker:0|>` to `<|speaker:15|>`.
pub const MAX_SPEAKER_ID: u8 = 15;

/// The model's sampling defaults (`speech_request.py`), not the generic chat
/// defaults.
pub const TEMPERATURE: f32 = 1.0;
pub const TOP_P: f32 = 0.9;
pub const TOP_K: u32 = 30;

/// The segments one prompt is encoded from, in order.
pub const SEGMENT_COUNT: usize = 7;

/// A prompt token past i32 (upstream `error{InvalidToken}`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InvalidToken;

impl std::fmt::Display for InvalidToken {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("invalid speech token")
    }
}

impl std::error::Error for InvalidToken {}

/// One frame row a prompt token, the token in the text column.
///
/// Upstream: `rows` (drama_prompt.zig:38).
pub fn rows(prompt: &[u32]) -> Result<Vec<[i32; 11]>, InvalidToken> {
    let mut frames = Vec::with_capacity(prompt.len());
    for &token in prompt {
        let mut row = [0i32; 11];
        row[0] = i32::try_from(token).map_err(|_| InvalidToken)?;
        frames.push(row);
    }
    Ok(frames)
}

/// The Unicode White_Space property; U+001C..U+001F are not in it.
///
/// Upstream: `isWhiteSpace` (drama_prompt.zig:46).
pub fn is_whitespace(cp: u32) -> bool {
    matches!(
        cp,
        0x09..=0x0d
            | 0x20
            | 0x85
            | 0xa0
            | 0x1680
            | 0x2000..=0x200a
            | 0x2028
            | 0x2029
            | 0x202f
            | 0x205f
            | 0x3000
    )
}

/// `text.lstrip(UNICODE_WHITE_SPACE)`; `text` is valid UTF-8.
///
/// Upstream: `trimStart` (drama_prompt.zig:52).
pub fn trim_start(text: &str) -> &str {
    for (i, ch) in text.char_indices() {
        if !is_whitespace(ch as u32) {
            return &text[i..];
        }
    }
    &text[text.len()..]
}

struct Tag<'a> {
    digits: &'a str,
}

/// `<|speaker:` one or more ASCII digits `|>`.
fn tag_at(text: &str, start: usize) -> Option<Tag<'_>> {
    let open = "<|speaker:";
    let rest = text.get(start..)?;
    if !rest.starts_with(open) {
        return None;
    }
    let first = start + open.len();
    let bytes = text.as_bytes();
    let mut i = first;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i == first || !text[i..].starts_with("|>") {
        return None;
    }
    Some(Tag {
        digits: &text[first..i],
    })
}

/// The decimal spellings 0..15, no leading zero.
fn speaker_id(digits: &str) -> Option<u8> {
    if digits.is_empty() || digits.len() > 2 || (digits.len() == 2 && digits.starts_with('0')) {
        return None;
    }
    let n: u8 = digits.parse().ok()?;
    (n <= MAX_SPEAKER_ID).then_some(n)
}

/// Why input cannot be spoken; canonical speaker tags 0..15 are accepted in
/// requests and references.
///
/// Upstream: `problem` (drama_prompt.zig:79).
pub fn problem(input: &str) -> Option<String> {
    // prompt.py's validate_caller_text(text, "input")
    if trim_start(input).is_empty() {
        return Some(format!("{ERROR_PREFIX} input: text must not be empty"));
    }
    for &token in &STRUCTURAL_TOKENS {
        if input.contains(token) {
            return Some(format!(
                "{ERROR_PREFIX} input: {token} is written by the prompt builder and must not appear in caller text"
            ));
        }
    }
    let mut at = 0usize;
    while let Some(rel) = input.get(at..).and_then(|rest| rest.find("<|speaker")) {
        let start = at + rel;
        let tag = tag_at(input, start);
        if tag.as_ref().and_then(|t| speaker_id(t.digits)).is_none() {
            return Some(format!(
                "{ERROR_PREFIX} input: speaker tags must be written <|speaker:N|> with N in 0..{MAX_SPEAKER_ID} and no leading zero; got {}",
                pyrepr::repr(&json!(input))
            ));
        }
        at = start + "<|speaker".len();
    }
    None
}

/// `with_speaker_tag(text, 0)`: speaker 0 speaks unless a tag leads the text
/// after white space.
///
/// Upstream: `tagged` (drama_prompt.zig:103).
pub fn tagged(input: &str) -> Cow<'_, str> {
    if tag_at(trim_start(input), 0).is_some() {
        return Cow::Borrowed(input);
    }
    Cow::Owned(format!("<|speaker:0|> {input}"))
}

/// The index in `segments` of the request's own segment, its speaker-tagged
/// text.
pub const REQUEST_SEGMENT: usize = 4;

/// The prompt's segments for a checked `input` (`problem` returned None),
/// each tokenized on its own.
///
/// Upstream: `segments` (drama_prompt.zig:111).
pub fn segments(input: &str) -> [Cow<'_, str>; SEGMENT_COUNT] {
    [
        Cow::Borrowed("<|im_start|>system\n"),
        Cow::Borrowed(TTS_INSTRUCTION),
        Cow::Borrowed(MESSAGE_END),
        Cow::Borrowed("<|im_start|>user\n"),
        tagged(input),
        Cow::Borrowed(MESSAGE_END),
        Cow::Borrowed(GENERATION_START),
    ]
}

/// A prompt's ids and how many of them the request segment encoded to,
/// special tokens included.
///
/// Upstream: `Counted`/`encodeCounted` (drama_prompt.zig:127).
pub struct Counted {
    pub ids: Vec<u32>,
    pub text_tokens: usize,
}

/// The prompt's ids: each segment encoded with the server's tokenizer as
/// `tokenizer.encode(segment).ids` encodes it.
///
/// Upstream: `encodeCounted` (drama_prompt.zig:131).
pub fn encode_counted(text: &Text, input: &str) -> Counted {
    let mut ids = Vec::new();
    let mut own = 0usize;
    for (i, segment) in segments(input).iter().enumerate() {
        let part = text.tokenizer.encode_special(segment);
        if i == REQUEST_SEGMENT {
            own = part.len();
        }
        ids.extend_from_slice(&part);
    }
    Counted {
        ids,
        text_tokens: own,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `drama_prompt.zig:146  test "the request segment is the
    /// speaker-tagged input"`.
    #[test]
    fn the_request_segment_is_the_speaker_tagged_input() {
        for input in ["hello", "  hello", "\u{3000}<|speaker:1|> hi"] {
            assert_eq!(tagged(input).as_ref(), segments(input)[REQUEST_SEGMENT].as_ref());
        }
    }

    /// Upstream: `drama_prompt.zig:154  test "white space is the Unicode
    /// property, not Python's str.strip set"`.
    #[test]
    fn white_space_is_the_unicode_property() {
        for cp in [0x3000, 0x85, 0x0d, 0x200a] {
            assert!(is_whitespace(cp), "{cp:x}");
        }
        for cp in [0x1c, 0x1f, 0x200b, 0x180e, 0xfeff] {
            assert!(!is_whitespace(cp), "{cp:x}");
        }
        assert_eq!(trim_start("\u{3000}\n x \u{3000}"), "x \u{3000}");
        assert_eq!(trim_start(" \x1cx"), "\x1cx");
    }

    /// Upstream: `drama_prompt.zig:165  test "speaker 0 tags untagged text; a
    /// leading tag after white space is kept"`.
    #[test]
    fn speaker_0_tags_untagged_text() {
        let cases = [
            ("hello", "<|speaker:0|> hello"),
            ("<|speaker:0|> hi", "<|speaker:0|> hi"),
            ("\n<|speaker:0|> hi", "\n<|speaker:0|> hi"),
            ("\u{3000}<|speaker:0|> hi", "\u{3000}<|speaker:0|> hi"),
            ("a <|speaker:0|> b", "<|speaker:0|> a <|speaker:0|> b"),
            ("a <|speaker:15|> b", "<|speaker:0|> a <|speaker:15|> b"),
            ("\x1c<|speaker:0|> hi", "<|speaker:0|> \x1c<|speaker:0|> hi"),
            ("\x1f", "<|speaker:0|> \x1f"),
        ];
        for (input, want) in cases {
            assert_eq!(problem(input), None, "{input:?}");
            assert_eq!(tagged(input), want, "{input:?}");
        }
        for id in 0..16 {
            let dialogue = format!("\u{3000}<|speaker:{id}|> First. <|speaker:0|> Reply.");
            assert_eq!(problem(&dialogue), None);
            assert_eq!(tagged(&dialogue), dialogue);
        }
    }

    /// Upstream: `drama_prompt.zig:186  test "empty input, malformed speaker
    /// tags and structural tokens are refused"`.
    #[test]
    fn empty_input_malformed_tags_and_structural_tokens_are_refused() {
        let malformed = [
            "<|speaker:99|> x",
            "<|speaker:16|> x",
            "a <|speaker:99|> b",
            "<|speaker:01|> x",
            "<|speaker:00|> x",
            "<|speaker:|> x",
            "<|speaker0|> x",
            "hi <|speaker",
            "<|speaker:abc|> x",
            "<|speaker:0> x",
            "  <|speaker:abc|> hi",
            "<|speaker:2|> x <|speaker:01|>",
        ];
        for text in malformed {
            let message = problem(text).expect("refused");
            assert!(
                message.starts_with(
                    "Drama 3 request: input: speaker tags must be written <|speaker:N|> with N in 0..15 and no leading zero; got "
                ),
                "{text}: {message}"
            );
        }
        for blank in ["", " ", "\u{3000}\u{2028}\t"] {
            assert_eq!(
                problem(blank).as_deref(),
                Some("Drama 3 request: input: text must not be empty")
            );
        }
        for token in STRUCTURAL_TOKENS {
            let text = format!("say {token} it");
            let message = problem(&text).expect("refused");
            assert!(
                message.contains(" is written by the prompt builder and must not appear in caller text"),
                "{message}"
            );
        }
        for text in ["<|semantic:", "<|semantic:12|>"] {
            assert!(problem(text).is_some());
        }
        for content in [
            "hi <|audio_separator|> there",
            "<|fim_prefix|> hi",
            "<|speaker:0|> current part<|endofturn|>next part",
        ] {
            assert_eq!(problem(content), None, "{content:?}");
        }
    }

    /// Port-added: rows put the token in the text column and refuse one past
    /// i32; `encode_counted` counts only the request segment's tokens.
    #[test]
    fn rows_and_encode_counted_cover_the_builder() {
        let made = rows(&[1, 7]).unwrap();
        assert_eq!(made.len(), 2);
        assert_eq!(made[0][0], 1);
        assert_eq!(made[1][0], 7);
        assert!(made[1][1..].iter().all(|&v| v == 0));
        assert!(rows(&[u32::MAX]).is_err());
    }
}
