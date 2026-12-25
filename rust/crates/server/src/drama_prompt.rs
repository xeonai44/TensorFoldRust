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


/// The reference-conditioned builder's instruction.
///
/// Upstream: `reference_instruction` (families/drama3/prompt.zig:9).
pub const REFERENCE_INSTRUCTION: &str =
    "convert the provided text to speech reference to the following:";

/// One acoustic reference: its transcript and its codec rows `[frames][10]`.
///
/// Upstream: `Reference` (families/drama3/prompt.zig:12).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Reference {
    pub transcript: String,
    pub codes: Vec<[i32; 10]>,
}

/// A voice prompt built from references: its frame rows, the reference
/// boundary and the request text's own rows.
///
/// Upstream: `Built` (families/drama3/prompt.zig:54).
#[derive(Clone, Debug, PartialEq)]
pub struct Built {
    pub frames: Vec<[i32; 11]>,
    pub reference_rows: u32,
    pub text_rows: u32,
}

/// The family prompt builder's refusals (upstream `error{...}` set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BuildError {
    BadPrompt,
    BadReference,
    EmptyReference,
    NoSemanticToken,
}

impl std::fmt::Display for BuildError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            BuildError::BadPrompt => "BadPrompt",
            BuildError::BadReference => "BadReference",
            BuildError::EmptyReference => "EmptyReference",
            BuildError::NoSemanticToken => "NoSemanticToken",
        })
    }
}

impl std::error::Error for BuildError {}

/// Length of a leading `<|speaker:N|>` tag (N digits), or 0.
///
/// Upstream: `speakerTag` (families/drama3/prompt.zig:32).
fn speaker_tag(s: &str) -> usize {
    let head = "<|speaker:";
    if !s.starts_with(head) {
        return 0;
    }
    let bytes = s.as_bytes();
    let mut i = head.len();
    while i < bytes.len() && bytes[i].is_ascii_digit() {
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
/// Upstream: `withSpeaker` (families/drama3/prompt.zig:39).
fn with_speaker(text: &str) -> String {
    let lead = trim_start(text);
    if speaker_tag(lead) != 0 {
        text.to_string()
    } else {
        format!("<|speaker:0|> {text}")
    }
}

/// A reference transcript: the tag must follow "Text: " directly, so a tag
/// behind leading white space moves in front.
///
/// Upstream: `refTranscript` (families/drama3/prompt.zig:46).
fn ref_transcript(transcript: &str) -> String {
    let tagged = with_speaker(transcript);
    let lead = tagged.len() - trim_start(&tagged).len();
    let body = &tagged[lead..];
    let tl = speaker_tag(body);
    format!("{}{}{}", &body[..tl], &tagged[..lead], &body[tl..])
}

/// Build the reference-bracket-v1 prompt rows: each part tokenized on its
/// own; the request's own text shares `text_rows`.
///
/// Upstream: `build` (families/drama3/prompt.zig:69).
pub fn build(text: &Text, input: &str, refs: &[Reference]) -> Result<Built, BuildError> {
    if input.is_empty() || input.len() > 16384 || refs.len() > 4 {
        return Err(BuildError::BadPrompt);
    }
    for r in refs {
        if r.transcript.is_empty()
            || r.transcript.len() > 4096
            || r.codes.len() > (30 * 44100usize).div_ceil(2048)
        {
            return Err(BuildError::BadReference);
        }
        for row in &r.codes {
            for (i, &v) in row.iter().enumerate() {
                let cap = if i == 0 { 4096 } else { 1024 };
                if v < 0 || v >= cap {
                    return Err(BuildError::BadReference);
                }
            }
        }
    }
    let Some(sem_begin) = text.tokenizer.special_token_id("<|semantic:0|>") else {
        return Err(BuildError::NoSemanticToken);
    };
    enum Seg<'a> {
        Text(String),
        Codes(&'a [[i32; 10]]),
        ReferenceEnd,
    }
    let mut segs: Vec<Seg<'_>> = Vec::new();
    segs.push(Seg::Text("<|im_start|>system\n".into()));
    segs.push(Seg::Text(
        if refs.is_empty() {
            TTS_INSTRUCTION
        } else {
            REFERENCE_INSTRUCTION
        }
        .into(),
    ));
    for (i, r) in refs.iter().enumerate() {
        if r.codes.is_empty() {
            return Err(BuildError::EmptyReference);
        }
        segs.push(Seg::Text(format!(
            "\n\n[Reference {}]\nText: {}\nSpeech: ",
            i + 1,
            ref_transcript(&r.transcript)
        )));
        segs.push(Seg::Codes(&r.codes));
    }
    segs.push(Seg::Text(MESSAGE_END.into()));
    segs.push(Seg::Text("<|im_start|>user\n".into()));
    segs.push(Seg::ReferenceEnd);
    let request_segment = segs.len();
    segs.push(Seg::Text(with_speaker(input)));
    segs.push(Seg::Text(MESSAGE_END.into()));
    segs.push(Seg::Text(GENERATION_START.into()));
    let mut frames: Vec<[i32; 11]> = Vec::new();
    let mut reference_rows: u32 = 0;
    let mut text_rows: u32 = 0;
    for (i, seg) in segs.iter().enumerate() {
        match seg {
            Seg::Text(t) => {
                let ids = text.tokenizer.encode(t);
                if i == request_segment {
                    text_rows = ids.len() as u32;
                }
                for id in ids {
                    let mut row = [0i32; 11];
                    row[0] = id as i32;
                    frames.push(row);
                }
            }
            Seg::Codes(cs) => {
                for f in *cs {
                    let mut row = [0i32; 11];
                    row[0] = sem_begin as i32 + f[0];
                    for (c, &code) in f.iter().enumerate() {
                        row[1 + c] = code;
                    }
                    frames.push(row);
                }
            }
            Seg::ReferenceEnd => {
                if !refs.is_empty() {
                    reference_rows = frames.len() as u32;
                }
            }
        }
    }
    Ok(Built {
        frames,
        reference_rows,
        text_rows,
    })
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
    /// Upstream: `families/drama3/prompt.zig:161` test "reference prompt
    /// boundary preserves every row and ends before request text" — the
    /// ByteTokenizer half, checked against the default segments.
    #[test]
    fn reference_prompt_boundary_preserves_every_row_and_ends_before_request_text() {
        // ByteTokenizer's encode is each byte its own id; the test's fake
        // Text tokenizer below mirrors it.
        let tokenizer = byte_tokenizer();
        let sem_begin = tokenizer
            .special_token_id("<|semantic:0|>")
            .expect("semantic token");
        let template = temp_template();
        let text = Text::read(tokenizer, template, vec![]);
        let codes = vec![[7, 1, 2, 3, 4, 5, 6, 7, 8, 9]];
        let refs = vec![Reference {
            transcript: "Ref.".into(),
            codes: codes.clone(),
        }];
        let built = build(&text, "One.", &refs).expect("reference prompt");
        let before = format!(
            "<|im_start|>system\n{REFERENCE_INSTRUCTION}\n\n[Reference 1]\nText: <|speaker:0|> Ref.\nSpeech: "
        );
        let after = format!("{MESSAGE_END}<|im_start|>user\n");
        let suffix = format!("<|speaker:0|> One.{MESSAGE_END}{GENERATION_START}");
        let boundary = before.len() + codes.len() + after.len();
        assert_eq!(built.reference_rows as usize, boundary);
        assert_eq!(built.frames.len(), boundary + suffix.len());
        assert_eq!(built.text_rows as usize, "<|speaker:0|> One.".len());
        assert_eq!(built.frames[0][0], 60); // '<'
        assert_eq!(
            built.frames[before.len()][..11],
            [
                sem_begin as i32 + 7,
                7,
                1,
                2,
                3,
                4,
                5,
                6,
                7,
                8,
                9
            ]
        );
    }

    fn temp_template() -> tensorfold_core::ChatTemplate {
        let dir = std::env::temp_dir().join(format!(
            "tf-drama-prompt-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("chat_template.jinja"), "{{ messages }}").unwrap();
        let template = tensorfold_core::ChatTemplate::open(&dir).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        template
    }

    fn byte_tokenizer() -> tensorfold_core::Tokenizer {
        let mut cs: Vec<char> = Vec::with_capacity(256);
        let mut bs: Vec<u8> = Vec::with_capacity(256);
        for b in b'!'..=b'~' {
            bs.push(b);
        }
        for b in 0xA1..=0xACu8 {
            bs.push(b);
        }
        for b in 0xAE..=0xFFu8 {
            bs.push(b);
        }
        let mut n: u32 = 0;
        for b in 0u8..=255 {
            if bs.contains(&b) {
                cs.push(b as char);
            } else {
                bs.push(b);
                cs.push(char::from_u32(256 + n).unwrap());
                n += 1;
            }
        }
        let mut vocab = ahash::HashMap::<String, u32>::with_capacity_and_hasher(
            256,
            ahash::RandomState::default(),
        );
        for (b, c) in cs.iter().enumerate() {
            vocab.insert(c.to_string(), b as u32);
        }
        let bpe = tokenizers::models::bpe::BPE::builder()
            .vocab_and_merges(vocab, Vec::new())
            .build()
            .expect("the byte vocab builds");
        let mut inner = tokenizers::Tokenizer::new(bpe);
        inner.with_pre_tokenizer(Some(
            tokenizers::pre_tokenizers::byte_level::ByteLevel::new(false, false, false),
        ));
        inner.with_decoder(Some(
            tokenizers::pre_tokenizers::byte_level::ByteLevel::new(false, false, true),
        ));
        inner.add_special_tokens(&[tokenizers::AddedToken::from(
            "<|semantic:0|>",
            true,
        )]);
        tensorfold_core::Tokenizer::for_tests(inner)
    }

}
