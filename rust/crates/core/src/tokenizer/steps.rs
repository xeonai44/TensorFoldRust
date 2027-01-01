//! Normalizers, pre-tokenizers and decoders of the Hugging Face
//! tokenizer.json format; unknown kinds fail to load.
//!
//! Port of `zig/src/core/tokenizer/steps.zig` (572 lines). Host-safe: the
//! per-call arena `Context` becomes plain ownership (`Vec<u8>` pieces and
//! `Context { matcher, raw_bytes }`), and JSON parsing uses `serde_json::Value`
//! instead of `std.json.Value`.
//!
//! **Bounded exclusion:** upstream's NFC/NFD/NFKC/NFKD normalizer forms
//! (`steps.zig:159-162`) call `unicode.normalize`, whose 2,445-line
//! normalization table block (`unicode_data.zig:522-2966`, ported data absent
//! from `tokenizer/unicode_data.rs`) is not ported. The four kinds still parse
//! and report `has_forms()`, so a caller can detect the dependency, but
//! `Normalizer::apply` refuses them with `UnsupportedNormalizer`. Every other
//! normalizer, pre-tokenizer and decoder kind, the byte alphabet tables, the
//! split behaviors and the decoder chains are ported faithfully.

use serde_json::Value;

use super::fast_split;
use super::regex::{self, Matcher, Regex};
use super::unicode;

/// Upstream: `steps.zig:9  pub const Error`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnsupportedNormalizer,
    UnsupportedPreTokenizer,
    UnsupportedDecoder,
    InvalidTokenizer,
    Regex(regex::Error),
}

impl From<regex::Error> for Error {
    fn from(e: regex::Error) -> Error {
        Error::Regex(e)
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Regex(e) => write!(f, "Regex({e})"),
            other => f.write_str(match other {
                Error::UnsupportedNormalizer => "UnsupportedNormalizer",
                Error::UnsupportedPreTokenizer => "UnsupportedPreTokenizer",
                Error::UnsupportedDecoder => "UnsupportedDecoder",
                Error::InvalidTokenizer => "InvalidTokenizer",
                Error::Regex(_) => unreachable!(),
            }),
        }
    }
}

impl std::error::Error for Error {}

/// Per-call scratch. Upstream's arena allocator disappears: results are owned
/// by the caller, and `matcher` is reused across searches.
///
/// Upstream: `steps.zig:13  pub const Context`.
#[derive(Clone, Debug, Default)]
pub struct Context {
    pub matcher: Matcher,
    pub raw_bytes: bool,
}

/// Upstream: `steps.zig:22  pub const Span`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub start: usize,
    pub end: usize,
    pub matched: bool,
}

/// Upstream: `steps.zig:23  pub const Piece`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Piece {
    pub text: Vec<u8>,
    pub first: bool,
}

/// Upstream: `steps.zig:25  pub fn field`.
fn field<'a>(v: &'a Value, key: &str) -> Option<&'a Value> {
    let object = v.as_object()?;
    let x = object.get(key)?;
    if x.is_null() { None } else { Some(x) }
}

/// Upstream: `steps.zig:31  pub fn string`.
fn string<'a>(v: &'a Value, key: &str) -> Option<&'a str> {
    field(v, key)?.as_str()
}

/// Upstream: `steps.zig:37  pub fn flag`.
fn flag(v: &Value, key: &str, default: bool) -> bool {
    match field(v, key) {
        Some(Value::Bool(b)) => *b,
        _ => default,
    }
}

/// Upstream: `steps.zig:43  fn count`.
fn count(v: &Value, key: &str, default: usize) -> usize {
    match field(v, key) {
        Some(Value::Number(n)) => n
            .as_i64()
            .and_then(|n| usize::try_from(n).ok())
            .unwrap_or(default),
        _ => default,
    }
}

/// Upstream: `steps.zig:68  fn char`: exactly one UTF-8 scalar value.
fn char(scalar: &[u8]) -> Result<u32, Error> {
    let text = std::str::from_utf8(scalar).map_err(|_| Error::InvalidTokenizer)?;
    let mut chars = text.chars();
    let Some(c) = chars.next() else {
        return Err(Error::InvalidTokenizer);
    };
    if chars.next().is_some() {
        return Err(Error::InvalidTokenizer);
    }
    Ok(c as u32)
}

fn find_subslice(hay: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    if needle.is_empty() || from > hay.len() || hay.len() - from < needle.len() {
        return None;
    }
    hay[from..]
        .windows(needle.len())
        .position(|window| window == needle)
        .map(|at| at + from)
}

/// Upstream: `steps.zig:49  pub const Pattern`.
#[derive(Clone, Debug)]
pub enum Pattern {
    Literal(Vec<u8>),
    Regex(Regex),
}

impl Pattern {
    /// Upstream: `steps.zig:53  fn parse`.
    fn parse(v: Option<&Value>) -> Result<Pattern, Error> {
        let p = v.ok_or(Error::InvalidTokenizer)?;
        if let Some(s) = string(p, "String") {
            return Ok(Pattern::Literal(s.as_bytes().to_vec()));
        }
        if let Some(s) = string(p, "Regex") {
            return Ok(Pattern::Regex(Regex::compile(s)?));
        }
        Err(Error::InvalidTokenizer)
    }

    /// Splits `s` into matched and unmatched spans like tokenizers'
    /// `Pattern::find_matches`.
    ///
    /// Upstream: `steps.zig:63  fn find`.
    fn find(&self, ctx: &mut Context, s: &[u8]) -> Result<Vec<Span>, Error> {
        let mut spans = Vec::new();
        if s.is_empty() {
            spans.push(Span {
                start: 0,
                end: 0,
                matched: false,
            });
            return Ok(spans);
        }
        let mut hits: Vec<[usize; 2]> = Vec::new();
        match self {
            Pattern::Literal(lit) => {
                if !lit.is_empty() {
                    let mut at = 0;
                    while let Some(start) = find_subslice(s, lit, at) {
                        hits.push([start, start + lit.len()]);
                        at = start + lit.len();
                    }
                }
            }
            Pattern::Regex(re) => re.find_all(&mut ctx.matcher, s, &mut hits)?,
        }
        let mut prev = 0;
        for hit in hits {
            if prev != hit[0] {
                spans.push(Span {
                    start: prev,
                    end: hit[0],
                    matched: false,
                });
            }
            spans.push(Span {
                start: hit[0],
                end: hit[1],
                matched: true,
            });
            prev = hit[1];
        }
        if prev != s.len() {
            spans.push(Span {
                start: prev,
                end: s.len(),
                matched: false,
            });
        }
        Ok(spans)
    }

    /// Upstream: `steps.zig:98  fn replace`.
    fn replace(&self, ctx: &mut Context, s: &[u8], content: &[u8]) -> Result<Vec<u8>, Error> {
        let mut out = Vec::new();
        for span in self.find(ctx, s)? {
            if span.matched {
                out.extend_from_slice(content);
            } else {
                out.extend_from_slice(&s[span.start..span.end]);
            }
        }
        Ok(out)
    }
}

/// Upstream: `steps.zig:106  pub const Normalizer`.
#[derive(Clone, Debug)]
pub enum Normalizer {
    Sequence(Vec<Normalizer>),
    Nfc,
    Nfd,
    Nfkc,
    Nfkd,
    Replace { pattern: Pattern, content: Vec<u8> },
    Prepend(Vec<u8>),
    Strip { left: bool, right: bool },
}

impl Normalizer {
    /// Upstream: `steps.zig:117  pub fn preservesBytes`.
    #[must_use]
    pub fn preserves_bytes(&self) -> bool {
        match self {
            Normalizer::Sequence(items) => items.iter().all(Normalizer::preserves_bytes),
            Normalizer::Prepend(prefix) => prefix.is_empty(),
            Normalizer::Strip { left, right } => !*left && !*right,
            _ => false,
        }
    }

    /// Upstream: `steps.zig:128  pub fn parse`.
    pub fn parse(v: &Value) -> Result<Normalizer, Error> {
        let kind = string(v, "type").ok_or(Error::UnsupportedNormalizer)?;
        match kind {
            "Sequence" => {
                let list = field(v, "normalizers").ok_or(Error::InvalidTokenizer)?;
                let list = list.as_array().ok_or(Error::InvalidTokenizer)?;
                let mut items = Vec::with_capacity(list.len());
                for item in list {
                    items.push(Normalizer::parse(item)?);
                }
                Ok(Normalizer::Sequence(items))
            }
            "NFC" => Ok(Normalizer::Nfc),
            "NFD" => Ok(Normalizer::Nfd),
            "NFKC" => Ok(Normalizer::Nfkc),
            "NFKD" => Ok(Normalizer::Nfkd),
            "Replace" => Ok(Normalizer::Replace {
                pattern: Pattern::parse(field(v, "pattern"))?,
                content: string(v, "content")
                    .ok_or(Error::InvalidTokenizer)?
                    .as_bytes()
                    .to_vec(),
            }),
            "Prepend" => Ok(Normalizer::Prepend(
                string(v, "prepend")
                    .ok_or(Error::InvalidTokenizer)?
                    .as_bytes()
                    .to_vec(),
            )),
            "Strip" => Ok(Normalizer::Strip {
                left: flag(v, "strip_left", true),
                right: flag(v, "strip_right", true),
            }),
            _ => Err(Error::UnsupportedNormalizer),
        }
    }

    /// Upstream: `steps.zig:141  pub fn hasForms`.
    #[must_use]
    pub fn has_forms(&self) -> bool {
        match self {
            Normalizer::Sequence(steps) => steps.iter().any(Normalizer::has_forms),
            Normalizer::Nfc | Normalizer::Nfd | Normalizer::Nfkc | Normalizer::Nfkd => true,
            _ => false,
        }
    }

    /// Normalizes `s`; `zero` is the count of leading bytes aligned to original
    /// offset 0 (tokenizers' alignments).
    ///
    /// Upstream: `steps.zig:152  pub fn apply`. The NFC/NFD/NFKC/NFKD arms are
    /// refused here because the Unicode normalization tables are not ported.
    pub fn apply(&self, ctx: &mut Context, s: &[u8], zero: &mut usize) -> Result<Vec<u8>, Error> {
        match self {
            Normalizer::Sequence(steps) => {
                let mut text = s.to_vec();
                for step in steps {
                    text = step.apply(ctx, &text, zero)?;
                }
                Ok(text)
            }
            Normalizer::Nfc | Normalizer::Nfd | Normalizer::Nfkc | Normalizer::Nfkd => {
                Err(Error::UnsupportedNormalizer)
            }
            Normalizer::Replace { pattern, content } => {
                // Replacement text takes the alignment of the text it replaces.
                let mut out = Vec::new();
                let mut lead = true;
                let mut kept: usize = 0;
                for span in pattern.find(ctx, s)? {
                    let piece: &[u8] = if span.matched {
                        content
                    } else {
                        &s[span.start..span.end]
                    };
                    out.extend_from_slice(piece);
                    if !lead {
                        continue;
                    }
                    let covered = if span.matched {
                        if span.start < *zero { piece.len() } else { 0 }
                    } else {
                        piece.len().min(zero.saturating_sub(span.start))
                    };
                    kept += covered;
                    lead = covered == piece.len();
                }
                *zero = kept;
                Ok(out)
            }
            Normalizer::Prepend(p) => {
                if s.is_empty() {
                    return Ok(s.to_vec());
                }
                if *zero > 0 {
                    *zero += p.len();
                }
                let mut out = Vec::with_capacity(p.len() + s.len());
                out.extend_from_slice(p);
                out.extend_from_slice(s);
                Ok(out)
            }
            Normalizer::Strip { left, right } => {
                let mut start: usize = 0;
                let mut end = s.len();
                if *left {
                    while start < end {
                        let d = unicode::decode_at(s, start);
                        if !unicode::is_space(d.cp) {
                            break;
                        }
                        start += d.len;
                    }
                }
                if *right {
                    while end > start {
                        let mut at = end - 1;
                        while at > 0 && (s[at] & 0xC0) == 0x80 {
                            at -= 1;
                        }
                        if !unicode::is_space(unicode::decode_at(s, at).cp) {
                            break;
                        }
                        end = at;
                    }
                }
                *zero = zero.saturating_sub(start).min(end - start);
                Ok(s[start..end].to_vec())
            }
        }
    }
}

/// Upstream: `steps.zig:205  pub const Behavior`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Behavior {
    Removed,
    Isolated,
    MergedWithPrevious,
    MergedWithNext,
    Contiguous,
}

/// Upstream: `steps.zig:206  pub const Scheme`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scheme {
    Always,
    First,
    Never,
}

/// GPT-2's byte-to-character alphabet: printable Latin-1 maps to itself, the
/// other 68 bytes to U+0100 onwards.
///
/// Upstream: `steps.zig:209  pub const byte_chars`.
pub const BYTE_CHARS: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut next: u32 = 256;
    let mut b: usize = 0;
    while b < 256 {
        let printable =
            (b >= b'!' as usize && b <= b'~' as usize) || (b >= 0xA1 && b <= 0xAC) || b >= 0xAE;
        table[b] = if printable { b as u32 } else { next };
        if !printable {
            next += 1;
        }
        b += 1;
    }
    table
};

/// Upstream: `steps.zig:220  const char_bytes`.
const CHAR_BYTES: [i16; 0x144] = {
    let mut table = [-1i16; 0x144];
    let mut b = 0usize;
    while b < 256 {
        table[BYTE_CHARS[b] as usize] = b as i16;
        b += 1;
    }
    table
};

/// Upstream: `steps.zig:226  const gpt2_pattern`.
pub const GPT2_PATTERN: &str =
    "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+";

/// Upstream: `steps.zig:228  fn scheme`.
fn scheme(v: &Value) -> Result<Scheme, Error> {
    if let Some(s) = string(v, "prepend_scheme") {
        return match s {
            "always" => Ok(Scheme::Always),
            "first" => Ok(Scheme::First),
            "never" => Ok(Scheme::Never),
            _ => Err(Error::InvalidTokenizer),
        };
    }
    Ok(if flag(v, "add_prefix_space", true) {
        Scheme::Always
    } else {
        Scheme::Never
    })
}

/// Upstream: `steps.zig:267  pub fn firstScheme` result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FirstScheme {
    None,
    Leading,
    Nested,
}

/// Upstream: `steps.zig:233  pub const PreTokenizer`.
#[derive(Clone, Debug)]
pub enum PreTokenizer {
    Sequence(Vec<PreTokenizer>),
    Split {
        pattern: Pattern,
        behavior: Behavior,
        invert: bool,
        fast_split: Option<fast_split::Kind>,
    },
    ByteLevel {
        add_prefix_space: bool,
        regex: Option<Regex>,
    },
    Metaspace {
        replacement: Vec<u8>,
        scheme: Scheme,
        split: bool,
    },
    WhitespaceSplit,
}

impl PreTokenizer {
    /// Upstream: `steps.zig:240  pub fn parse`.
    pub fn parse(v: &Value) -> Result<PreTokenizer, Error> {
        let kind = string(v, "type").ok_or(Error::UnsupportedPreTokenizer)?;
        match kind {
            "Sequence" => {
                let list = field(v, "pretokenizers").ok_or(Error::InvalidTokenizer)?;
                let list = list.as_array().ok_or(Error::InvalidTokenizer)?;
                let mut items = Vec::with_capacity(list.len());
                for item in list {
                    items.push(PreTokenizer::parse(item)?);
                }
                Ok(PreTokenizer::Sequence(items))
            }
            "Split" => {
                let name = string(v, "behavior").ok_or(Error::InvalidTokenizer)?;
                let behavior = match name {
                    "Removed" => Behavior::Removed,
                    "Isolated" => Behavior::Isolated,
                    "MergedWithPrevious" => Behavior::MergedWithPrevious,
                    "MergedWithNext" => Behavior::MergedWithNext,
                    "Contiguous" => Behavior::Contiguous,
                    _ => return Err(Error::InvalidTokenizer),
                };
                let pat_val = field(v, "pattern");
                let split_kind = pat_val
                    .and_then(|pv| string(pv, "Regex"))
                    .and_then(fast_split::detect);
                Ok(PreTokenizer::Split {
                    pattern: Pattern::parse(pat_val)?,
                    behavior,
                    invert: flag(v, "invert", false),
                    fast_split: split_kind,
                })
            }
            "ByteLevel" => Ok(PreTokenizer::ByteLevel {
                add_prefix_space: flag(v, "add_prefix_space", true),
                regex: if flag(v, "use_regex", true) {
                    Some(Regex::compile(GPT2_PATTERN)?)
                } else {
                    None
                },
            }),
            "Metaspace" => {
                let replacement = string(v, "replacement").ok_or(Error::InvalidTokenizer)?;
                let replacement = replacement.as_bytes().to_vec();
                let _ = char(&replacement)?;
                Ok(PreTokenizer::Metaspace {
                    replacement,
                    scheme: scheme(v)?,
                    split: flag(v, "split", true),
                })
            }
            "WhitespaceSplit" => Ok(PreTokenizer::WhitespaceSplit),
            // tokenizers' Digits splits on char::is_numeric (\p{N}): each
            // digit isolated, or runs kept contiguous.
            "Digits" => Ok(PreTokenizer::Split {
                pattern: Pattern::Regex(Regex::compile("\\p{N}")?),
                behavior: if flag(v, "individual_digits", false) {
                    Behavior::Isolated
                } else {
                    Behavior::Contiguous
                },
                invert: false,
                fast_split: None,
            }),
            _ => Err(Error::UnsupportedPreTokenizer),
        }
    }

    /// Where a Metaspace with the "first" scheme sits: on the whole segment,
    /// or after another split.
    ///
    /// Upstream: `steps.zig:267  pub fn firstScheme`.
    #[must_use]
    pub fn first_scheme(&self) -> FirstScheme {
        self.scan(true)
    }

    fn scan(&self, leading: bool) -> FirstScheme {
        match self {
            PreTokenizer::Metaspace { scheme, .. } => {
                if *scheme != Scheme::First {
                    FirstScheme::None
                } else if leading {
                    FirstScheme::Leading
                } else {
                    FirstScheme::Nested
                }
            }
            PreTokenizer::Sequence(steps) => {
                let mut found = FirstScheme::None;
                for (i, step) in steps.iter().enumerate() {
                    match step.scan(leading && i == 0) {
                        FirstScheme::Nested => return FirstScheme::Nested,
                        FirstScheme::Leading => found = FirstScheme::Leading,
                        FirstScheme::None => {}
                    }
                }
                found
            }
            _ => FirstScheme::None,
        }
    }

    /// Replaces `pieces` with their pre-tokenized parts; empty parts are
    /// dropped as tokenizers drops them.
    ///
    /// Upstream: `steps.zig:288  pub fn apply`.
    pub fn apply(&self, ctx: &mut Context, pieces: &mut Vec<Piece>) -> Result<(), Error> {
        if let PreTokenizer::Sequence(steps) = self {
            for step in steps {
                step.apply(ctx, pieces)?;
            }
            return Ok(());
        }
        let input = pieces.clone();
        pieces.clear();
        for piece in input {
            match self {
                PreTokenizer::Sequence(_) => unreachable!(),
                PreTokenizer::Split {
                    pattern,
                    behavior,
                    invert,
                    ..
                } => split_piece(ctx, pieces, &piece, pattern, *behavior, *invert)?,
                PreTokenizer::ByteLevel {
                    add_prefix_space,
                    regex,
                } => {
                    let mut text = piece.text;
                    if *add_prefix_space && !text.starts_with(b" ") {
                        let mut spaced = Vec::with_capacity(text.len() + 1);
                        spaced.push(b' ');
                        spaced.extend_from_slice(&text);
                        text = spaced;
                    }
                    let start = pieces.len();
                    if let Some(re) = regex {
                        split_piece(
                            ctx,
                            pieces,
                            &Piece {
                                text,
                                first: piece.first,
                            },
                            &Pattern::Regex(re.clone()),
                            Behavior::Isolated,
                            false,
                        )?;
                    } else {
                        pieces.push(Piece {
                            text,
                            first: piece.first,
                        });
                    }
                    for part in &mut pieces[start..] {
                        let mut out = Vec::with_capacity(part.text.len() * 2);
                        for &byte in &part.text {
                            let cp = BYTE_CHARS[usize::from(byte)];
                            let c =
                                char::from_u32(cp).expect("byte alphabet is valid scalar values");
                            let mut buf = [0u8; 4];
                            out.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
                        }
                        part.text = out;
                    }
                }
                PreTokenizer::Metaspace {
                    replacement,
                    scheme,
                    split,
                } => {
                    let mut text =
                        Pattern::Literal(b" ".to_vec()).replace(ctx, &piece.text, replacement)?;
                    let prepend = match scheme {
                        Scheme::Always => true,
                        Scheme::First => piece.first,
                        Scheme::Never => false,
                    };
                    if prepend && !text.starts_with(replacement) {
                        let mut joined = Vec::with_capacity(replacement.len() + text.len());
                        joined.extend_from_slice(replacement);
                        joined.extend_from_slice(&text);
                        text = joined;
                    }
                    if *split {
                        split_piece(
                            ctx,
                            pieces,
                            &Piece {
                                text,
                                first: piece.first,
                            },
                            &Pattern::Literal(replacement.clone()),
                            Behavior::MergedWithNext,
                            false,
                        )?;
                    } else if !text.is_empty() {
                        pieces.push(Piece {
                            text,
                            first: piece.first,
                        });
                    }
                }
                PreTokenizer::WhitespaceSplit => {
                    let mut i: usize = 0;
                    let mut start: usize = 0;
                    while i <= piece.text.len() {
                        let d = if i < piece.text.len() {
                            unicode::decode_at(&piece.text, i)
                        } else {
                            unicode::Decoded {
                                cp: ' ' as u32,
                                len: 1,
                            }
                        };
                        if unicode::is_space(d.cp) {
                            if i > start {
                                pieces.push(Piece {
                                    text: piece.text[start..i].to_vec(),
                                    first: piece.first && start == 0,
                                });
                            }
                            start = i + d.len;
                        }
                        i += d.len;
                    }
                }
            }
        }
        Ok(())
    }
}

/// Upstream: `steps.zig:336  fn splitPiece`.
fn split_piece(
    ctx: &mut Context,
    out: &mut Vec<Piece>,
    piece: &Piece,
    pattern: &Pattern,
    behavior: Behavior,
    invert: bool,
) -> Result<(), Error> {
    let mut spans = pattern.find(ctx, &piece.text)?;
    if invert {
        for s in &mut spans {
            s.matched = !s.matched;
        }
    }
    let mut merged: Vec<Span> = Vec::new();
    match behavior {
        Behavior::Isolated => {
            for s in &spans {
                merged.push(Span {
                    start: s.start,
                    end: s.end,
                    matched: false,
                });
            }
        }
        Behavior::Removed => merged.extend_from_slice(&spans),
        Behavior::Contiguous | Behavior::MergedWithPrevious => {
            let mut previous = false;
            for s in &spans {
                let join = if behavior == Behavior::Contiguous {
                    s.matched == previous
                } else {
                    s.matched && !previous
                };
                if join && !merged.is_empty() {
                    if let Some(last) = merged.last_mut() {
                        last.end = s.end;
                    }
                } else {
                    merged.push(Span {
                        start: s.start,
                        end: s.end,
                        matched: false,
                    });
                }
                previous = s.matched;
            }
        }
        Behavior::MergedWithNext => {
            let mut previous = false;
            let mut i = spans.len();
            while i > 0 {
                i -= 1;
                let s = spans[i];
                if s.matched && !previous && !merged.is_empty() {
                    if let Some(last) = merged.last_mut() {
                        last.start = s.start;
                    }
                } else {
                    merged.push(Span {
                        start: s.start,
                        end: s.end,
                        matched: false,
                    });
                }
                previous = s.matched;
            }
            merged.reverse();
        }
    }
    for s in merged {
        if !s.matched && s.end > s.start {
            out.push(Piece {
                text: piece.text[s.start..s.end].to_vec(),
                first: piece.first && s.start == 0,
            });
        }
    }
    Ok(())
}

/// Upstream: `steps.zig:369  pub const Decoder`.
#[derive(Clone, Debug)]
pub enum Decoder {
    Sequence(Vec<Decoder>),
    ByteLevel,
    ByteFallback,
    Fuse,
    Replace {
        pattern: Pattern,
        content: Vec<u8>,
    },
    Strip {
        content: u32,
        start: usize,
        stop: usize,
    },
    Metaspace {
        replacement: u32,
        scheme: Scheme,
    },
    WordPiece {
        prefix: Vec<u8>,
        cleanup: bool,
    },
}

impl Decoder {
    /// Upstream: `steps.zig:379  pub fn parse`.
    pub fn parse(v: &Value) -> Result<Decoder, Error> {
        let kind = string(v, "type").ok_or(Error::UnsupportedDecoder)?;
        match kind {
            "Sequence" => {
                let list = field(v, "decoders").ok_or(Error::InvalidTokenizer)?;
                let list = list.as_array().ok_or(Error::InvalidTokenizer)?;
                let mut items = Vec::with_capacity(list.len());
                for item in list {
                    items.push(Decoder::parse(item)?);
                }
                Ok(Decoder::Sequence(items))
            }
            "ByteLevel" => Ok(Decoder::ByteLevel),
            "ByteFallback" => Ok(Decoder::ByteFallback),
            "Fuse" => Ok(Decoder::Fuse),
            "Replace" => Ok(Decoder::Replace {
                pattern: Pattern::parse(field(v, "pattern"))?,
                content: string(v, "content")
                    .ok_or(Error::InvalidTokenizer)?
                    .as_bytes()
                    .to_vec(),
            }),
            "Strip" => {
                let content = string(v, "content").ok_or(Error::InvalidTokenizer)?;
                Ok(Decoder::Strip {
                    content: char(content.as_bytes())?,
                    start: count(v, "start", 0),
                    stop: count(v, "stop", 0),
                })
            }
            "Metaspace" => {
                let replacement = string(v, "replacement").ok_or(Error::InvalidTokenizer)?;
                Ok(Decoder::Metaspace {
                    replacement: char(replacement.as_bytes())?,
                    scheme: scheme(v)?,
                })
            }
            "WordPiece" => Ok(Decoder::WordPiece {
                prefix: string(v, "prefix").unwrap_or("##").as_bytes().to_vec(),
                cleanup: flag(v, "cleanup", true),
            }),
            _ => Err(Error::UnsupportedDecoder),
        }
    }

    /// Only token-local chains can supply exact bytes independently of
    /// adjacent tokens.
    ///
    /// Upstream: `steps.zig:393  pub fn tokenLocal`.
    #[must_use]
    pub fn token_local(&self) -> bool {
        let mut joined = false;
        self.local_chain(&mut joined)
    }

    /// Upstream: `steps.zig:398  fn localChain`.
    fn local_chain(&self, joined: &mut bool) -> bool {
        match self {
            Decoder::ByteLevel | Decoder::ByteFallback => {
                if *joined {
                    return false;
                }
                *joined = true;
                true
            }
            Decoder::Fuse => {
                *joined = true;
                true
            }
            Decoder::Replace { pattern, .. } => !*joined && matches!(pattern, Pattern::Literal(_)),
            Decoder::Sequence(items) => {
                for item in items {
                    if !item.local_chain(joined) {
                        return false;
                    }
                }
                true
            }
            _ => false,
        }
    }

    /// Runs the decoder chain and joins its output, like tokenizers'
    /// `Decoder::decode`.
    ///
    /// Upstream: `steps.zig:419  pub fn decode`.
    pub fn decode(&self, ctx: &mut Context, tokens: &[Vec<u8>]) -> Result<Vec<u8>, Error> {
        let parts = self.chain(ctx, tokens)?;
        let mut out = Vec::new();
        for part in parts {
            out.extend_from_slice(&part);
        }
        Ok(out)
    }

    /// Upstream: `steps.zig:423  fn chain`.
    fn chain(&self, ctx: &mut Context, tokens: &[Vec<u8>]) -> Result<Vec<Vec<u8>>, Error> {
        match self {
            Decoder::Sequence(steps) => {
                let mut current = tokens.to_vec();
                for step in steps {
                    current = step.chain(ctx, &current)?;
                }
                Ok(current)
            }
            Decoder::ByteLevel => {
                let mut bytes: Vec<u8> = Vec::new();
                for token in tokens {
                    let start = bytes.len();
                    let mut i: usize = 0;
                    let mut mapped = true;
                    while i < token.len() {
                        if std::str::from_utf8(&token[i..]).is_err() && token[i] >= 0x80 {
                            // Safe guard for non-UTF-8 token bytes (upstream's
                            // decodeAt assumes valid UTF-8): leave the token raw.
                            mapped = false;
                            break;
                        }
                        let c = unicode::decode_at(token, i);
                        if c.cp >= CHAR_BYTES.len() as u32 || CHAR_BYTES[c.cp as usize] < 0 {
                            mapped = false;
                            break;
                        }
                        bytes.push(CHAR_BYTES[c.cp as usize] as u8);
                        i += c.len;
                    }
                    if !mapped {
                        bytes.truncate(start);
                        bytes.extend_from_slice(token);
                    }
                }
                if ctx.raw_bytes {
                    return Ok(vec![bytes]);
                }
                let text = String::from_utf8_lossy(&bytes).into_owned().into_bytes();
                Ok(vec![text])
            }
            Decoder::ByteFallback => {
                let mut out: Vec<Vec<u8>> = Vec::new();
                let mut pending: Vec<u8> = Vec::new();
                for (i, token) in tokens.iter().enumerate() {
                    let byte = byte_token(token);
                    if let Some(b) = byte {
                        pending.push(b);
                    }
                    if (byte.is_none() || i + 1 == tokens.len()) && !pending.is_empty() {
                        if ctx.raw_bytes || std::str::from_utf8(&pending).is_ok() {
                            out.push(pending.clone());
                        } else {
                            for _ in &pending {
                                out.push("\u{FFFD}".as_bytes().to_vec());
                            }
                        }
                        pending.clear();
                    }
                    if byte.is_none() {
                        out.push(token.clone());
                    }
                }
                Ok(out)
            }
            Decoder::Fuse => {
                let mut joined = Vec::new();
                for token in tokens {
                    joined.extend_from_slice(token);
                }
                Ok(vec![joined])
            }
            Decoder::Replace { pattern, content } => {
                let mut out = Vec::with_capacity(tokens.len());
                for token in tokens {
                    out.push(pattern.replace(ctx, token, content)?);
                }
                Ok(out)
            }
            Decoder::Strip {
                content,
                start,
                stop,
            } => {
                let mut out = Vec::with_capacity(tokens.len());
                for token in tokens {
                    let mut lo: usize = 0;
                    let mut n: usize = 0;
                    while n < *start && lo < token.len() {
                        let c = unicode::decode_at(token, lo);
                        if c.cp != *content {
                            break;
                        }
                        lo += c.len;
                        n += 1;
                    }
                    let mut hi = token.len();
                    n = 0;
                    while n < *stop && hi > lo {
                        let mut at = hi - 1;
                        while at > 0 && (token[at] & 0xC0) == 0x80 {
                            at -= 1;
                        }
                        if unicode::decode_at(token, at).cp != *content {
                            break;
                        }
                        hi = at;
                        n += 1;
                    }
                    out.push(token[lo..hi].to_vec());
                }
                Ok(out)
            }
            Decoder::Metaspace {
                replacement,
                scheme,
            } => {
                let mut out = Vec::with_capacity(tokens.len());
                for (n, token) in tokens.iter().enumerate() {
                    let mut text = Vec::new();
                    let mut i: usize = 0;
                    while i < token.len() {
                        let c = unicode::decode_at(token, i);
                        if c.cp != *replacement {
                            text.extend_from_slice(&token[i..i + c.len]);
                        } else if n != 0 || *scheme == Scheme::Never {
                            text.push(b' ');
                        }
                        i += c.len;
                    }
                    out.push(text);
                }
                Ok(out)
            }
            Decoder::WordPiece { prefix, cleanup } => {
                let mut out = Vec::with_capacity(tokens.len());
                for (n, token) in tokens.iter().enumerate() {
                    let text = if n != 0 {
                        if token.starts_with(prefix) {
                            token[prefix.len()..].to_vec()
                        } else {
                            let mut spaced = Vec::with_capacity(token.len() + 1);
                            spaced.push(b' ');
                            spaced.extend_from_slice(token);
                            spaced
                        }
                    } else {
                        token.clone()
                    };
                    if *cleanup {
                        out.push(cleanup_text(&text));
                    } else {
                        out.push(text);
                    }
                }
                Ok(out)
            }
        }
    }
}

/// Upstream: `steps.zig:456` byte-fallback token spelling `<0xHH>`.
fn byte_token(token: &[u8]) -> Option<u8> {
    if token.len() == 6 && token.starts_with(b"<0x") && token[5] == b'>' {
        let hi = token[3];
        let lo = token[4];
        if hi.is_ascii_hexdigit() && lo.is_ascii_hexdigit() {
            let digit = |b: u8| -> u8 {
                if b.is_ascii_digit() {
                    b - b'0'
                } else {
                    b.to_ascii_uppercase() - b'A' + 10
                }
            };
            return Some((digit(hi) << 4) | digit(lo));
        }
    }
    None
}

fn replace_all(hay: &[u8], needle: &[u8], content: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut at = 0;
    while let Some(found) = find_subslice(hay, needle, at) {
        out.extend_from_slice(&hay[at..found]);
        out.extend_from_slice(content);
        at = found + needle.len();
    }
    out.extend_from_slice(&hay[at..]);
    out
}

/// Upstream: `steps.zig:521  fn cleanup`.
fn cleanup_text(token: &[u8]) -> Vec<u8> {
    let pairs: [(&[u8], &[u8]); 11] = [
        (b" .", b"."),
        (b" ?", b"?"),
        (b" !", b"!"),
        (b" ,", b","),
        (b" ' ", b"'"),
        (b" n't", b"n't"),
        (b" 'm", b"'m"),
        (b" do not", b" don't"),
        (b" 's", b"'s"),
        (b" 've", b"'ve"),
        (b" 're", b"'re"),
    ];
    let mut text = token.to_vec();
    for (from, to) in pairs {
        text = replace_all(&text, from, to);
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    fn json(text: &str) -> Value {
        serde_json::from_str(text).expect("test JSON")
    }

    /// Upstream: `steps.zig:528  test "byte-level alphabet"`.
    #[test]
    fn byte_level_alphabet() {
        assert_eq!(BYTE_CHARS[usize::from(b' ')], 0x120);
        assert_eq!(BYTE_CHARS[usize::from(b'\n')], 0x10A);
        assert_eq!(BYTE_CHARS[0xAD], 0x143);
        assert_eq!(BYTE_CHARS[usize::from(b'A')], u32::from(b'A'));
        assert_eq!(CHAR_BYTES[0x143], 0xAD);
    }

    /// Upstream: `steps.zig:536  test "split behaviors match tokenizers"`.
    #[test]
    fn split_behaviors_match_tokenizers() {
        let mut ctx = Context::default();
        let cases: [(Behavior, &[&str]); 5] = [
            (Behavior::Removed, &["the", "final", "countdown"]),
            (
                Behavior::Isolated,
                &["the", "-", "final", "-", "-", "countdown"],
            ),
            (
                Behavior::MergedWithPrevious,
                &["the-", "final-", "-", "countdown"],
            ),
            (
                Behavior::MergedWithNext,
                &["the", "-final", "-", "-countdown"],
            ),
            (
                Behavior::Contiguous,
                &["the", "-", "final", "--", "countdown"],
            ),
        ];
        for (behavior, want) in cases {
            let mut out = Vec::new();
            split_piece(
                &mut ctx,
                &mut out,
                &Piece {
                    text: b"the-final--countdown".to_vec(),
                    first: true,
                },
                &Pattern::Literal(b"-".to_vec()),
                behavior,
                false,
            )
            .unwrap();
            let got: Vec<String> = out
                .iter()
                .map(|p| String::from_utf8(p.text.clone()).unwrap())
                .collect();
            assert_eq!(got, want, "{behavior:?}");
        }
    }

    /// Upstream: `steps.zig:555  test "Digits splits as tokenizers' does"`.
    #[test]
    fn digits_splits_each_digit_or_each_run() {
        let cases = [
            (
                r#"{"type": "Digits", "individual_digits": true}"#,
                &["a", "1", "2", "3", "b", "4"][..],
            ),
            (
                r#"{"type": "Digits", "individual_digits": false}"#,
                &["a", "123", "b", "4"][..],
            ),
        ];
        for (text, want) in cases {
            let p = PreTokenizer::parse(&json(text)).unwrap();
            let PreTokenizer::Split {
                pattern, behavior, ..
            } = &p
            else {
                panic!("Digits parses as Split");
            };
            let mut ctx = Context::default();
            let mut out = Vec::new();
            split_piece(
                &mut ctx,
                &mut out,
                &Piece {
                    text: b"a123b4".to_vec(),
                    first: true,
                },
                pattern,
                *behavior,
                false,
            )
            .unwrap();
            let got: Vec<String> = out
                .iter()
                .map(|p| String::from_utf8(p.text.clone()).unwrap())
                .collect();
            assert_eq!(got, want);
        }
    }

    /// Port-added: PreTokenizer parse defaults, Metaspace first-scheme scan,
    /// ByteLevel splitting and unknown-kind refusals mirror `steps.zig:240-285`.
    #[test]
    fn pretokenizer_parse_and_apply_shapes() {
        // ByteLevel without regex maps bytes to the GPT-2 alphabet, with prefix space.
        let p = PreTokenizer::parse(&json(
            r#"{"type":"ByteLevel","add_prefix_space":false,"use_regex":false}"#,
        ))
        .unwrap();
        let mut ctx = Context::default();
        let mut pieces = vec![Piece {
            text: b"ab".to_vec(),
            first: true,
        }];
        p.apply(&mut ctx, &mut pieces).unwrap();
        let texts: Vec<Vec<u8>> = pieces.iter().map(|p| p.text.clone()).collect();
        assert_eq!(texts, vec![b"ab".to_vec()]);

        // Default ByteLevel prepends a space and splits with the GPT-2 regex.
        let p = PreTokenizer::parse(&json(r#"{"type":"ByteLevel"}"#)).unwrap();
        let mut pieces = vec![Piece {
            text: b"hi!".to_vec(),
            first: true,
        }];
        p.apply(&mut ctx, &mut pieces).unwrap();
        let decoded: Vec<String> = pieces
            .iter()
            .map(|p| String::from_utf8(p.text.clone()).unwrap())
            .collect();
        assert_eq!(decoded, vec!["Ġhi", "!"]);
        assert!(!pieces[0].text.is_empty());

        // Metaspace: first scheme sits at the leading segment or nested after another split.
        let p = PreTokenizer::parse(&json(
            r#"{"type":"Sequence","pretokenizers":[{"type":"WhitespaceSplit"},{"type":"Metaspace","replacement":"▁","prepend_scheme":"first","split":true}]}"#,
        ))
        .unwrap();
        assert_eq!(p.first_scheme(), FirstScheme::Nested);
        let p = PreTokenizer::parse(&json(
            r#"{"type":"Metaspace","replacement":"▁","prepend_scheme":"first","split":true}"#,
        ))
        .unwrap();
        assert_eq!(p.first_scheme(), FirstScheme::Leading);
        let p = PreTokenizer::parse(&json(
            r#"{"type":"Metaspace","replacement":"▁","prepend_scheme":"always","split":false}"#,
        ))
        .unwrap();
        assert_eq!(p.first_scheme(), FirstScheme::None);

        // WhitespaceSplit drops runs and keeps the first flag on a leading piece only.
        let p = PreTokenizer::parse(&json(r#"{"type":"WhitespaceSplit"}"#)).unwrap();
        let mut pieces = vec![Piece {
            text: b"  a  b ".to_vec(),
            first: true,
        }];
        p.apply(&mut ctx, &mut pieces).unwrap();
        let got: Vec<(String, bool)> = pieces
            .iter()
            .map(|p| (String::from_utf8(p.text.clone()).unwrap(), p.first))
            .collect();
        assert_eq!(
            got,
            vec![("a".to_string(), false), ("b".to_string(), false),]
        );

        // Refusals: unknown kinds and malformed fields.
        assert_eq!(
            PreTokenizer::parse(&json(r#"{"type":"CharLevel"}"#)).unwrap_err(),
            Error::UnsupportedPreTokenizer
        );
        assert_eq!(
            PreTokenizer::parse(&json(
                r#"{"type":"Split","behavior":"Bogus","pattern":{"String":"x"}}"#
            ))
            .unwrap_err(),
            Error::InvalidTokenizer
        );
        assert_eq!(
            PreTokenizer::parse(&json(r#"{"type":"Metaspace","replacement":"ab"}"#)).unwrap_err(),
            Error::InvalidTokenizer
        );
        assert_eq!(
            PreTokenizer::parse(&json(
                r#"{"type":"Metaspace","replacement":"▁","prepend_scheme":"sometimes"}"#
            ))
            .unwrap_err(),
            Error::InvalidTokenizer
        );
        // Split records the verified fast scanner kind when the o200k pattern matches.
        let p = PreTokenizer::parse(&json(&format!(
            r#"{{"type":"Split","behavior":"Isolated","pattern":{{"Regex":{}}}}}"#,
            serde_json::to_string(fast_split::O200K_PATTERN).unwrap()
        )))
        .unwrap();
        assert!(matches!(
            p,
            PreTokenizer::Split {
                fast_split: Some(fast_split::Kind::O200k),
                ..
            }
        ));
    }

    /// Port-added: normalizer parse/apply for Replace alignment, Prepend, Strip
    /// and Sequence mirror `steps.zig:128-203`; the NFC/NFD/NFKC/NFKD table gap
    /// is explicit.
    #[test]
    fn normalizer_replace_prepend_strip_and_unicode_gap() {
        let mut ctx = Context::default();
        let n = Normalizer::parse(&json(
            r#"{"type":"Replace","pattern":{"String":" "},"content":"▁"}"#,
        ))
        .unwrap();
        let mut zero = 5usize;
        let out = n.apply(&mut ctx, b"hi there", &mut zero).unwrap();
        assert_eq!(out, "hi▁there".as_bytes());
        // Alignment keeps leading original bytes through the replacement and into the gap.
        assert_eq!(zero, 7);
        assert!(!n.preserves_bytes());
        assert!(!n.has_forms());

        let n = Normalizer::parse(&json(r#"{"type":"Prepend","prepend":"▁"}"#)).unwrap();
        let mut zero = 3usize;
        assert_eq!(
            n.apply(&mut ctx, b"hi", &mut zero).unwrap(),
            "▁hi".as_bytes()
        );
        assert_eq!(zero, 6);
        assert!(!n.preserves_bytes());
        let empty = Normalizer::parse(&json(r#"{"type":"Prepend","prepend":""}"#)).unwrap();
        assert!(empty.preserves_bytes());

        let n = Normalizer::parse(&json(r#"{"type":"Strip"}"#)).unwrap();
        let mut zero = 5usize;
        assert_eq!(n.apply(&mut ctx, b"  hi \t", &mut zero).unwrap(), b"hi");
        assert_eq!(zero, 2);
        assert!(!n.preserves_bytes());
        let n = Normalizer::parse(&json(
            r#"{"type":"Strip","strip_left":false,"strip_right":false}"#,
        ))
        .unwrap();
        assert!(n.preserves_bytes());

        // Sequence: Replace then Strip, preservesBytes is all-steps.
        let n = Normalizer::parse(&json(
            r#"{"type":"Sequence","normalizers":[{"type":"Replace","pattern":{"String":"_"},"content":" "},{"type":"Strip","strip_left":true,"strip_right":false}]}"#,
        ))
        .unwrap();
        let mut zero = 3usize;
        assert_eq!(n.apply(&mut ctx, b"_hi_", &mut zero).unwrap(), b"hi ");
        assert_eq!(zero, 2);

        // Unicode normalization forms parse and flag hasForms but apply refuses: tables absent.
        for kind in ["NFC", "NFD", "NFKC", "NFKD"] {
            let n = Normalizer::parse(&json(&format!(r#"{{"type":"{kind}"}}"#))).unwrap();
            assert!(n.has_forms());
            let mut zero = 0usize;
            assert_eq!(
                n.apply(&mut ctx, b"x", &mut zero).unwrap_err(),
                Error::UnsupportedNormalizer
            );
        }
        let seq = Normalizer::parse(&json(
            r#"{"type":"Sequence","normalizers":[{"type":"Strip"},{"type":"NFKC"}]}"#,
        ))
        .unwrap();
        assert!(seq.has_forms());
        assert_eq!(
            Normalizer::parse(&json(r#"{"type":"Bogus"}"#)).unwrap_err(),
            Error::UnsupportedNormalizer
        );
        assert_eq!(
            Normalizer::parse(&json(r#"{"type":"Replace","pattern":{"String":"x"}}"#)).unwrap_err(),
            Error::InvalidTokenizer
        );
    }

    /// Port-added: decoder parse, tokenLocal/chain and the byte-level,
    /// byte-fallback, fuse, replace, strip, metaspace and wordpiece chains
    /// mirror `steps.zig:379-526` and the decoder half of
    /// `tokenizer_test.zig:229`, `:272`, `:298`, `:319`.
    #[test]
    fn decoders_parse_local_chains_and_decode() {
        let mut ctx = Context::default();
        let byte_level = Decoder::parse(&json(r#"{"type":"ByteLevel"}"#)).unwrap();
        assert!(byte_level.token_local());
        // ByteLevel pieces decode back to bytes; an incomplete UTF-8 char is replaced unless raw_bytes.
        let tokens = vec!["Ã".as_bytes().to_vec(), "©".as_bytes().to_vec()];
        assert_eq!(
            byte_level.decode(&mut ctx, &tokens).unwrap(),
            "é".as_bytes()
        );
        let tokens = vec!["Ã".as_bytes().to_vec()];
        assert_eq!(
            byte_level.decode(&mut ctx, &tokens).unwrap(),
            "\u{FFFD}".as_bytes()
        );
        ctx.raw_bytes = true;
        assert_eq!(byte_level.decode(&mut ctx, &tokens).unwrap(), vec![0xC3]);
        ctx.raw_bytes = false;

        // Sentencepiece-style chain from tokenizer_test.zig:229: Replace ▁ -> space, ByteFallback, Fuse.
        let chain = Decoder::parse(&json(
            r#"{"type":"Sequence","decoders":[{"type":"Replace","pattern":{"String":"▁"},"content":" "},{"type":"ByteFallback"},{"type":"Fuse"}]}"#,
        ))
        .unwrap();
        assert!(chain.token_local());
        let tokens = vec![
            b"hi".to_vec(),
            "▁h".as_bytes().to_vec(),
            b"<0xC3>".to_vec(),
            b"<0xA9>".to_vec(),
        ];
        assert_eq!(chain.decode(&mut ctx, &tokens).unwrap(), "hi hé".as_bytes());
        // An invalid pending byte run becomes one replacement character per byte.
        let tokens = vec![
            b"a".to_vec(),
            b"<0xC3>".to_vec(),
            b"<0x28>".to_vec(),
            b"b".to_vec(),
        ];
        let plain = Decoder::parse(&json(r#"{"type":"ByteFallback"}"#)).unwrap();
        assert_eq!(
            plain.decode(&mut ctx, &tokens).unwrap(),
            "a\u{FFFD}\u{FFFD}b".as_bytes()
        );

        // Fuse alone marks the chain joined, and a literal Replace after it is not token-local.
        let after_fuse = Decoder::parse(&json(
            r#"{"type":"Sequence","decoders":[{"type":"Fuse"},{"type":"Replace","pattern":{"String":"ab"},"content":"x"}]}"#,
        ))
        .unwrap();
        assert!(!after_fuse.token_local());
        assert_eq!(
            after_fuse
                .decode(&mut ctx, &[b"a".to_vec(), b"b".to_vec()])
                .unwrap(),
            b"x"
        );
        // Regex Replace is context-sensitive in tokenLocal; literal Replace is local.
        let literal = Decoder::parse(&json(
            r#"{"type":"Replace","pattern":{"String":"ab"},"content":"x"}"#,
        ))
        .unwrap();
        assert!(literal.token_local());
        let regex_replace = Decoder::parse(&json(
            r#"{"type":"Replace","pattern":{"Regex":"a+"},"content":"x"}"#,
        ))
        .unwrap();
        assert!(!regex_replace.token_local());

        // Strip, Metaspace and WordPiece with cleanup.
        let strip = Decoder::parse(&json(
            r#"{"type":"Strip","content":" ","start":1,"stop":1}"#,
        ))
        .unwrap();
        assert!(!strip.token_local());
        assert_eq!(strip.decode(&mut ctx, &[b" hi ".to_vec()]).unwrap(), b"hi");
        let meta = Decoder::parse(&json(
            r#"{"type":"Metaspace","replacement":"▁","prepend_scheme":"always"}"#,
        ))
        .unwrap();
        assert_eq!(
            meta.decode(
                &mut ctx,
                &["▁hi".as_bytes().to_vec(), "▁x".as_bytes().to_vec()]
            )
            .unwrap(),
            "hi x".as_bytes()
        );
        let wp = Decoder::parse(&json(r#"{"type":"WordPiece"}"#)).unwrap();
        assert_eq!(
            wp.decode(
                &mut ctx,
                &[b"hel".to_vec(), b"##lo".to_vec(), b"!".to_vec()]
            )
            .unwrap(),
            b"hello!"
        );
        let wp_clean = Decoder::parse(&json(
            "{\"type\":\"WordPiece\",\"prefix\":\"##\",\"cleanup\":true}",
        ))
        .unwrap();
        assert_eq!(
            wp_clean
                .decode(
                    &mut ctx,
                    &[
                        b"do".to_vec(),
                        b"n't".to_vec(),
                        b"do not".to_vec(),
                        b"'s".to_vec()
                    ]
                )
                .unwrap(),
            b"don't don't's"
        );

        // Refusals and fallbacks.
        assert_eq!(
            Decoder::parse(&json(r#"{"type":"Bogus"}"#)).unwrap_err(),
            Error::UnsupportedDecoder
        );
        assert_eq!(
            Decoder::parse(&json(r#"{"type":"Strip","content":"ab"}"#)).unwrap_err(),
            Error::InvalidTokenizer
        );
        assert!(
            !Decoder::parse(&json(r#"{"type":"WordPiece"}"#))
                .unwrap()
                .token_local()
        );
        let empty_ctx = Context::default();
        assert!(
            Decoder::parse(&json(r#"{"type":"Sequence","decoders":[]}"#))
                .unwrap()
                .token_local()
        );
        let _ = empty_ctx;
    }

    /// Port-added: splitPiece invert and empty-input Pattern::find behavior
    /// mirror `steps.zig:63-103, 336-367`.
    #[test]
    fn pattern_find_and_invert_behave_like_tokenizers() {
        let mut ctx = Context::default();
        let lit = Pattern::Literal(b"ab".to_vec());
        let spans = lit.find(&mut ctx, b"ab").unwrap();
        assert_eq!(
            spans,
            vec![Span {
                start: 0,
                end: 2,
                matched: true
            }]
        );
        // Empty text yields one unmatched empty span.
        assert_eq!(
            lit.find(&mut ctx, b"").unwrap(),
            vec![Span {
                start: 0,
                end: 0,
                matched: false
            }]
        );
        // Non-overlapping literal occurrences.
        assert_eq!(lit.find(&mut ctx, b"ababab").unwrap().len(), 3);
        // Invert makes literal matches unmatched and gaps matched.
        let mut out = Vec::new();
        split_piece(
            &mut ctx,
            &mut out,
            &Piece {
                text: b"the-final--countdown".to_vec(),
                first: true,
            },
            &Pattern::Literal(b"-".to_vec()),
            Behavior::Removed,
            true,
        )
        .unwrap();
        // Removed keeps only unmatched spans; inverted, the three literal dashes are the kept gaps.
        let got: String = out
            .iter()
            .map(|p| String::from_utf8(p.text.clone()).unwrap())
            .collect();
        assert_eq!(got, "---");
        // A regex pattern finds all matches through the shared matcher.
        let re = Pattern::Regex(Regex::compile("\\p{L}+").unwrap());
        let spans = re.find(&mut ctx, "a1b".as_bytes()).unwrap();
        let matched: Vec<&[u8]> = spans
            .iter()
            .filter(|s| s.matched)
            .map(|s| &"a1b".as_bytes()[s.start..s.end])
            .collect();
        assert_eq!(matched, vec![b"a".as_slice(), b"b".as_slice()]);
    }
}
