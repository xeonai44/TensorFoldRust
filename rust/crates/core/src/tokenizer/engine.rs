//! Host tokenizer engine: tokenizer.json parsing, added tokens, encode/decode
//! and request-masked encode.
//!
//! Port of `zig/src/core/tokenizer/tokenizer.zig` (554 lines) with the host
//! subsets of `steps.zig` and `model.zig` it needs, over the already-ported
//! `regex`, `unicode`, `trie`, `memo`, `fast_bpe`, `fast_bpe_parallel` and
//! `fast_split` helpers. Per ADR-003 the production Rust tokenizer remains the
//! `tokenizers` crate; this module is the self-contained host engine the Zig
//! tests describe.
//!
//! Adaptations (labelled where used):
//! - Owned `Vec`/`String`/`HashMap` replace Zig allocators; fallible allocator
//!   channels (`Allocator.Error`, `FixedBufferAllocator` budgets, the
//!   FailingAllocator stack-scratch walk at `tokenizer_test.zig:247`) become
//!   infallible Rust growth and are not observable.
//! - `serde_json::Value` replaces `std.json.Scanner`; the upstream 900-level
//!   nesting pre-scan (`json_depth.zig`) is kept and returns
//!   `Error::TokenizerNestingTooDeep` before parsing.
//! - Unicode normalization uses the upstream Unicode 9.0 tables translated
//!   verbatim into `engine_norm_data.rs` (concurrent tf-226 owns the newer
//!   Unicode 16 `unicode_normalize` surface, which this module does not name).
//! - Supported host subset: Normalizer Sequence/NFC/NFD/NFKC/NFKD/Replace/
//!   Prepend/Strip; PreTokenizer Sequence/Split/ByteLevel/Metaspace/
//!   WhitespaceSplit/Digits; Decoder Sequence/ByteLevel/ByteFallback/Fuse/
//!   Replace/Strip/Metaspace/WordPiece; models BPE/WordPiece/WordLevel.
//!   ByteLevel's hard-coded GPT-2 regex is parsed from the tokenizer.json
//!   `use_regex` flag through `regex::Regex` like every other pattern.
//! - `loadTokenizer`'s Qwen2 slow file conversion (`qwen2_slow.zig`) is a
//!   separate multi-file converter and stays a documented gap; `parse` takes
//!   the JSON text.

use std::collections::{HashMap, HashSet};

use serde_json::Value;

use super::engine_norm_data as nd;
use super::fast_bpe::{self, BpeModel};
use super::fast_bpe_parallel;
use super::fast_split;
use super::memo::{MIN_BYTES, Memo};
use super::regex::{Matcher, Regex};
use super::trie::{MaskWork, Trie};
use super::unicode;

pub const MAX_DEPTH: usize = 900;
/// `model.zig:10  pub const max_id`.
pub const MAX_ID: u32 = (1 << 24) - 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidTokenizer,
    UnsupportedAddedToken,
    UnsupportedModel,
    UnsupportedNormalizer,
    UnsupportedPreTokenizer,
    UnsupportedDecoder,
    UnknownTokenMissing,
    BadRequestSpans,
    UnsafeAddedTokenMask,
    UnsafeNormalizedAddedTokenMask,
    TokenizerNestingTooDeep,
    RegexUnsupported,
    RegexBudget,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for Error {}

impl From<super::regex::Error> for Error {
    fn from(e: super::regex::Error) -> Error {
        match e {
            super::regex::Error::RegexBudget => Error::RegexBudget,
            _ => Error::RegexUnsupported,
        }
    }
}

pub type Span = [usize; 2];

/// Whether arrays/objects in `json` nest deeper than `limit`; brackets inside
/// strings and escapes do not count (`json_depth.zig:8  deeperThan`).
#[must_use]
pub fn deeper_than(json: &str, limit: usize) -> bool {
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    for &ch in json.as_bytes() {
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == b'\\' {
                escaped = true;
            } else if ch == b'"' {
                in_string = false;
            }
            continue;
        }
        match ch {
            b'"' => in_string = true,
            b'[' | b'{' => {
                depth += 1;
                if depth > limit {
                    return true;
                }
            }
            b']' | b'}' => depth = depth.saturating_sub(1),
            _ => {}
        }
    }
    false
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AddedToken {
    pub id: u32,
    pub content: String,
    pub special: bool,
    pub lstrip: bool,
    pub rstrip: bool,
    pub normalized: bool,
}

#[derive(Clone, Debug)]
enum Pattern {
    Literal(Vec<u8>),
    Regex(Regex),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form {
    Nfc,
    Nfd,
    Nfkc,
    Nfkd,
}

#[derive(Clone, Debug)]
enum Normalizer {
    Sequence(Vec<Normalizer>),
    Form(Form),
    Replace { pattern: Pattern, content: Vec<u8> },
    Prepend(Vec<u8>),
    Strip { left: bool, right: bool },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Behavior {
    Removed,
    Isolated,
    MergedWithPrevious,
    MergedWithNext,
    Contiguous,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Scheme {
    Always,
    First,
    Never,
}

#[derive(Clone, Debug)]
enum PreTokenizer {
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

#[derive(Clone, Debug)]
enum Decoder {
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Bpe,
    WordPiece,
    WordLevel,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Merge {
    rank: u32,
    id: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Piece {
    text: Vec<u8>,
    first: bool,
}

#[derive(Clone, Debug)]
struct Pre {
    text: Vec<u8>,
    zero: usize,
}

fn field<'a>(v: &'a Value, key: &str) -> Option<&'a Value> {
    match v.get(key) {
        None | Some(Value::Null) => None,
        Some(x) => Some(x),
    }
}

fn string<'a>(v: &'a Value, key: &str) -> Option<&'a str> {
    field(v, key).and_then(Value::as_str)
}

fn flag(v: &Value, key: &str, default: bool) -> bool {
    field(v, key).and_then(Value::as_bool).unwrap_or(default)
}

fn count(v: &Value, key: &str, default: usize) -> usize {
    field(v, key)
        .and_then(Value::as_u64)
        .and_then(|n| usize::try_from(n).ok())
        .unwrap_or(default)
}

fn parse_char(s: &str) -> Result<u32, Error> {
    let bytes = s.as_bytes();
    if bytes.is_empty() || std::str::from_utf8(bytes).is_err() {
        return Err(Error::InvalidTokenizer);
    }
    let d = unicode::decode_at(bytes, 0);
    if d.len != bytes.len() {
        return Err(Error::InvalidTokenizer);
    }
    Ok(d.cp)
}

impl Pattern {
    fn parse(v: &Value) -> Result<Pattern, Error> {
        if let Some(s) = string(v, "String") {
            return Ok(Pattern::Literal(s.as_bytes().to_vec()));
        }
        if let Some(s) = string(v, "Regex") {
            return Ok(Pattern::Regex(Regex::compile(s)?));
        }
        Err(Error::InvalidTokenizer)
    }

    fn find(&self, s: &[u8]) -> Result<Vec<(usize, usize, bool)>, Error> {
        if s.is_empty() {
            return Ok(vec![(0, 0, false)]);
        }
        let mut hits: Vec<[usize; 2]> = Vec::new();
        match self {
            Pattern::Literal(lit) => {
                if !lit.is_empty() {
                    let mut at = 0usize;
                    while let Some(rel) =
                        s[at..].windows(lit.len()).position(|w| w == lit.as_slice())
                    {
                        let start = at + rel;
                        hits.push([start, start + lit.len()]);
                        at = start + lit.len();
                    }
                }
            }
            Pattern::Regex(re) => {
                let mut m = Matcher::new();
                re.find_all(&mut m, s, &mut hits)?;
            }
        }
        let mut spans = Vec::new();
        let mut prev = 0usize;
        for hit in hits {
            if prev != hit[0] {
                spans.push((prev, hit[0], false));
            }
            spans.push((hit[0], hit[1], true));
            prev = hit[1];
        }
        if prev != s.len() {
            spans.push((prev, s.len(), false));
        }
        Ok(spans)
    }

    fn replace(&self, s: &[u8], content: &[u8]) -> Result<Vec<u8>, Error> {
        let mut out = Vec::new();
        for (start, end, matched) in self.find(s)? {
            if matched {
                out.extend_from_slice(content);
            } else {
                out.extend_from_slice(&s[start..end]);
            }
        }
        Ok(out)
    }
}

// ---- normalization (`unicode.zig:180-230`, Unicode 9.0 tables) ----

fn combining_class(cp: u32) -> u8 {
    if cp < 0x300 {
        return 0;
    }
    let table = &nd::COMBINING;
    let (mut lo, mut hi) = (0usize, table.len());
    while lo < hi {
        let mid = (lo + hi) / 2;
        let run = table[mid];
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

fn decomposition(cp: u32) -> Option<(u32, u32)> {
    let table = &nd::DECOMPOSITIONS;
    let (mut lo, mut hi) = (0usize, table.len());
    while lo < hi {
        let mid = (lo + hi) / 2;
        let entry = table[mid];
        if cp < entry[0] {
            hi = mid;
        } else if cp > entry[0] {
            lo = mid + 1;
        } else {
            return Some((entry[1], entry[2]));
        }
    }
    None
}

fn compatibility(cp: u32) -> Option<&'static [u32]> {
    let table = &nd::COMPATIBILITY;
    let (mut lo, mut hi) = (0usize, table.len());
    while lo < hi {
        let mid = (lo + hi) / 2;
        let entry = table[mid];
        if cp < entry[0] {
            hi = mid;
        } else if cp > entry[0] {
            lo = mid + 1;
        } else {
            let start = entry[1] as usize;
            let len = entry[2] as usize;
            return Some(&nd::COMPATIBILITY_SEQUENCES[start..start + len]);
        }
    }
    None
}

fn compose(first: u32, second: u32) -> Option<u32> {
    const S_BASE: u32 = 0xAC00;
    const L_BASE: u32 = 0x1100;
    const V_BASE: u32 = 0x1161;
    const T_BASE: u32 = 0x11A7;
    const T_COUNT: u32 = 28;
    const N_COUNT: u32 = 21 * T_COUNT;
    const S_COUNT: u32 = 19 * N_COUNT;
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
    let table = &nd::COMPOSITIONS;
    let (mut lo, mut hi) = (0usize, table.len());
    while lo < hi {
        let mid = (lo + hi) / 2;
        let entry = table[mid];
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

fn decompose_into(cp: u32, compat: bool, out: &mut Vec<(u32, u8)>) {
    const S_BASE: u32 = 0xAC00;
    const L_BASE: u32 = 0x1100;
    const V_BASE: u32 = 0x1161;
    const T_BASE: u32 = 0x11A7;
    const T_COUNT: u32 = 28;
    const N_COUNT: u32 = 21 * T_COUNT;
    const S_COUNT: u32 = 19 * N_COUNT;
    if compat {
        if let Some(parts) = compatibility(cp) {
            for &part in parts {
                decompose_into(part, true, out);
            }
            return;
        }
    }
    if (S_BASE..S_BASE + S_COUNT).contains(&cp) {
        let index = cp - S_BASE;
        out.push((L_BASE + index / N_COUNT, 0));
        out.push((V_BASE + index % N_COUNT / T_COUNT, 0));
        if index % T_COUNT != 0 {
            out.push((T_BASE + index % T_COUNT, 0));
        }
    } else if let Some((a, b)) = decomposition(cp) {
        decompose_into(a, compat, out);
        if b != 0 {
            decompose_into(b, compat, out);
        }
    } else {
        out.push((cp, combining_class(cp)));
    }
}

fn append_codepoint(out: &mut Vec<u8>, cp: u32) {
    if let Some(c) = char::from_u32(cp) {
        let mut buf = [0u8; 4];
        out.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
    }
}

/// Canonical or compatibility normalization of valid UTF-8 (`unicode.zig:180
/// normalize`), including the stable-prefix shortcut.
#[must_use]
pub fn normalize(text: &[u8], form: Form) -> Vec<u8> {
    let limit: u8 = if form == Form::Nfc { 0xCC } else { 0x80 };
    let Some(mut suffix) = text.iter().position(|&b| b >= limit) else {
        return text.to_vec();
    };
    if suffix > 0 {
        suffix -= 1;
        while text[suffix] & 0xC0 == 0x80 {
            suffix -= 1;
        }
    }
    let mut items: Vec<(u32, u8)> = Vec::new();
    let mut i = suffix;
    while i < text.len() {
        let at = unicode::decode_at(text, i);
        decompose_into(at.cp, matches!(form, Form::Nfkc | Form::Nfkd), &mut items);
        i += at.len;
    }
    let mut start = 0usize;
    while start < items.len() {
        if items[start].1 == 0 {
            start += 1;
            continue;
        }
        let mut end = start;
        while end < items.len() && items[end].1 != 0 {
            end += 1;
        }
        // Stable insertion sort by combining class (unicode.zig:210).
        for k in start + 1..end {
            let key = items[k];
            let mut j = k;
            while j > start && items[j - 1].1 > key.1 {
                items[j] = items[j - 1];
                j -= 1;
            }
            items[j] = key;
        }
        start = end;
    }
    let mut len = items.len();
    if matches!(form, Form::Nfc | Form::Nfkc) && !items.is_empty() {
        let mut starter = 0usize;
        let mut last: u16 = if items[0].1 == 0 { 0 } else { 256 };
        len = 1;
        for k in 1..items.len() {
            let item = items[k];
            if last < u16::from(item.1) || last == 0 {
                if let Some(composite) = compose(items[starter].0, item.0) {
                    items[starter].0 = composite;
                    continue;
                }
            }
            if item.1 == 0 {
                starter = len;
            }
            last = u16::from(item.1);
            items[len] = item;
            len += 1;
        }
    }
    let mut out = Vec::with_capacity(text.len() + 8);
    out.extend_from_slice(&text[..suffix]);
    for &(cp, _) in &items[..len] {
        append_codepoint(&mut out, cp);
    }
    out
}

impl Normalizer {
    fn parse(v: &Value) -> Result<Normalizer, Error> {
        let kind = string(v, "type").ok_or(Error::UnsupportedNormalizer)?;
        match kind {
            "Sequence" => {
                let list = field(v, "normalizers").ok_or(Error::InvalidTokenizer)?;
                let items = list.as_array().ok_or(Error::InvalidTokenizer)?;
                let mut steps = Vec::with_capacity(items.len());
                for item in items {
                    steps.push(Normalizer::parse(item)?);
                }
                Ok(Normalizer::Sequence(steps))
            }
            "NFC" => Ok(Normalizer::Form(Form::Nfc)),
            "NFD" => Ok(Normalizer::Form(Form::Nfd)),
            "NFKC" => Ok(Normalizer::Form(Form::Nfkc)),
            "NFKD" => Ok(Normalizer::Form(Form::Nfkd)),
            "Replace" => {
                let pattern = Pattern::parse(field(v, "pattern").ok_or(Error::InvalidTokenizer)?)?;
                let content = string(v, "content").ok_or(Error::InvalidTokenizer)?;
                Ok(Normalizer::Replace {
                    pattern,
                    content: content.as_bytes().to_vec(),
                })
            }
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

    fn preserves_bytes(&self) -> bool {
        match self {
            Normalizer::Sequence(items) => items.iter().all(Normalizer::preserves_bytes),
            Normalizer::Prepend(prefix) => prefix.is_empty(),
            Normalizer::Strip { left, right } => !*left && !*right,
            _ => false,
        }
    }

    fn has_forms(&self) -> bool {
        match self {
            Normalizer::Sequence(steps) => steps.iter().any(Normalizer::has_forms),
            Normalizer::Form(_) => true,
            _ => false,
        }
    }

    fn apply(&self, s: &[u8], zero: &mut usize) -> Result<Vec<u8>, Error> {
        match self {
            Normalizer::Sequence(steps) => {
                let mut text = s.to_vec();
                for step in steps {
                    text = step.apply(&text, zero)?;
                }
                Ok(text)
            }
            Normalizer::Form(form) => Ok(normalize(s, *form)),
            Normalizer::Replace { pattern, content } => {
                let mut out = Vec::new();
                let mut lead = true;
                let mut kept = 0usize;
                for (start, end, matched) in pattern.find(s)? {
                    let piece: &[u8] = if matched { content } else { &s[start..end] };
                    out.extend_from_slice(piece);
                    if !lead {
                        continue;
                    }
                    let covered = if matched {
                        if start < *zero { piece.len() } else { 0 }
                    } else {
                        piece.len().min(zero.saturating_sub(start))
                    };
                    kept += covered;
                    lead = covered == piece.len();
                }
                *zero = kept;
                Ok(out)
            }
            Normalizer::Prepend(p) => {
                if s.is_empty() {
                    return Ok(Vec::new());
                }
                if *zero > 0 {
                    *zero += p.len();
                }
                let mut out = p.clone();
                out.extend_from_slice(s);
                Ok(out)
            }
            Normalizer::Strip { left, right } => {
                let mut start = 0usize;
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
                        while s[at] & 0xC0 == 0x80 {
                            at -= 1;
                        }
                        if !unicode::is_space(unicode::decode_at(s, at).cp) {
                            break;
                        }
                        end = at;
                    }
                }
                *zero = (*zero).saturating_sub(start).min(end - start);
                Ok(s[start..end].to_vec())
            }
        }
    }
}

impl PreTokenizer {
    fn parse(v: &Value) -> Result<PreTokenizer, Error> {
        let kind = string(v, "type").ok_or(Error::UnsupportedPreTokenizer)?;
        match kind {
            "Sequence" => {
                let list = field(v, "pretokenizers").ok_or(Error::InvalidTokenizer)?;
                let items = list.as_array().ok_or(Error::InvalidTokenizer)?;
                let mut steps = Vec::with_capacity(items.len());
                for item in items {
                    steps.push(PreTokenizer::parse(item)?);
                }
                Ok(PreTokenizer::Sequence(steps))
            }
            "Split" => {
                let behavior = match string(v, "behavior").ok_or(Error::InvalidTokenizer)? {
                    "Removed" => Behavior::Removed,
                    "Isolated" => Behavior::Isolated,
                    "MergedWithPrevious" => Behavior::MergedWithPrevious,
                    "MergedWithNext" => Behavior::MergedWithNext,
                    "Contiguous" => Behavior::Contiguous,
                    _ => return Err(Error::InvalidTokenizer),
                };
                let pat_value = field(v, "pattern").ok_or(Error::InvalidTokenizer)?;
                let fast_split = string(pat_value, "Regex").and_then(fast_split::detect);
                let pattern = Pattern::parse(pat_value)?;
                Ok(PreTokenizer::Split {
                    pattern,
                    behavior,
                    invert: flag(v, "invert", false),
                    fast_split,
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
                let _ = parse_char(replacement)?;
                Ok(PreTokenizer::Metaspace {
                    replacement: replacement.as_bytes().to_vec(),
                    scheme: parse_scheme(v)?,
                    split: flag(v, "split", true),
                })
            }
            "WhitespaceSplit" => Ok(PreTokenizer::WhitespaceSplit),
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

    fn scan_first(&self, leading: bool) -> u8 {
        // 0 none, 1 leading, 2 nested
        match self {
            PreTokenizer::Metaspace { scheme, .. } => {
                if *scheme != Scheme::First {
                    0
                } else if leading {
                    1
                } else {
                    2
                }
            }
            PreTokenizer::Sequence(steps) => {
                let mut found = 0u8;
                for (i, step) in steps.iter().enumerate() {
                    match step.scan_first(leading && i == 0) {
                        2 => return 2,
                        1 => found = 1,
                        _ => {}
                    }
                }
                found
            }
            _ => 0,
        }
    }

    fn apply(&self, pieces: &mut Vec<Piece>) -> Result<(), Error> {
        if let PreTokenizer::Sequence(steps) = self {
            for step in steps {
                step.apply(pieces)?;
            }
            return Ok(());
        }
        let input = std::mem::take(pieces);
        for piece in input {
            match self {
                PreTokenizer::Sequence(_) => unreachable!(),
                PreTokenizer::Split {
                    pattern,
                    behavior,
                    invert,
                    ..
                } => split_piece(pieces, &piece, pattern, *behavior, *invert)?,
                PreTokenizer::ByteLevel {
                    add_prefix_space,
                    regex,
                } => {
                    let mut text = piece.text.clone();
                    if *add_prefix_space && !text.starts_with(b" ") {
                        let mut with = vec![b' '];
                        with.extend_from_slice(&text);
                        text = with;
                    }
                    let start = pieces.len();
                    if let Some(re) = regex {
                        split_piece(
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
                        for &b in &part.text {
                            append_codepoint(&mut out, fast_bpe::byte_chars[usize::from(b)]);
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
                        Pattern::Literal(b" ".to_vec()).replace(&piece.text, replacement)?;
                    let prepend = match scheme {
                        Scheme::Always => true,
                        Scheme::First => piece.first,
                        Scheme::Never => false,
                    };
                    if prepend && !text.starts_with(replacement.as_slice()) {
                        let mut with = replacement.clone();
                        with.extend_from_slice(&text);
                        text = with;
                    }
                    if *split {
                        split_piece(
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
                    let bytes = &piece.text;
                    let mut i = 0usize;
                    let mut start = 0usize;
                    while i <= bytes.len() {
                        let d = if i < bytes.len() {
                            unicode::decode_at(bytes, i)
                        } else {
                            unicode::Decoded {
                                cp: u32::from(b' '),
                                len: 1,
                            }
                        };
                        if unicode::is_space(d.cp) {
                            if i > start {
                                pieces.push(Piece {
                                    text: bytes[start..i].to_vec(),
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

const GPT2_PATTERN: &str =
    "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+";

fn parse_scheme(v: &Value) -> Result<Scheme, Error> {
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

fn split_piece(
    out: &mut Vec<Piece>,
    piece: &Piece,
    pattern: &Pattern,
    behavior: Behavior,
    invert: bool,
) -> Result<(), Error> {
    let mut spans = pattern.find(&piece.text)?;
    if invert {
        for s in &mut spans {
            s.2 = !s.2;
        }
    }
    let mut merged: Vec<(usize, usize, bool)> = Vec::new();
    match behavior {
        Behavior::Isolated => {
            for s in spans {
                merged.push((s.0, s.1, false));
            }
        }
        Behavior::Removed => merged = spans,
        Behavior::Contiguous | Behavior::MergedWithPrevious => {
            let mut previous = false;
            for s in spans {
                let join = if behavior == Behavior::Contiguous {
                    s.2 == previous
                } else {
                    s.2 && !previous
                };
                if join && !merged.is_empty() {
                    if let Some(last) = merged.last_mut() {
                        last.1 = s.1;
                    }
                } else {
                    merged.push((s.0, s.1, false));
                }
                previous = s.2;
            }
        }
        Behavior::MergedWithNext => {
            let mut previous = false;
            for s in spans.into_iter().rev() {
                if s.2 && !previous && !merged.is_empty() {
                    if let Some(last) = merged.last_mut() {
                        last.0 = s.0;
                    }
                } else {
                    merged.push((s.0, s.1, false));
                }
                previous = s.2;
            }
            merged.reverse();
        }
    }
    for (start, end, matched) in merged {
        if !matched && end > start {
            out.push(Piece {
                text: piece.text[start..end].to_vec(),
                first: piece.first && start == 0,
            });
        }
    }
    Ok(())
}

impl Decoder {
    fn parse(v: &Value) -> Result<Decoder, Error> {
        let kind = string(v, "type").ok_or(Error::UnsupportedDecoder)?;
        match kind {
            "Sequence" => {
                let list = field(v, "decoders").ok_or(Error::InvalidTokenizer)?;
                let items = list.as_array().ok_or(Error::InvalidTokenizer)?;
                let mut steps = Vec::with_capacity(items.len());
                for item in items {
                    steps.push(Decoder::parse(item)?);
                }
                Ok(Decoder::Sequence(steps))
            }
            "ByteLevel" => Ok(Decoder::ByteLevel),
            "ByteFallback" => Ok(Decoder::ByteFallback),
            "Fuse" => Ok(Decoder::Fuse),
            "Replace" => {
                let pattern = Pattern::parse(field(v, "pattern").ok_or(Error::InvalidTokenizer)?)?;
                let content = string(v, "content").ok_or(Error::InvalidTokenizer)?;
                Ok(Decoder::Replace {
                    pattern,
                    content: content.as_bytes().to_vec(),
                })
            }
            "Strip" => Ok(Decoder::Strip {
                content: parse_char(string(v, "content").ok_or(Error::InvalidTokenizer)?)?,
                start: count(v, "start", 0),
                stop: count(v, "stop", 0),
            }),
            "Metaspace" => Ok(Decoder::Metaspace {
                replacement: parse_char(string(v, "replacement").ok_or(Error::InvalidTokenizer)?)?,
                scheme: parse_scheme(v)?,
            }),
            "WordPiece" => Ok(Decoder::WordPiece {
                prefix: string(v, "prefix").unwrap_or("##").as_bytes().to_vec(),
                cleanup: flag(v, "cleanup", true),
            }),
            _ => Err(Error::UnsupportedDecoder),
        }
    }

    fn token_local(&self) -> bool {
        let mut joined = false;
        self.local_chain(&mut joined)
    }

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
            Decoder::Sequence(items) => items.iter().all(|item| item.local_chain(joined)),
            _ => false,
        }
    }

    fn decode(&self, tokens: &[Vec<u8>], raw_bytes: bool) -> Result<Vec<u8>, Error> {
        let pieces = self.chain(tokens, raw_bytes)?;
        Ok(pieces.concat())
    }

    fn chain(&self, tokens: &[Vec<u8>], raw_bytes: bool) -> Result<Vec<Vec<u8>>, Error> {
        match self {
            Decoder::Sequence(steps) => {
                let mut current = tokens.to_vec();
                for step in steps {
                    current = step.chain(&current, raw_bytes)?;
                }
                Ok(current)
            }
            Decoder::ByteLevel => {
                let mut bytes: Vec<u8> = Vec::new();
                for token in tokens {
                    let start = bytes.len();
                    let mut i = 0usize;
                    let mut mapped = true;
                    while i < token.len() {
                        let c = unicode::decode_at(token, i);
                        match char_byte(c.cp) {
                            Some(b) => bytes.push(b),
                            None => {
                                mapped = false;
                                break;
                            }
                        }
                        i += c.len;
                    }
                    if !mapped {
                        bytes.truncate(start);
                        bytes.extend_from_slice(token);
                    }
                }
                if raw_bytes {
                    return Ok(vec![bytes]);
                }
                let mut text = String::new();
                let mut rest: &[u8] = &bytes;
                while !rest.is_empty() {
                    match std::str::from_utf8(rest) {
                        Ok(valid) => {
                            text.push_str(valid);
                            break;
                        }
                        Err(e) => {
                            let valid = e.valid_up_to();
                            text.push_str(std::str::from_utf8(&rest[..valid]).unwrap_or(""));
                            let bad = &rest[valid..];
                            let step = unicode::scan(bad, 0).len.max(1);
                            text.push('\u{FFFD}');
                            rest = &bad[step..];
                        }
                    }
                }
                Ok(vec![text.into_bytes()])
            }
            Decoder::ByteFallback => {
                let mut out: Vec<Vec<u8>> = Vec::new();
                let mut pending: Vec<u8> = Vec::new();
                for (i, token) in tokens.iter().enumerate() {
                    let byte = parse_byte_token(token);
                    if let Some(b) = byte {
                        pending.push(b);
                    }
                    if (byte.is_none() || i + 1 == tokens.len()) && !pending.is_empty() {
                        if raw_bytes || std::str::from_utf8(&pending).is_ok() {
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
            Decoder::Fuse => Ok(vec![tokens.concat()]),
            Decoder::Replace { pattern, content } => {
                let mut out = Vec::with_capacity(tokens.len());
                for t in tokens {
                    out.push(pattern.replace(t, content)?);
                }
                Ok(out)
            }
            Decoder::Strip {
                content,
                start,
                stop,
            } => {
                let mut out = Vec::with_capacity(tokens.len());
                for t in tokens {
                    let mut lo = 0usize;
                    let mut n = 0usize;
                    while n < *start && lo < t.len() {
                        let c = unicode::decode_at(t, lo);
                        if c.cp != *content {
                            break;
                        }
                        lo += c.len;
                        n += 1;
                    }
                    let mut hi = t.len();
                    n = 0;
                    while n < *stop && hi > lo {
                        let mut at = hi - 1;
                        while t[at] & 0xC0 == 0x80 {
                            at -= 1;
                        }
                        if unicode::decode_at(t, at).cp != *content {
                            break;
                        }
                        hi = at;
                        n += 1;
                    }
                    out.push(t[lo..hi].to_vec());
                }
                Ok(out)
            }
            Decoder::Metaspace {
                replacement,
                scheme,
            } => {
                let mut out = Vec::with_capacity(tokens.len());
                for (n, t) in tokens.iter().enumerate() {
                    let mut text = Vec::new();
                    let mut i = 0usize;
                    while i < t.len() {
                        let c = unicode::decode_at(t, i);
                        if c.cp != *replacement {
                            text.extend_from_slice(&t[i..i + c.len]);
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
                for (n, t) in tokens.iter().enumerate() {
                    let mut token: Vec<u8> = if n != 0 {
                        if t.starts_with(prefix) {
                            t[prefix.len()..].to_vec()
                        } else {
                            let mut with = vec![b' '];
                            with.extend_from_slice(t);
                            with
                        }
                    } else {
                        t.clone()
                    };
                    if *cleanup {
                        token = cleanup_wordpiece(&token);
                    }
                    out.push(token);
                }
                Ok(out)
            }
        }
    }
}

fn char_byte(cp: u32) -> Option<u8> {
    for b in 0..256usize {
        if fast_bpe::byte_chars[b] == cp {
            return Some(b as u8);
        }
    }
    None
}

fn parse_byte_token(token: &[u8]) -> Option<u8> {
    if token.len() == 6 && token.starts_with(b"<0x") && token[5] == b'>' {
        let hi = (token[3] as char).to_digit(16)?;
        let lo = (token[4] as char).to_digit(16)?;
        u8::try_from(hi * 16 + lo).ok()
    } else {
        None
    }
}

fn cleanup_wordpiece(token: &[u8]) -> Vec<u8> {
    const PAIRS: [(&[u8], &[u8]); 11] = [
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
    for (from, to) in PAIRS {
        text = replace_all(&text, from, to);
    }
    text
}

fn replace_all(text: &[u8], from: &[u8], to: &[u8]) -> Vec<u8> {
    if from.is_empty() {
        return text.to_vec();
    }
    let mut out = Vec::with_capacity(text.len());
    let mut at = 0usize;
    while at < text.len() {
        if text[at..].starts_with(from) {
            out.extend_from_slice(to);
            at += from.len();
        } else {
            out.push(text[at]);
            at += 1;
        }
    }
    out
}

#[derive(Clone, Debug)]
struct Sym {
    id: u32,
    prev: i32,
    next: i32,
    alive: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Candidate {
    rank: u32,
    pos: u32,
    id: u32,
}

impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        other
            .rank
            .cmp(&self.rank)
            .then_with(|| other.pos.cmp(&self.pos))
    }
}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Lossy UTF-8 replacement keeps unchanged byte offsets (`unicode.zig:293
/// appendLossy`).
fn append_lossy(bytes: &[u8]) -> Vec<u8> {
    if std::str::from_utf8(bytes).is_ok() {
        return bytes.to_vec();
    }
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        let step = unicode::scan(bytes, i);
        if step.cp.is_none() {
            out.extend_from_slice("\u{FFFD}".as_bytes());
        } else {
            out.extend_from_slice(&bytes[i..i + step.len]);
        }
        i += step.len;
    }
    out
}

/// Lossy replacement that records which produced spans consumed request bytes
/// (`tokenizer.zig:55  validMasked`).
fn valid_masked(text: &[u8], spans: &[Span]) -> (Vec<u8>, Vec<Span>) {
    if std::str::from_utf8(text).is_ok() {
        return (text.to_vec(), spans.to_vec());
    }
    let mut out: Vec<u8> = Vec::new();
    let mut mapped: Vec<Span> = Vec::new();
    let mut at = 0usize;
    let mut cursor = 0usize;
    while at < text.len() {
        let step = unicode::scan(text, at);
        let offset = out.len();
        if step.cp.is_none() {
            out.extend_from_slice("\u{FFFD}".as_bytes());
        } else {
            out.extend_from_slice(&text[at..at + step.len]);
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
                offset + at.max(p[0]) - at
            };
            let to = if step.cp.is_none() {
                out.len()
            } else {
                offset + (at + step.len).min(p[1]) - at
            };
            if let Some(last) = mapped.last_mut() {
                if last[1] >= from {
                    last[1] = last[1].max(to);
                } else {
                    mapped.push([from, to]);
                }
            } else {
                mapped.push([from, to]);
            }
            j += 1;
        }
        at += step.len;
    }
    (out, mapped)
}

/// The host tokenizer engine (`tokenizer.zig:86  pub const Tokenizer`).
pub struct Tokenizer {
    pub kind: Kind,
    vocab: HashMap<String, u32>,
    id_to_token: Vec<Option<String>>,
    pub unk_id: Option<u32>,
    unk_token: Option<String>,
    added: Vec<AddedToken>,
    flagged_specials: usize,
    added_ids: Vec<u64>,
    specials: HashSet<String>,
    prefix: Option<String>,
    suffix: Option<String>,
    fuse_unk: bool,
    byte_fallback: bool,
    ignore_merges: bool,
    max_chars: usize,
    merges: HashMap<u64, Merge>,
    byte_ids: [Option<u32>; 256],
    model_size: u32,
    added_only: HashSet<String>,
    normalizer: Option<Normalizer>,
    pre_tokenizer: Option<PreTokenizer>,
    decoder: Option<Decoder>,
    raw: Trie,
    normalized: Trie,
    normalized_count: usize,
    memo: Option<Memo>,
    fast: Option<fast_bpe::FastPath>,
    bpe_model: BpeModel,
}

fn model_pair_key(left: u32, right: u32) -> u64 {
    (u64::from(left) << 32) | u64::from(right)
}

impl Tokenizer {
    /// Parses a tokenizer.json (`tokenizer.zig:315  pub fn parse`).
    pub fn parse(json: &str) -> Result<Tokenizer, Error> {
        if deeper_than(json, MAX_DEPTH) {
            return Err(Error::TokenizerNestingTooDeep);
        }
        let root: Value = serde_json::from_str(json).map_err(|_| Error::InvalidTokenizer)?;
        if !root.is_object() {
            return Err(Error::InvalidTokenizer);
        }
        let mut t = Tokenizer {
            kind: Kind::Bpe,
            vocab: HashMap::new(),
            id_to_token: Vec::new(),
            unk_id: None,
            unk_token: None,
            added: Vec::new(),
            flagged_specials: 0,
            added_ids: Vec::new(),
            specials: HashSet::new(),
            prefix: None,
            suffix: None,
            fuse_unk: false,
            byte_fallback: false,
            ignore_merges: false,
            max_chars: 100,
            merges: HashMap::new(),
            byte_ids: [None; 256],
            model_size: 0,
            added_only: HashSet::new(),
            normalizer: None,
            pre_tokenizer: None,
            decoder: None,
            raw: Trie::default(),
            normalized: Trie::default(),
            normalized_count: 0,
            memo: None,
            fast: None,
            bpe_model: BpeModel::default(),
        };
        let model = root.get("model").ok_or(Error::InvalidTokenizer)?;
        t.bpe_model = t.load_model(model)?;
        if let Some(v) = root.get("normalizer") {
            if !v.is_null() {
                t.normalizer = Some(Normalizer::parse(v)?);
            }
        }
        if let Some(v) = root.get("pre_tokenizer") {
            if !v.is_null() {
                t.pre_tokenizer = Some(PreTokenizer::parse(v)?);
            }
        }
        if let Some(v) = root.get("decoder") {
            if !v.is_null() {
                t.decoder = Some(Decoder::parse(v)?);
            }
        }
        if let Some(p) = &t.pre_tokenizer {
            let scheme = p.scan_first(true);
            if scheme == 2
                || (scheme == 1 && t.normalizer.as_ref().is_some_and(Normalizer::has_forms))
            {
                return Err(Error::UnsupportedPreTokenizer);
            }
        }
        let added = root.get("added_tokens").cloned().unwrap_or(Value::Null);
        t.add_tokens(&added)?;
        t.unk_id = t.unk_token.as_ref().and_then(|u| t.model_id(u));
        t.fast = t.detect_fast();
        Ok(t)
    }

    /// Loads `path/tokenizer.json`, or `path` itself when it ends in `.json`
    /// (`tokenizer.zig:296  loadTokenizer`). The Qwen2 slow-file converter is
    /// not included in this host engine.
    pub fn open(path: &std::path::Path) -> Result<Tokenizer, Error> {
        let direct = path.extension().is_some_and(|e| e == "json");
        let file = if direct {
            path.to_path_buf()
        } else {
            path.join("tokenizer.json")
        };
        let text = std::fs::read_to_string(&file).map_err(|_| Error::InvalidTokenizer)?;
        Tokenizer::parse(&text)
    }

    fn load_model(&mut self, model: &Value) -> Result<BpeModel, Error> {
        let name = string(model, "type").ok_or(Error::UnsupportedModel)?;
        self.kind = match name {
            "BPE" => Kind::Bpe,
            "WordPiece" => Kind::WordPiece,
            "WordLevel" => Kind::WordLevel,
            _ => return Err(Error::UnsupportedModel),
        };
        let vocab = model.get("vocab").ok_or(Error::UnsupportedModel)?;
        let obj = vocab.as_object().ok_or(Error::UnsupportedModel)?;
        let mut bpe_vocab: Vec<(String, u32)> = Vec::with_capacity(obj.len());
        for (token, value) in obj {
            let Some(n) = value.as_u64() else {
                return Err(Error::InvalidTokenizer);
            };
            let Ok(at) = u32::try_from(n) else {
                return Err(Error::InvalidTokenizer);
            };
            if at > MAX_ID {
                return Err(Error::InvalidTokenizer);
            }
            self.vocab.insert(token.clone(), at);
            if self.id_to_token.len() <= at as usize {
                self.id_to_token.resize(at as usize + 1, None);
            }
            self.id_to_token[at as usize] = Some(token.clone());
            bpe_vocab.push((token.clone(), at));
        }
        let mut have_prefix = false;
        let mut have_unk = false;
        let mut unk: Option<String> = None;
        let mut prefix: Option<String> = None;
        if let Some(x) = model.get("unk_token") {
            have_unk = true;
            unk = x.as_str().map(str::to_string);
        }
        if let Some(x) = model.get("continuing_subword_prefix") {
            have_prefix = true;
            prefix = x.as_str().map(str::to_string);
        }
        if let Some(x) = model.get("end_of_word_suffix") {
            self.suffix = x.as_str().filter(|s| !s.is_empty()).map(str::to_string);
        }
        self.fuse_unk = model
            .get("fuse_unk")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        self.byte_fallback = model
            .get("byte_fallback")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        self.ignore_merges = model
            .get("ignore_merges")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        if let Some(n) = model
            .get("max_input_chars_per_word")
            .and_then(Value::as_u64)
        {
            self.max_chars = usize::try_from(n).unwrap_or(100);
        }
        if let Some(d) = model.get("dropout") {
            if let Some(x) = d.as_f64() {
                if x > 0.0 {
                    return Err(Error::UnsupportedModel);
                }
            } else if !d.is_null() {
                return Err(Error::InvalidTokenizer);
            }
        }
        let defaults_prefix = if self.kind == Kind::WordPiece {
            Some("##".to_string())
        } else {
            None
        };
        self.prefix = if have_prefix { prefix } else { defaults_prefix };
        let default_unk = if self.kind == Kind::WordLevel {
            Some("<unk>".to_string())
        } else if self.kind == Kind::WordPiece {
            Some("[UNK]".to_string())
        } else {
            None
        };
        self.unk_token = if have_unk { unk } else { default_unk };
        self.model_size = u32::try_from(self.vocab.len()).map_err(|_| Error::InvalidTokenizer)?;
        let mut pairs: Vec<(String, String)> = Vec::new();
        if let Some(merges) = model.get("merges") {
            let list = merges.as_array().ok_or(Error::InvalidTokenizer)?;
            for item in list {
                match item {
                    Value::String(line) => {
                        if line.starts_with("#version") {
                            continue;
                        }
                        let parts: Vec<&str> = line.split(' ').collect();
                        if parts.len() != 2 {
                            return Err(Error::InvalidTokenizer);
                        }
                        pairs.push((parts[0].to_string(), parts[1].to_string()));
                    }
                    Value::Array(pair) => {
                        if pair.len() != 2 {
                            return Err(Error::InvalidTokenizer);
                        }
                        let left = pair[0].as_str().ok_or(Error::InvalidTokenizer)?;
                        let right = pair[1].as_str().ok_or(Error::InvalidTokenizer)?;
                        pairs.push((left.to_string(), right.to_string()));
                    }
                    _ => return Err(Error::InvalidTokenizer),
                }
            }
        }
        if self.kind != Kind::Bpe {
            // WordPiece / WordLevel ignore merges in the Zig loader.
        } else {
            if self.prefix.as_deref() == Some("") {
                self.prefix = None;
            }
            if self.suffix.as_deref() == Some("") {
                self.suffix = None;
            }
            if self.byte_fallback {
                for (b, slot) in self.byte_ids.iter_mut().enumerate() {
                    let name = format!("<0x{b:02X}>");
                    *slot = self.vocab.get(&name).copied();
                }
            }
            let skip = self.prefix.as_ref().map_or(0, String::len);
            for (rank, (left_tok, right_tok)) in pairs.iter().enumerate() {
                let left_id = *self.vocab.get(left_tok).ok_or(Error::InvalidTokenizer)?;
                let right_id = *self.vocab.get(right_tok).ok_or(Error::InvalidTokenizer)?;
                if right_tok.len() < skip {
                    return Err(Error::InvalidTokenizer);
                }
                let mut joined = left_tok.clone();
                joined.push_str(&right_tok[skip..]);
                let merged = *self.vocab.get(&joined).ok_or(Error::InvalidTokenizer)?;
                self.merges.insert(
                    model_pair_key(left_id, right_id),
                    Merge {
                        rank: u32::try_from(rank).map_err(|_| Error::InvalidTokenizer)?,
                        id: merged,
                    },
                );
            }
        }
        Ok(BpeModel::from_parts(bpe_vocab, pairs, self.ignore_merges))
    }

    fn model_id(&self, s: &str) -> Option<u32> {
        let found = *self.vocab.get(s)?;
        if found >= self.model_size && self.added_only.contains(s) {
            return None;
        }
        Some(found)
    }

    fn unk_id_of(&self) -> Result<u32, Error> {
        self.unk_token
            .as_deref()
            .and_then(|t| self.model_id(t))
            .ok_or(Error::UnknownTokenMissing)
    }

    /// Registers added tokens like tokenizers' AddedVocabulary
    /// (`tokenizer.zig:390  addTokens`).
    fn add_tokens(&mut self, list: &Value) -> Result<(), Error> {
        if list.is_null() {
            return Ok(());
        }
        let items = list.as_array().ok_or(Error::InvalidTokenizer)?;
        for item in items {
            let _content = string(item, "content").ok_or(Error::InvalidTokenizer)?;
            if flag(item, "single_word", false) {
                return Err(Error::UnsupportedAddedToken);
            }
        }
        let mut ids: HashMap<String, u32> = HashMap::new();
        let mut max: Option<u32> = None;
        for item in items {
            let content = string(item, "content").ok_or(Error::InvalidTokenizer)?;
            if content.is_empty() {
                continue;
            }
            if flag(item, "special", false) {
                self.specials.insert(content.to_string());
            }
            if ids.contains_key(content) {
                continue;
            }
            let id = match self.model_id(content) {
                Some(found) => found,
                None => match max {
                    Some(m) => {
                        if m >= self.model_size || self.model_size == 0 {
                            if m < u32::MAX - 1 {
                                m + 1
                            } else {
                                return Err(Error::InvalidTokenizer);
                            }
                        } else {
                            self.model_size
                        }
                    }
                    None => self.model_size,
                },
            };
            if id > MAX_ID {
                return Err(Error::InvalidTokenizer);
            }
            max = Some(max.map_or(id, |m| m.max(id)));
            ids.insert(content.to_string(), id);
        }
        let mut tokens: Vec<AddedToken> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        for special_pass in [true, false] {
            for item in items {
                let content = string(item, "content").ok_or(Error::InvalidTokenizer)?;
                let special = flag(item, "special", false);
                if content.is_empty() || special != special_pass || seen.contains(content) {
                    continue;
                }
                if !special && self.specials.contains(content) {
                    continue;
                }
                seen.insert(content.to_string());
                tokens.push(AddedToken {
                    id: *ids.get(content).ok_or(Error::InvalidTokenizer)?,
                    content: content.to_string(),
                    special,
                    lstrip: flag(item, "lstrip", false),
                    rstrip: flag(item, "rstrip", false),
                    normalized: flag(item, "normalized", !special),
                });
            }
        }
        let mut specials_count = 0usize;
        while specials_count < tokens.len() && tokens[specials_count].special {
            specials_count += 1;
        }
        self.flagged_specials = specials_count;
        for (index, token) in tokens.iter().enumerate() {
            if self.model_id(&token.content).is_none() {
                self.vocab.insert(token.content.clone(), token.id);
                self.added_only.insert(token.content.clone());
            }
            let mut zero = 0usize;
            let text = if token.normalized && self.normalizer.is_some() {
                self.normalizer
                    .as_ref()
                    .ok_or(Error::InvalidTokenizer)?
                    .apply(token.content.as_bytes(), &mut zero)?
            } else {
                token.content.as_bytes().to_vec()
            };
            if self.id_to_token.len() <= token.id as usize {
                self.id_to_token.resize(token.id as usize + 1, None);
            }
            self.id_to_token[token.id as usize] = Some(token.content.clone());
            if token.normalized {
                self.normalized.insert(
                    &text,
                    u32::try_from(index).map_err(|_| Error::InvalidTokenizer)?,
                );
                self.normalized_count += 1;
            } else {
                self.raw.insert(
                    &text,
                    u32::try_from(index).map_err(|_| Error::InvalidTokenizer)?,
                );
            }
        }
        self.added = tokens;
        if !self.added.is_empty() {
            let size = self.id_to_token.len();
            let mut bits = vec![0u64; size / 64 + usize::from(size % 64 != 0)];
            for token in &self.added {
                bits[token.id as usize / 64] |= 1u64 << (token.id % 64);
            }
            self.added_ids = bits;
        }
        Ok(())
    }

    /// `tokenizer.zig:131  specialTokenId`.
    #[must_use]
    pub fn special_token_id(&self, text: &str) -> Option<u32> {
        self.vocab.get(text).copied()
    }

    /// `tokenizer.zig:137  isAdded`.
    #[must_use]
    pub fn is_added(&self, id: u32) -> bool {
        self.added.iter().any(|token| token.id == id)
    }

    /// The token's vocabulary piece (`tokenizer.zig:176  id_to_token`).
    #[must_use]
    pub fn token_string(&self, id: u32) -> Option<&str> {
        self.id_to_token.get(id as usize)?.as_deref()
    }

    /// The leading flagged special tokens (`tokenizer.zig:114 flagged_specials`).
    #[must_use]
    pub fn flagged_specials(&self) -> &[AddedToken] {
        &self.added[..self.flagged_specials]
    }

    /// Whether the fast ByteLevel-BPE path was selected.
    #[must_use]
    pub fn has_fast_path(&self) -> bool {
        self.fast.is_some()
    }

    /// Memo hit count (0 without a memo).
    #[must_use]
    pub fn memo_hits(&self) -> u64 {
        self.memo.as_ref().map_or(0, Memo::hits)
    }

    /// Creates or replaces the memo (`t.memo = Memo.create(a, cap)`).
    pub fn enable_memo(&mut self, cap: usize) {
        self.memo = Some(Memo::new(cap));
    }

    /// Clears the memo (`t.memo = null`).
    pub fn clear_memo(&mut self) {
        self.memo = None;
    }

    /// Disables the fast path for the slow/fast parity walks.
    pub fn disable_fast_path(&mut self) {
        self.fast = None;
    }

    fn first_split_mut(p: &mut PreTokenizer) -> Option<&mut PreTokenizer> {
        match p {
            PreTokenizer::Split {
                pattern,
                fast_split,
                ..
            } => {
                if matches!(pattern, Pattern::Regex(_)) {
                    Some(p)
                } else {
                    let _ = fast_split;
                    None
                }
            }
            PreTokenizer::Sequence(list) => {
                for q in list.iter_mut() {
                    if let Some(found) = Self::first_split_mut(q) {
                        return Some(found);
                    }
                }
                None
            }
            _ => None,
        }
    }

    /// Replaces the Split regex and refreshes fast-path availability and memo
    /// (`tokenizer.zig:122  overrideSplit`).
    pub fn override_split(&mut self, pattern: &str) -> Result<(), Error> {
        let Some(pre) = self.pre_tokenizer.as_mut() else {
            return Err(Error::InvalidTokenizer);
        };
        let Some(step) = Self::first_split_mut(pre) else {
            return Err(Error::InvalidTokenizer);
        };
        let PreTokenizer::Split {
            pattern: slot,
            fast_split: kind,
            ..
        } = step
        else {
            return Err(Error::InvalidTokenizer);
        };
        *slot = Pattern::Regex(Regex::compile(pattern)?);
        *kind = fast_split::detect(pattern);
        self.fast = self.detect_fast();
        if let Some(old) = self.memo.as_ref() {
            self.memo = Some(Memo::new(old.cap()));
        }
        Ok(())
    }

    fn detect_fast(&self) -> Option<fast_bpe::FastPath> {
        if self.kind != Kind::Bpe
            || self.prefix.is_some()
            || self.suffix.is_some()
            || self.normalizer.is_some()
        {
            return None;
        }
        let Some(PreTokenizer::Sequence(steps)) = &self.pre_tokenizer else {
            return None;
        };
        if steps.len() != 2 {
            return None;
        }
        let PreTokenizer::Split {
            pattern,
            behavior,
            invert,
            fast_split,
        } = &steps[0]
        else {
            return None;
        };
        if *behavior != Behavior::Isolated || *invert || !matches!(pattern, Pattern::Regex(_)) {
            return None;
        }
        let split_kind = (*fast_split)?;
        let PreTokenizer::ByteLevel {
            add_prefix_space,
            regex,
        } = &steps[1]
        else {
            return None;
        };
        if *add_prefix_space || regex.is_some() {
            return None;
        }
        fast_bpe::FastPath::detect(&self.bpe_model, Some(split_kind))
    }

    fn split_added(&self, trie: &Trie, s: &[u8]) -> Result<Vec<fast_bpe::Segment>, Error> {
        let mut out = Vec::new();
        let mut done = 0usize;
        let mut at = 0usize;
        while let Some(hit) = trie.next(s, at) {
            at = hit.end;
            done = self.push_added(s, &mut out, hit, done)?;
        }
        if done < s.len() {
            out.push(fast_bpe::Segment {
                start: done,
                end: s.len(),
                id: None,
            });
        }
        Ok(out)
    }

    fn split_added_masked(
        &self,
        trie: &Trie,
        s: &[u8],
        spans: &[Span],
        mut work: Option<&mut MaskWork>,
    ) -> Result<Vec<fast_bpe::Segment>, Error> {
        let mut hits: Vec<super::trie::Match> = Vec::new();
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
            while let Some(hit) = trie.next_counted(&s[run_start..end], at, work.as_deref_mut()) {
                hits.push(super::trie::Match {
                    start: run_start + hit.start,
                    end: run_start + hit.end,
                    token: hit.token,
                });
                at = hit.end;
            }
            if i < spans.len() {
                run_start = spans[i][1];
            }
        }
        let mut out = Vec::new();
        let mut done = 0usize;
        for hit in hits {
            done = self.push_added(s, &mut out, hit, done)?;
        }
        if done < s.len() {
            out.push(fast_bpe::Segment {
                start: done,
                end: s.len(),
                id: None,
            });
        }
        Ok(out)
    }

    fn push_added(
        &self,
        s: &[u8],
        out: &mut Vec<fast_bpe::Segment>,
        hit: super::trie::Match,
        done: usize,
    ) -> Result<usize, Error> {
        let token = self
            .added
            .get(hit.token as usize)
            .ok_or(Error::InvalidTokenizer)?;
        let mut start = hit.start;
        let mut stop = hit.end;
        if token.lstrip {
            let mut k = start;
            while k > done {
                let mut c = k - 1;
                while s[c] & 0xC0 == 0x80 {
                    c -= 1;
                }
                if !unicode::is_space(unicode::decode_at(s, c).cp) {
                    break;
                }
                k = c;
            }
            start = k;
        }
        if token.rstrip {
            while stop < s.len() {
                let d = unicode::decode_at(s, stop);
                if !unicode::is_space(d.cp) {
                    break;
                }
                stop += d.len;
            }
        }
        if start > done {
            out.push(fast_bpe::Segment {
                start: done,
                end: start,
                id: None,
            });
        }
        out.push(fast_bpe::Segment {
            start,
            end: stop,
            id: Some(token.id),
        });
        Ok(stop)
    }

    fn refuse_added(&self, ids: &[u32]) -> Result<(), Error> {
        for &id in ids {
            let word = id as usize / 64;
            if word < self.added_ids.len() && self.added_ids[word] & (1u64 << (id % 64)) != 0 {
                return Err(Error::UnsafeAddedTokenMask);
            }
        }
        Ok(())
    }

    /// Token ids for `text` without post-processor tokens; invalid UTF-8 reads
    /// as U+FFFD (`tokenizer.zig:144  encode`).
    pub fn encode(&self, text: &[u8]) -> Result<Vec<u32>, Error> {
        let valid = if std::str::from_utf8(text).is_ok() {
            text.to_vec()
        } else {
            append_lossy(text)
        };
        let mut ids: Vec<u32> = Vec::new();
        let segs = self.split_added(&self.raw, &valid)?;
        if let Some(fast) = &self.fast {
            if self.normalized_count == 0 && self.memo.is_none() {
                fast_bpe_parallel::encode_segments(fast, &self.bpe_model, &valid, &segs, &mut ids);
                return Ok(ids);
            }
        }
        for seg in segs {
            if let Some(id) = seg.id {
                ids.push(id);
            } else if seg.end > seg.start {
                self.encode_segment(&valid[seg.start..seg.end], seg.start == 0, &mut ids, None)?;
            }
        }
        Ok(ids)
    }

    /// `encode` with no added token matched (`tokenizer.zig:241 encodePlain`).
    pub fn encode_plain(&self, text: &[u8]) -> Result<Vec<u32>, Error> {
        let valid = if std::str::from_utf8(text).is_ok() {
            text.to_vec()
        } else {
            append_lossy(text)
        };
        let mut ids = Vec::new();
        if !valid.is_empty() {
            self.encode_text_masked(&valid, true, &mut ids, false, &[], None)?;
        }
        Ok(ids)
    }

    /// Request spans cannot participate in an added spelling
    /// (`tokenizer.zig:168  encodeMasked`).
    pub fn encode_masked(&self, text: &[u8], spans: &[Span]) -> Result<Vec<u32>, Error> {
        self.encode_masked_counted(text, spans, None)
    }

    /// Masked encode with an optional work receipt
    /// (`tokenizer.zig:174  encodeMaskedCounted`).
    pub fn encode_masked_counted(
        &self,
        text: &[u8],
        spans: &[Span],
        mut work: Option<&mut MaskWork>,
    ) -> Result<Vec<u32>, Error> {
        if spans.is_empty() {
            return self.encode(text);
        }
        let mut previous = 0usize;
        for p in spans {
            if let Some(w) = work.as_deref_mut() {
                w.spans += 1;
            }
            if p[0] < previous || p[0] >= p[1] || p[1] > text.len() {
                return Err(Error::BadRequestSpans);
            }
            previous = p[1];
        }
        let (valid_text, valid_spans) = valid_masked(text, spans);
        let mut ids: Vec<u32> = Vec::new();
        let mut cursor = 0usize;
        let segments =
            self.split_added_masked(&self.raw, &valid_text, &valid_spans, work.as_deref_mut())?;
        for seg in segments {
            if let Some(id) = seg.id {
                ids.push(id);
                continue;
            }
            if seg.start == seg.end {
                continue;
            }
            while cursor < valid_spans.len() && valid_spans[cursor][1] <= seg.start {
                cursor += 1;
                if let Some(w) = work.as_deref_mut() {
                    w.spans += 1;
                }
            }
            let request = cursor < valid_spans.len() && valid_spans[cursor][0] < seg.end;
            let gap = &valid_text[seg.start..seg.end];
            let mut pre = Pre {
                text: gap.to_vec(),
                zero: if seg.start == 0 {
                    unicode::decode_at(gap, 0).len
                } else {
                    0
                },
            };
            let check = request && self.normalized_count > 0;
            if check {
                if let Some(n) = &self.normalizer {
                    pre.text = n.apply(&pre.text, &mut pre.zero)?;
                }
            }
            let has_match =
                self.normalized_count > 0 && self.normalized.next(&pre.text, 0).is_some();
            if !check || !has_match {
                let from = ids.len();
                let pre_arg = if check { Some(&pre) } else { None };
                self.encode_segment(gap, seg.start == 0, &mut ids, pre_arg)?;
                if request {
                    self.refuse_added(&ids[from..])?;
                }
            } else {
                if let Some(w) = work.as_deref_mut() {
                    w.masked += 1;
                }
                let mut clipped: Vec<Span> = Vec::new();
                let mut j = cursor;
                while j < valid_spans.len() && valid_spans[j][0] < seg.end {
                    let p = valid_spans[j];
                    clipped.push([
                        seg.start.max(p[0]) - seg.start,
                        seg.end.min(p[1]) - seg.start,
                    ]);
                    if let Some(w) = work.as_deref_mut() {
                        w.spans += 1;
                    }
                    j += 1;
                }
                self.encode_text_masked(gap, seg.start == 0, &mut ids, true, &clipped, Some(&pre))?;
            }
        }
        Ok(ids)
    }

    fn encode_segment(
        &self,
        text: &[u8],
        first: bool,
        ids: &mut Vec<u32>,
        pre: Option<&Pre>,
    ) -> Result<(), Error> {
        let Some(m) = &self.memo else {
            return self.encode_text_masked(text, first, ids, true, &[], pre);
        };
        if text.len() < MIN_BYTES {
            return self.encode_text_masked(text, first, ids, true, &[], pre);
        }
        if m.append(text, first, ids) {
            return Ok(());
        }
        let from = ids.len();
        self.encode_text_masked(text, first, ids, true, &[], pre)?;
        m.put(text, first, &ids[from..]);
        Ok(())
    }

    fn encode_text_masked(
        &self,
        text: &[u8],
        first: bool,
        ids: &mut Vec<u32>,
        added: bool,
        spans: &[Span],
        pre: Option<&Pre>,
    ) -> Result<(), Error> {
        if let Some(fast) = &self.fast {
            if !added || self.normalized_count == 0 {
                let from = ids.len();
                fast_bpe_parallel::encode(fast, &self.bpe_model, text, ids);
                if !spans.is_empty() {
                    self.refuse_added(&ids[from..])?;
                }
                return Ok(());
            }
        }
        let mut zero: usize = if let Some(p) = pre {
            p.zero
        } else if first && !text.is_empty() {
            unicode::decode_at(text, 0).len
        } else {
            0
        };
        let normalized: Vec<u8> = if let Some(p) = pre {
            p.text.clone()
        } else if let Some(n) = &self.normalizer {
            n.apply(text, &mut zero)?
        } else {
            text.to_vec()
        };
        let exact_offsets = self
            .normalizer
            .as_ref()
            .is_none_or(Normalizer::preserves_bytes);
        if added
            && !spans.is_empty()
            && !exact_offsets
            && self.normalized_count > 0
            && self.normalized.next(&normalized, 0).is_some()
        {
            return Err(Error::UnsafeNormalizedAddedTokenMask);
        }
        let segs: Vec<fast_bpe::Segment> = if !added {
            vec![fast_bpe::Segment {
                start: 0,
                end: normalized.len(),
                id: None,
            }]
        } else if spans.is_empty() {
            self.split_added(&self.normalized, &normalized)?
        } else if exact_offsets {
            self.split_added_masked(&self.normalized, &normalized, spans, None)?
        } else {
            vec![fast_bpe::Segment {
                start: 0,
                end: normalized.len(),
                id: None,
            }]
        };
        for seg in segs {
            if let Some(id) = seg.id {
                ids.push(id);
                continue;
            }
            if seg.end == seg.start {
                continue;
            }
            let mut pieces = vec![Piece {
                text: normalized[seg.start..seg.end].to_vec(),
                first: seg.start < zero,
            }];
            if let Some(p) = &self.pre_tokenizer {
                p.apply(&mut pieces)?;
            }
            for piece in pieces {
                let from = ids.len();
                self.model_tokenize(&piece.text, ids)?;
                if !spans.is_empty() {
                    self.refuse_added(&ids[from..])?;
                }
            }
        }
        Ok(())
    }

    // ---- model tokenization (`model.zig`) ----

    fn pair(&self, left: u32, right: u32) -> Option<Merge> {
        self.merges.get(&model_pair_key(left, right)).copied()
    }

    fn model_tokenize(&self, word: &[u8], out: &mut Vec<u32>) -> Result<(), Error> {
        if word.is_empty() {
            return Ok(());
        }
        match self.kind {
            Kind::Bpe => self.bpe_tokenize(word, out),
            Kind::WordPiece => self.wordpiece_tokenize(word, out),
            Kind::WordLevel => {
                let id = match std::str::from_utf8(word)
                    .ok()
                    .and_then(|s| self.model_id(s))
                {
                    Some(id) => id,
                    None => self.unk_id_of()?,
                };
                out.push(id);
                Ok(())
            }
        }
    }

    fn bpe_tokenize(&self, word: &[u8], out: &mut Vec<u32>) -> Result<(), Error> {
        if self.ignore_merges {
            if let Ok(s) = std::str::from_utf8(word) {
                if let Some(whole) = self.model_id(s) {
                    out.push(whole);
                    return Ok(());
                }
            }
        }
        let mut symbols: Vec<Sym> = Vec::new();
        let mut pending_unk: Option<u32> = None;
        let mut i = 0usize;
        while i < word.len() {
            let len = unicode::decode_at(word, i).len;
            let s = &word[i..i + len];
            let piece: Vec<u8> = if (i > 0 && self.prefix.is_some())
                || (i + len == word.len() && self.suffix.is_some())
            {
                let mut p = Vec::new();
                if i > 0 {
                    if let Some(prefix) = &self.prefix {
                        p.extend_from_slice(prefix.as_bytes());
                    }
                }
                p.extend_from_slice(s);
                if i + len == word.len() {
                    if let Some(suffix) = &self.suffix {
                        p.extend_from_slice(suffix.as_bytes());
                    }
                }
                p
            } else {
                s.to_vec()
            };
            i += len;
            if let Ok(text) = std::str::from_utf8(&piece) {
                if let Some(found) = self.model_id(text) {
                    if let Some(u) = pending_unk.take() {
                        symbols.push(Sym {
                            id: u,
                            prev: 0,
                            next: 0,
                            alive: true,
                        });
                    }
                    symbols.push(Sym {
                        id: found,
                        prev: 0,
                        next: 0,
                        alive: true,
                    });
                    continue;
                }
            }
            if self.byte_fallback {
                let all = piece
                    .iter()
                    .all(|&b| self.byte_ids[usize::from(b)].is_some());
                if all {
                    for &b in &piece {
                        if let Some(id) = self.byte_ids[usize::from(b)] {
                            symbols.push(Sym {
                                id,
                                prev: 0,
                                next: 0,
                                alive: true,
                            });
                        }
                    }
                    continue;
                }
            }
            if self.unk_token.is_some() {
                if pending_unk.is_some() && self.fuse_unk {
                    continue;
                }
                if let Some(u) = pending_unk.take() {
                    symbols.push(Sym {
                        id: u,
                        prev: 0,
                        next: 0,
                        alive: true,
                    });
                }
                pending_unk = Some(self.unk_id_of()?);
            }
        }
        if let Some(u) = pending_unk {
            symbols.push(Sym {
                id: u,
                prev: 0,
                next: 0,
                alive: true,
            });
        }
        for k in 0..symbols.len() {
            symbols[k].prev = k as i32 - 1;
            symbols[k].next = if k + 1 < symbols.len() {
                (k + 1) as i32
            } else {
                -1
            };
        }
        let mut queue = std::collections::BinaryHeap::new();
        for k in 0..symbols.len().saturating_sub(1) {
            if let Some(hit) = self.pair(symbols[k].id, symbols[k + 1].id) {
                queue.push(Candidate {
                    rank: hit.rank,
                    pos: k as u32,
                    id: hit.id,
                });
            }
        }
        while let Some(top) = queue.pop() {
            let pos = top.pos as usize;
            if pos >= symbols.len() {
                continue;
            }
            if !symbols[pos].alive || symbols[pos].next < 0 {
                continue;
            }
            let right = symbols[pos].next as usize;
            let Some(current) = self.pair(symbols[pos].id, symbols[right].id) else {
                continue;
            };
            if current.id != top.id {
                continue;
            }
            let left_id = top.id;
            let prev = symbols[pos].prev;
            let next = symbols[right].next;
            symbols[pos].id = left_id;
            symbols[pos].next = next;
            symbols[right].alive = false;
            if next >= 0 {
                symbols[next as usize].prev = top.pos as i32;
            }
            if prev >= 0 {
                let prev = prev as usize;
                if let Some(hit) = self.pair(symbols[prev].id, left_id) {
                    queue.push(Candidate {
                        rank: hit.rank,
                        pos: prev as u32,
                        id: hit.id,
                    });
                }
            }
            if next >= 0 {
                let next = next as usize;
                if let Some(hit) = self.pair(left_id, symbols[next].id) {
                    queue.push(Candidate {
                        rank: hit.rank,
                        pos: top.pos,
                        id: hit.id,
                    });
                }
            }
        }
        for s in &symbols {
            if s.alive {
                out.push(s.id);
            }
        }
        Ok(())
    }

    fn wordpiece_tokenize(&self, word: &[u8], out: &mut Vec<u32>) -> Result<(), Error> {
        let count = std::str::from_utf8(word)
            .map(|s| s.chars().count())
            .map_err(|_| Error::InvalidTokenizer)?;
        if count > self.max_chars {
            let unk = self.unk_id_of()?;
            out.push(unk);
            return Ok(());
        }
        let mark = out.len();
        let mut piece: Vec<u8> = Vec::new();
        let mut start = 0usize;
        while start < word.len() {
            let mut end = word.len();
            let mut found = None;
            while start < end {
                piece.clear();
                if start > 0 {
                    if let Some(prefix) = &self.prefix {
                        piece.extend_from_slice(prefix.as_bytes());
                    }
                }
                piece.extend_from_slice(&word[start..end]);
                if let Some(hit) = std::str::from_utf8(&piece)
                    .ok()
                    .and_then(|s| self.model_id(s))
                {
                    found = Some(hit);
                    break;
                }
                end -= 1;
                while word[end] & 0xC0 == 0x80 {
                    end -= 1;
                }
            }
            let Some(found) = found else {
                out.truncate(mark);
                let unk = self.unk_id_of()?;
                out.push(unk);
                return Ok(());
            };
            out.push(found);
            start = end;
        }
        Ok(())
    }

    // ---- decode and token bytes ----

    /// Text for `ids` through the decoder chain; unknown ids are skipped
    /// (`tokenizer.zig:270  decode`).
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<Vec<u8>, Error> {
        let mut tokens: Vec<Vec<u8>> = Vec::with_capacity(ids.len());
        for &id in ids {
            let Some(Some(token)) = self.id_to_token.get(id as usize) else {
                continue;
            };
            if skip_special_tokens && self.specials.contains(token) {
                continue;
            }
            tokens.push(token.as_bytes().to_vec());
        }
        if let Some(d) = &self.decoder {
            return d.decode(&tokens, false);
        }
        Ok(tokens.join(&b' '))
    }

    /// Exact, possibly incomplete UTF-8 bytes; `None` for context-dependent
    /// decoders (`tokenizer.zig:285  tokenBytes`).
    pub fn token_bytes(&self, id: u32) -> Result<Option<Vec<u8>>, Error> {
        let Some(d) = &self.decoder else {
            return Ok(None);
        };
        if !d.token_local() {
            return Ok(None);
        }
        let piece = match self.id_to_token.get(id as usize) {
            Some(Some(piece)) => piece.clone(),
            _ => return Ok(Some(Vec::new())),
        };
        if self.specials.contains(&piece) {
            return Ok(Some(piece.into_bytes()));
        }
        let decoded = d.decode(&[piece.into_bytes()], true)?;
        Ok(Some(decoded))
    }
}
