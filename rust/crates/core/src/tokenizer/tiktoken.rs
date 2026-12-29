//! Kimi's tiktoken tokenizer: `tiktoken.model`'s byte ranks, Kimi's split
//! pattern by hand, specials matched anywhere.
//!
//! Port of `zig/src/core/tokenizer/tiktoken.zig` (370 lines; inline walk
//! `:362`). Per ADR-003 the served `Tokenizer` stays on the `tokenizers`
//! crate; this is the unwired host helper upstream exposes as
//! `tokenizer.kimi_tiktoken` (`tokenizer.zig:3`) for the Kimi release path.
//!
//! Labelled adaptations:
//! - Owned `Vec`/`HashMap`/`String` replace Zig's allocator parameters and
//!   `deinit`; `tokens` records byte ranges into the shared decoded `bytes`
//!   arena instead of borrowed slices, and `ranks` owns its keys.
//! - `std::fs`/`std::path::Path` replace `std.Io` + `Allocator` paths; the
//!   upstream size limits (`1 << 30` model, `1 << 26` config) are enforced
//!   explicitly as [`Error::TooLarge`].
//! - A local strict standard-base64 decoder replaces
//!   `std.base64.standard.Decoder` (no dependency change).
//! - `serde_json::Value` replaces `std.json.Value`; malformed JSON shapes
//!   that upstream reaches through unchecked unions return
//!   [`Error::BadConfig`] instead of trapping.
//! - `encodeAlloc` keeps its name as [`TikToken::encode_alloc`] without an
//!   allocator argument (all results are owned), and `tokenString` is
//!   infallible (`Vec<u8>`), since only `Allocator.Error` could fail upstream.
//! - An empty configured special name is ignored when scanning for specials:
//!   upstream would accept it at load and then spin on a zero-length match.
//! - `decodeAlloc` uses `String::from_utf8_lossy`, which replaces maximal
//!   invalid subparts with U+FFFD exactly as `unicode.appendLossy` does
//!   (`unicode.zig:274`).

use std::collections::HashMap;
use std::path::Path;

use super::unicode;

pub const HAN: [[u32; 2]; 21] = [
    [0x2E80, 0x2E99],
    [0x2E9B, 0x2EF3],
    [0x2F00, 0x2FD5],
    [0x3005, 0x3005],
    [0x3007, 0x3007],
    [0x3021, 0x3029],
    [0x3038, 0x303B],
    [0x3400, 0x4DBF],
    [0x4E00, 0x9FFF],
    [0xF900, 0xFA6D],
    [0xFA70, 0xFAD9],
    [0x16FE2, 0x16FE3],
    [0x16FF0, 0x16FF6],
    [0x20000, 0x2A6DF],
    [0x2A700, 0x2B81D],
    [0x2B820, 0x2CEAD],
    [0x2CEB0, 0x2EBE0],
    [0x2EBF0, 0x2EE5D],
    [0x2F800, 0x2FA1D],
    [0x30000, 0x3134A],
    [0x31350, 0x33479],
];

/// Script=Han ranges (Unicode 17), for the pattern's `\p{Han}` (`tiktoken.zig:7`).
fn is_han(cp: u32) -> bool {
    HAN.iter().any(|r| cp >= r[0] && cp <= r[1])
}

fn in_cats(cp: u32, mask: u32) -> bool {
    (unicode::bit(unicode::category(cp)) & mask) != 0
}

fn upper_mask() -> u32 {
    unicode::bit(unicode::Category::Lu)
        | unicode::bit(unicode::Category::Lt)
        | unicode::bit(unicode::Category::Lm)
        | unicode::bit(unicode::Category::Lo)
        | unicode::MARK
}

fn lower_mask() -> u32 {
    unicode::bit(unicode::Category::Ll)
        | unicode::bit(unicode::Category::Lm)
        | unicode::bit(unicode::Category::Lo)
        | unicode::MARK
}

/// `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]` (`tiktoken.zig:30`).
fn upperish(cp: u32) -> bool {
    in_cats(cp, upper_mask()) && !is_han(cp)
}

/// `[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]` (`tiktoken.zig:35`).
fn lowerish(cp: u32) -> bool {
    in_cats(cp, lower_mask()) && !is_han(cp)
}

/// `[^\r\n\p{L}\p{N}]` (`tiktoken.zig:40`).
fn lead(cp: u32) -> bool {
    cp != u32::from(b'\r')
        && cp != u32::from(b'\n')
        && !in_cats(cp, unicode::LETTER | unicode::NUMBER)
}

/// `[^\s\p{L}\p{N}]` (`tiktoken.zig:45`).
fn punct(cp: u32) -> bool {
    !unicode::is_space(cp) && !in_cats(cp, unicode::LETTER | unicode::NUMBER)
}

fn number(cp: u32) -> bool {
    in_cats(cp, unicode::NUMBER)
}

fn newline(cp: u32) -> bool {
    cp == u32::from(b'\r') || cp == u32::from(b'\n')
}

#[derive(Clone, Copy)]
struct Text<'a> {
    s: &'a [u8],
}

impl<'a> Text<'a> {
    /// `at` (`tiktoken.zig:52`): invalid subparts read as U+FFFD with their
    /// maximal-subpart length.
    fn at(self, i: usize) -> Option<(u32, usize)> {
        if i >= self.s.len() {
            return None;
        }
        let r = unicode::scan(self.s, i);
        Some((r.cp.unwrap_or(0xFFFD), r.len))
    }

    /// End of the longest run from `i` of code points satisfying `f`
    /// (`tiktoken.zig:59`).
    fn run(self, mut j: usize, f: fn(u32) -> bool) -> usize {
        while let Some((cp, len)) = self.at(j) {
            if !f(cp) {
                break;
            }
            j += len;
        }
        j
    }

    /// `is` (`tiktoken.zig:68`): one matching code point, returning its end.
    fn is(self, i: usize, f: fn(u32) -> bool) -> Option<usize> {
        let (cp, len) = self.at(i)?;
        if f(cp) { Some(i + len) } else { None }
    }
}

const CONTRACTIONS: [&[u8]; 7] = [b"s", b"t", b"re", b"ve", b"m", b"ll", b"d"];

/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)?` after a word: the first alternative that
/// matches, case-insensitively (`tiktoken.zig:75`).
fn contraction(t: Text<'_>, i: usize) -> usize {
    if i >= t.s.len() || t.s[i] != b'\'' {
        return i;
    }
    for alt in CONTRACTIONS {
        let mut j = i + 1;
        let mut ok = true;
        for &ch in alt {
            let Some((cp, len)) = t.at(j) else {
                ok = false;
                break;
            };
            let mut buf = [0u32; 4];
            let variants = unicode::ascii_case_variants(ch, &mut buf);
            if !variants.contains(&cp) {
                ok = false;
                break;
            }
            j += len;
        }
        if ok {
            return j;
        }
    }
    i
}

/// `U* L+` from `j` as the regex backtracks: past the U run if an L follows,
/// else up to the run's last char that is also L (`tiktoken.zig:92`).
fn upper_then_lower(t: Text<'_>, j: usize) -> Option<usize> {
    let mut p = j;
    let mut last_both: Option<usize> = None;
    while let Some((cp, len)) = t.at(p) {
        if !upperish(cp) {
            break;
        }
        if lowerish(cp) {
            last_both = Some(p + len);
        }
        p += len;
    }
    if t.is(p, lowerish).is_some() {
        return Some(t.run(p, lowerish));
    }
    last_both
}

/// `U+ L*` from `j`; `None` when no U starts it (`tiktoken.zig:105`).
fn upper_run(t: Text<'_>, j: usize) -> Option<usize> {
    let e = t.run(j, upperish);
    if e == j {
        None
    } else {
        Some(t.run(e, lowerish))
    }
}

/// The end of the piece Kimi's pattern matches at `i` (alternatives in
/// pattern order), or `None` (`tiktoken.zig:111`).
fn piece(t: Text<'_>, i: usize) -> Option<usize> {
    let (cp, len) = t.at(i)?;
    if is_han(cp) {
        return Some(t.run(i, is_han));
    }
    for word in [
        upper_then_lower as fn(Text<'_>, usize) -> Option<usize>,
        upper_run,
    ] {
        if lead(cp) {
            if let Some(e) = word(t, i + len) {
                return Some(contraction(t, e));
            }
        }
        if let Some(e) = word(t, i) {
            return Some(contraction(t, e));
        }
    }
    if in_cats(cp, unicode::NUMBER) {
        let mut j = i;
        for _ in 0..3 {
            match t.is(j, number) {
                Some(k) => j = k,
                None => break,
            }
        }
        return Some(j);
    }
    if cp == u32::from(b' ') && t.is(i + 1, punct).is_some() {
        return Some(t.run(t.run(i + 1, punct), newline));
    }
    if punct(cp) {
        return Some(t.run(t.run(i, punct), newline));
    }
    if !unicode::is_space(cp) {
        return None;
    }
    let w = t.run(i, unicode::is_space);
    let mut last: Option<usize> = None;
    let mut j = i;
    while j < w {
        let (d, dlen) = t.at(j).expect("j < w <= s.len");
        if newline(d) {
            last = Some(j + dlen);
        }
        j += dlen;
    }
    if let Some(e) = last {
        return Some(e);
    }
    if w == t.s.len() {
        return Some(w);
    }
    let mut prev = i;
    j = i;
    while j < w {
        prev = j;
        j += t.at(j).expect("j < w").1;
    }
    Some(if prev > i { prev } else { w })
}

/// The loader/tokenizer refusals. Upstream's inferred error set plus the
/// local base64/JSON/IO adaptations.
#[derive(Debug)]
pub enum Error {
    BadModel,
    BadConfig,
    TooLarge,
    UnknownPiece,
    UnknownToken,
    Io(std::io::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::BadModel => f.write_str("BadModel"),
            Error::BadConfig => f.write_str("BadConfig"),
            Error::TooLarge => f.write_str("TooLarge"),
            Error::UnknownPiece => f.write_str("UnknownPiece"),
            Error::UnknownToken => f.write_str("UnknownToken"),
            Error::Io(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

fn b64_value(b: u8) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

/// Strict standard-base64 decoded length (`calcSizeForSlice`).
fn base64_size(s: &[u8]) -> Result<usize, Error> {
    if s.len() % 4 != 0 {
        return Err(Error::BadModel);
    }
    let quanta = s.len() / 4;
    let mut n = 0usize;
    for (i, chunk) in s.chunks_exact(4).enumerate() {
        let last = i + 1 == quanta;
        let pad = usize::from(chunk[2] == b'=') + usize::from(chunk[3] == b'=');
        if pad > 0
            && (!last
                || chunk[0] == b'='
                || chunk[1] == b'='
                || (chunk[2] == b'=' && chunk[3] != b'='))
        {
            return Err(Error::BadModel);
        }
        n = n.checked_add(3 - pad).ok_or(Error::TooLarge)?;
    }
    Ok(n)
}

/// Strict standard-base64 decode (`Decoder.decode`), appending to `out`.
fn decode_base64(s: &[u8], out: &mut Vec<u8>) -> Result<(), Error> {
    base64_size(s)?;
    let quanta = s.len() / 4;
    for (i, chunk) in s.chunks_exact(4).enumerate() {
        let last = i + 1 == quanta;
        let pad = usize::from(chunk[2] == b'=') + usize::from(chunk[3] == b'=');
        if pad > 0 && !last {
            return Err(Error::BadModel);
        }
        let v0 = b64_value(chunk[0]).ok_or(Error::BadModel)?;
        let v1 = b64_value(chunk[1]).ok_or(Error::BadModel)?;
        match pad {
            0 => {
                let v2 = b64_value(chunk[2]).ok_or(Error::BadModel)?;
                let v3 = b64_value(chunk[3]).ok_or(Error::BadModel)?;
                out.push((v0 << 2) | (v1 >> 4));
                out.push((v1 << 4) | (v2 >> 2));
                out.push((v2 << 6) | v3);
            }
            1 => {
                let v2 = b64_value(chunk[2]).ok_or(Error::BadModel)?;
                out.push((v0 << 2) | (v1 >> 4));
                out.push((v1 << 4) | (v2 >> 2));
            }
            _ => out.push((v0 << 2) | (v1 >> 4)),
        }
    }
    Ok(())
}

fn trim_rank(mut s: &[u8]) -> &[u8] {
    while let [first, rest @ ..] = s {
        if *first == b' ' || *first == b'\r' {
            s = rest;
        } else {
            break;
        }
    }
    while let [rest @ .., last] = s {
        if *last == b' ' || *last == b'\r' {
            s = rest;
        } else {
            break;
        }
    }
    s
}

/// `std.mem.tokenizeScalar(u8, text, '\n')`: empty lines are skipped.
fn model_lines(text: &[u8]) -> impl Iterator<Item = &[u8]> {
    text.split(|&b| b == b'\n').filter(|line| !line.is_empty())
}

/// Kimi's tiktoken tokenizer (`tiktoken.zig:154`).
#[derive(Debug, Clone)]
pub struct TikToken {
    /// `tiktoken.model`'s decoded token bytes, owned by key.
    pub ranks: HashMap<Vec<u8>, u32>,
    /// Ids `0..first_special`, each a byte range in `bytes`.
    tokens: Vec<(usize, usize)>,
    /// The 256 added-special names at `first_special..first_special + 256`.
    specials: Vec<Vec<u8>>,
    pub first_special: u32,
    /// The contiguous decoded model bytes (`tiktoken.zig:160`).
    pub bytes: Vec<u8>,
}

impl TikToken {
    /// `tiktoken.model` (base64 token, rank a line) and
    /// `tokenizer_config.json`'s special names, from `dir` (`tiktoken.zig:163`).
    ///
    /// # Errors
    /// [`Error::Io`] for unreadable files, [`Error::TooLarge`] past the
    /// upstream read limits, [`Error::BadModel`] for a malformed model and
    /// [`Error::BadConfig`] for a malformed tokenizer config.
    pub fn load(dir: &Path) -> Result<TikToken, Error> {
        let model = std::fs::read(dir.join("tiktoken.model"))?;
        if model.len() > (1 << 30) {
            return Err(Error::TooLarge);
        }
        let mut size = 0usize;
        for line in model_lines(&model) {
            let sp = line
                .iter()
                .position(|&b| b == b' ')
                .ok_or(Error::BadModel)?;
            size = size
                .checked_add(base64_size(&line[..sp])?)
                .ok_or(Error::TooLarge)?;
        }
        let mut bytes: Vec<u8> = Vec::with_capacity(size);
        let mut tokens: Vec<(usize, usize)> = Vec::new();
        let mut ranks: HashMap<Vec<u8>, u32> = HashMap::new();
        for line in model_lines(&model) {
            let sp = line
                .iter()
                .position(|&b| b == b' ')
                .expect("validated in the first pass");
            let start = bytes.len();
            decode_base64(&line[..sp], &mut bytes)?;
            let end = bytes.len();
            let rank_text =
                std::str::from_utf8(trim_rank(&line[sp + 1..])).map_err(|_| Error::BadModel)?;
            let rank: u32 = rank_text.parse().map_err(|_| Error::BadModel)?;
            if rank as usize != tokens.len() {
                return Err(Error::BadModel);
            }
            let decoded = &bytes[start..end];
            if ranks.contains_key(decoded) {
                return Err(Error::BadModel);
            }
            ranks.insert(decoded.to_vec(), rank);
            tokens.push((start, end));
        }
        let first_special: u32 = tokens.len().try_into().map_err(|_| Error::BadModel)?;
        for b in 0..256u16 {
            if !ranks.contains_key(&[b as u8][..]) {
                return Err(Error::BadModel);
            }
        }
        let cfg = std::fs::read(dir.join("tokenizer_config.json"))?;
        if cfg.len() > (1 << 26) {
            return Err(Error::TooLarge);
        }
        let parsed: serde_json::Value =
            serde_json::from_slice(&cfg).map_err(|_| Error::BadConfig)?;
        let root = parsed.as_object().ok_or(Error::BadConfig)?;
        let named = match root.get("added_tokens_decoder") {
            Some(v) => Some(v.as_object().ok_or(Error::BadConfig)?),
            None => None,
        };
        let mut specials = Vec::with_capacity(256);
        for k in 0..256u32 {
            let id = first_special.checked_add(k).ok_or(Error::BadModel)?;
            let name = match named {
                Some(m) => match m.get(&id.to_string()) {
                    Some(entry) => {
                        let obj = entry.as_object().ok_or(Error::BadConfig)?;
                        let content = obj
                            .get("content")
                            .and_then(serde_json::Value::as_str)
                            .ok_or(Error::BadConfig)?;
                        Some(content.as_bytes().to_vec())
                    }
                    None => None,
                },
                None => None,
            };
            specials.push(name.unwrap_or_else(|| format!("<|reserved_token_{id}|>").into_bytes()));
        }
        Ok(TikToken {
            ranks,
            tokens,
            specials,
            first_special,
            bytes,
        })
    }

    /// The vocabulary size (`tokens`), which is `first_special`.
    pub fn token_count(&self) -> usize {
        self.tokens.len()
    }

    /// The special names in id order starting at `first_special`.
    pub fn specials(&self) -> &[Vec<u8>] {
        &self.specials
    }

    fn token_slice(&self, id: usize) -> Option<&[u8]> {
        let &(start, end) = self.tokens.get(id)?;
        Some(&self.bytes[start..end])
    }

    /// tiktoken's byte-pair merge of one piece: repeatedly the leftmost
    /// lowest-ranked adjacent pair (`tiktoken.zig:215`).
    fn bpe(&self, p: &[u8], out: &mut Vec<u32>) -> Result<(), Error> {
        if let Some(&r) = self.ranks.get(p) {
            out.push(r);
            return Ok(());
        }
        let none = u32::MAX;
        let mut starts: Vec<usize> = (0..=p.len()).collect();
        let get = |starts: &[usize], i: usize| -> u32 {
            if i + 2 < starts.len() {
                self.ranks
                    .get(&p[starts[i]..starts[i + 2]])
                    .copied()
                    .unwrap_or(none)
            } else {
                none
            }
        };
        let mut rank: Vec<u32> = (0..p.len()).map(|i| get(&starts, i)).collect();
        loop {
            let mut best = none;
            let mut at = 0usize;
            let pairs = rank.len().saturating_sub(1);
            for (i, &r) in rank[..pairs].iter().enumerate() {
                if r < best {
                    best = r;
                    at = i;
                }
            }
            if best == none {
                break;
            }
            starts.remove(at + 1);
            rank.remove(at + 1);
            rank[at] = get(&starts, at);
            if at > 0 {
                rank[at - 1] = get(&starts, at - 1);
            }
        }
        for i in 0..starts.len().saturating_sub(1) {
            let r = self
                .ranks
                .get(&p[starts[i]..starts[i + 1]])
                .ok_or(Error::UnknownPiece)?;
            out.push(*r);
        }
        Ok(())
    }

    fn ordinary(&self, s: &[u8], out: &mut Vec<u32>) -> Result<(), Error> {
        let txt = Text { s };
        let mut i = 0usize;
        while i < s.len() {
            if let Some(e) = piece(txt, i) {
                self.bpe(&s[i..e], out)?;
                i = e;
            } else {
                i += txt.at(i).expect("i < s.len").1;
            }
        }
        Ok(())
    }

    /// tiktoken's encode with every special allowed: the leftmost (then
    /// longest) special splits the text (`tiktoken.zig:257`).
    fn with_specials(&self, s: &[u8], out: &mut Vec<u32>) -> Result<(), Error> {
        let mut i = 0usize;
        while i < s.len() {
            let mut hit: Option<(usize, u32, usize)> = None;
            let mut j = i;
            'search: while j < s.len() {
                if s[j] == b'<' || s[j] == b'[' {
                    for (k, name) in self.specials.iter().enumerate() {
                        // Labelled: upstream would accept an empty name and
                        // then loop forever on a zero-length match.
                        if !name.is_empty()
                            && s[j..].starts_with(name)
                            && hit.is_none_or(|h| name.len() > h.2)
                        {
                            let id = self.first_special + k as u32;
                            hit = Some((j, id, name.len()));
                        }
                    }
                    if hit.is_some() {
                        break 'search;
                    }
                }
                j += 1;
            }
            let end = hit.map_or(s.len(), |h| h.0);
            self.ordinary(&s[i..end], out)?;
            if let Some(h) = hit {
                out.push(h.1);
                i = h.0 + h.2;
            } else {
                i = s.len();
            }
        }
        Ok(())
    }

    /// Kimi's encode: 400k-character chunks, runs of over 25k spaces or
    /// non-spaces split, specials allowed (`tiktoken.zig:277`).
    ///
    /// # Errors
    /// [`Error::UnknownPiece`] when a piece has no rank decomposition.
    pub fn encode(&self, s: &[u8]) -> Result<Vec<u32>, Error> {
        self.encode_mode(s, true)
    }

    /// Request-local allocation, with the same chunking for ordinary text and
    /// structural special tokens (`tiktoken.zig:282`); the allocator is
    /// implicit in safe Rust.
    ///
    /// # Errors
    /// [`Error::UnknownPiece`] when a piece has no rank decomposition.
    pub fn encode_alloc(&self, s: &[u8], allow_special: bool) -> Result<Vec<u32>, Error> {
        self.encode_mode(s, allow_special)
    }

    fn encode_mode(&self, s: &[u8], allow_special: bool) -> Result<Vec<u32>, Error> {
        let mut out: Vec<u32> = Vec::new();
        let txt = Text { s };
        let mut chunk = 0usize;
        while chunk < s.len() {
            let mut end = chunk;
            let mut chars = 0usize;
            while end < s.len() && chars < 400_000 {
                chars += 1;
                end += txt.at(end).expect("end < s.len").1;
            }
            let mut start = chunk;
            let mut i = chunk;
            let mut run = 0usize;
            let mut space = txt
                .at(chunk)
                .map(|(cp, _)| unicode::is_space(cp))
                .unwrap_or(false);
            while i < end {
                let (cp, len) = txt.at(i).expect("i < end");
                let now = unicode::is_space(cp);
                if now != space {
                    run = 1;
                    space = now;
                } else {
                    run += 1;
                    if run > 25_000 {
                        if allow_special {
                            self.with_specials(&s[start..i], &mut out)?;
                        } else {
                            self.ordinary(&s[start..i], &mut out)?;
                        }
                        start = i;
                        run = 1;
                    }
                }
                i += len;
            }
            if allow_special {
                self.with_specials(&s[start..end], &mut out)?;
            } else {
                self.ordinary(&s[start..end], &mut out)?;
            }
            chunk = end;
        }
        Ok(out)
    }

    /// Raw decode, keeping incomplete UTF-8 bytes (`tiktoken.zig:323`).
    ///
    /// # Errors
    /// [`Error::UnknownToken`] for an id past the vocabulary and 256 specials.
    pub fn decode(&self, ids: &[u32]) -> Result<Vec<u8>, Error> {
        let mut out: Vec<u8> = Vec::new();
        for &id in ids {
            if id < self.first_special {
                let piece = self.token_slice(id as usize).expect("id < first_special");
                out.extend_from_slice(piece);
            } else {
                let off = (id - self.first_special) as usize;
                if off < self.specials.len() {
                    out.extend_from_slice(&self.specials[off]);
                } else {
                    return Err(Error::UnknownToken);
                }
            }
        }
        Ok(out)
    }

    /// The server's decoded text replaces incomplete UTF-8; `token_bytes`
    /// keeps logprob pieces lossless (`tiktoken.zig:335`).
    ///
    /// # Errors
    /// [`Error::UnknownToken`] for an id past the vocabulary and 256 specials.
    pub fn decode_alloc(&self, ids: &[u32]) -> Result<Vec<u8>, Error> {
        let raw = self.decode(ids)?;
        Ok(String::from_utf8_lossy(&raw).into_owned().into_bytes())
    }

    /// One token's exact bytes (`tiktoken.zig:346`).
    pub fn token_bytes(&self, id: u32) -> Option<&[u8]> {
        if id < self.first_special {
            return self.token_slice(id as usize);
        }
        let off = (id - self.first_special) as usize;
        self.specials.get(off).map(Vec::as_slice)
    }

    /// HF's vocabulary strings use the byte alphabet, while added control
    /// tokens keep their literal names (`tiktoken.zig:352`).
    pub fn token_string(&self, id: u32) -> Vec<u8> {
        let Some(bytes) = self.token_bytes(id) else {
            return Vec::new();
        };
        if id >= self.first_special {
            return bytes.to_vec();
        }
        let mut out = Vec::with_capacity(bytes.len() * 2);
        for &b in bytes {
            let cp = super::fast_bpe::byte_chars[usize::from(b)];
            let ch = char::from_u32(cp).expect("byte alphabet codepoints are valid");
            let mut buf = [0u8; 4];
            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> TempDir {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let path = std::env::temp_dir().join(format!(
                "tf-tiktoken-{tag}-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir_all(&path).unwrap();
            TempDir(path)
        }

        fn write(&self, name: &str, bytes: &[u8]) {
            std::fs::write(self.0.join(name), bytes).unwrap();
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

    fn b64_encode(data: &[u8]) -> String {
        let mut out = String::new();
        for chunk in data.chunks(3) {
            let b0 = chunk[0];
            let b1 = *chunk.get(1).unwrap_or(&0);
            let b2 = *chunk.get(2).unwrap_or(&0);
            out.push(B64[usize::from(b0 >> 2)] as char);
            out.push(B64[usize::from(((b0 & 0x03) << 4) | (b1 >> 4))] as char);
            if chunk.len() > 1 {
                out.push(B64[usize::from(((b1 & 0x0F) << 2) | (b2 >> 6))] as char);
            } else {
                out.push('=');
            }
            if chunk.len() > 2 {
                out.push(B64[usize::from(b2 & 0x3F)] as char);
            } else {
                out.push('=');
            }
        }
        out
    }

    /// The model text with all 256 single-byte tokens first, then `extra`
    /// ranks in order.
    fn model_text(extra: &[&[u8]]) -> String {
        let mut out = String::new();
        for b in 0..=255u8 {
            out.push_str(&b64_encode(&[b]));
            out.push_str(&format!(" {b}\n"));
        }
        for (i, piece) in extra.iter().enumerate() {
            out.push_str(&b64_encode(piece));
            out.push_str(&format!(" {}\n", 256 + i));
        }
        out
    }

    fn config(first_special: u32, named: &[(u32, &str)]) -> String {
        let mut items = Vec::new();
        for (offset, content) in named {
            items.push(format!(
                "\"{}\":{{\"content\":{},\"special\":true}}",
                first_special + offset,
                serde_json::Value::String((*content).to_string())
            ));
        }
        format!("{{\"added_tokens_decoder\":{{{}}}}}", items.join(","))
    }

    fn loaded(extra: &[&[u8]], named: &[(u32, &str)]) -> (TempDir, TikToken) {
        let dir = TempDir::new("load");
        dir.write("tiktoken.model", model_text(extra).as_bytes());
        let first_special = 256 + extra.len() as u32;
        dir.write(
            "tokenizer_config.json",
            config(first_special, named).as_bytes(),
        );
        let tok = TikToken::load(&dir.0).unwrap();
        (dir, tok)
    }

    /// Upstream inline walk (`tiktoken.zig:362`).
    #[test]
    fn pieces_follow_kimis_pattern() {
        let cases: &[(&str, Option<usize>)] = &[
            (" hello", Some(6)),
            ("Hello's x", Some(7)),
            ("中文abc", Some(6)),
            ("12345", Some(3)),
            ("  \n\nx", Some(4)),
            ("   x", Some(2)),
            (" !!\n\nx", Some(5)),
        ];
        for &(s, want) in cases {
            assert_eq!(piece(Text { s: s.as_bytes() }, 0), want, "input {s:?}");
        }
        // A zero-length input has no piece.
        assert_eq!(piece(Text { s: b"" }, 0), None);
    }

    #[test]
    fn load_reads_ranks_validates_and_uses_reserved_names() {
        let (_dir, tok) = loaded(
            &[b"ab", b"abc"],
            &[(0, "<|open|>"), (1, "[CTRL]"), (3, "<|open|>x")],
        );
        assert_eq!(tok.first_special, 258);
        assert_eq!(tok.token_count(), 258);
        assert_eq!(tok.token_bytes(0), Some(&[0u8][..]));
        assert_eq!(tok.token_bytes(255), Some(&[255u8][..]));
        assert_eq!(tok.token_bytes(256), Some(&b"ab"[..]));
        assert_eq!(tok.token_bytes(257), Some(&b"abc"[..]));
        assert_eq!(tok.token_bytes(258), Some(&b"<|open|>"[..]));
        assert_eq!(tok.token_bytes(259), Some(&b"[CTRL]"[..]));
        assert_eq!(tok.specials()[2], b"<|reserved_token_260|>".to_vec());
        assert_eq!(tok.token_bytes(260), Some(&b"<|reserved_token_260|>"[..]));
        assert_eq!(tok.token_bytes(514), None);
        assert_eq!(tok.token_bytes(u32::MAX), None);
        // HF strings map model bytes through the GPT-2 byte alphabet, while
        // added tokens keep their literal names.
        assert_eq!(tok.token_string(32), "\u{120}".as_bytes());
        assert_eq!(tok.token_string(258), b"<|open|>");
        assert_eq!(tok.token_string(9999), b"");
        assert_eq!(tok.token_bytes(usize::from(b' ') as u32), Some(&b" "[..]));

        // Malformed models: missing space, bad base64, non-sequential rank,
        // duplicate token, missing a single-byte rank.
        let dir = TempDir::new("bad-model");
        dir.write("tokenizer_config.json", b"{\"added_tokens_decoder\":{}}");
        let good = model_text(&[]);
        dir.write("tiktoken.model", b"AAAA\n");
        assert!(matches!(TikToken::load(&dir.0), Err(Error::BadModel)));
        dir.write("tiktoken.model", b"!!!! 0\n");
        assert!(matches!(TikToken::load(&dir.0), Err(Error::BadModel)));
        let swapped = good.replacen(" 0\n", " 1\n", 1);
        dir.write("tiktoken.model", swapped.as_bytes());
        assert!(matches!(TikToken::load(&dir.0), Err(Error::BadModel)));
        let dup = format!("{good}{} 256\n", b64_encode(&[0]));
        dir.write("tiktoken.model", dup.as_bytes());
        assert!(matches!(TikToken::load(&dir.0), Err(Error::BadModel)));
        let missing_byte = good.replacen(&format!("{} 255\n", b64_encode(&[255])), "", 1);
        dir.write("tiktoken.model", missing_byte.as_bytes());
        assert!(matches!(TikToken::load(&dir.0), Err(Error::BadModel)));
        let truncated = format!("{good}{}", b64_encode(&[1]));
        dir.write("tiktoken.model", truncated.as_bytes());
        assert!(matches!(TikToken::load(&dir.0), Err(Error::BadModel)));

        // Malformed or missing configs.
        dir.write("tiktoken.model", good.as_bytes());
        dir.write("tokenizer_config.json", b"[]");
        assert!(matches!(TikToken::load(&dir.0), Err(Error::BadConfig)));
        dir.write("tokenizer_config.json", b"{\"added_tokens_decoder\":[]}");
        assert!(matches!(TikToken::load(&dir.0), Err(Error::BadConfig)));
        dir.write(
            "tokenizer_config.json",
            b"{\"added_tokens_decoder\":{\"256\":{\"content\":5}}}",
        );
        assert!(matches!(TikToken::load(&dir.0), Err(Error::BadConfig)));
        dir.write("tokenizer_config.json", b"{not json");
        assert!(matches!(TikToken::load(&dir.0), Err(Error::BadConfig)));
        std::fs::remove_file(dir.0.join("tokenizer_config.json")).unwrap();
        assert!(matches!(TikToken::load(&dir.0), Err(Error::Io(_))));
    }

    #[test]
    fn encode_merges_contractions_specials_and_chunk_modes() {
        let (_dir, tok) = loaded(
            &[b"ab", b"abc", b"bc"],
            &[(0, "<|open|>"), (1, "[CTRL]"), (2, "<|open|>x")],
        );
        // "abc": ab (256) wins over bc (258), then abc (257).
        assert_eq!(tok.encode(b"abc").unwrap(), vec![257]);
        // "ab" alone is the merged token.
        assert_eq!(tok.encode(b"ab").unwrap(), vec![256]);
        // "ab's" keeps the contraction with the word; case folds the
        // contraction; the apostrophe and trailing letter stay byte tokens.
        assert_eq!(tok.encode(b"ab's").unwrap(), vec![256, 39, 115]);
        assert_eq!(tok.encode(b"ab'S").unwrap(), vec![256, 39, 83]);
        // Non-BPE pieces: digits are three at a time, Han is one run.
        assert_eq!(tok.encode(b"12345").unwrap(), vec![49, 50, 51, 52, 53]);
        assert_eq!(tok.encode("中文".as_bytes()).unwrap().len(), 6);

        // Specials: leftmost, then longest at that position, and both '<' and
        // '[' triggers. The three extra tokens put first_special at 259.
        let s = b"<|open|>xab[CTRL]";
        assert_eq!(tok.encode(s).unwrap(), vec![261, 256, 260]);
        assert_eq!(
            tok.encode_alloc(b"<|open|>ab", true).unwrap(),
            vec![259, 256]
        );
        let plain = tok.encode_alloc(b"<|open|>ab", false).unwrap();
        assert!(plain.iter().all(|&id| id < tok.first_special));
        assert_eq!(tok.decode(&plain).unwrap(), b"<|open|>ab");

        // Runs over 25k spaces split without changing the per-space ranks.
        let spaces = vec![b' '; 25_002];
        let encoded = tok.encode(&spaces).unwrap();
        assert_eq!(encoded.len(), 25_002);
        assert!(encoded.iter().all(|&id| id == 32));
        // 400k-character chunking across a repeated letter.
        let letters = vec![b'a'; 400_001];
        let encoded = tok.encode(&letters).unwrap();
        assert_eq!(encoded.len(), 400_001);
        assert!(encoded.iter().all(|&id| id == 97));
    }

    #[test]
    fn decode_lossy_token_bytes_and_refusals() {
        let (_dir, tok) = loaded(&[b"ab"], &[(0, "<|open|>")]);
        assert_eq!(tok.first_special, 257);
        // Raw token bytes are byte 0xC3 at id 195.
        assert_eq!(tok.token_bytes(195), Some(&[0xC3u8][..]));
        assert_eq!(tok.decode(&[195]).unwrap(), vec![0xC3]);
        assert_eq!(tok.decode_alloc(&[195]).unwrap(), "\u{fffd}".as_bytes());
        // A valid multi-byte UTF-8 sequence survives lossy decoding.
        assert_eq!(
            tok.decode_alloc(&[0xE4, 0xBD, 0xA0]).unwrap(),
            "你".as_bytes()
        );
        assert_eq!(tok.decode(&[256, 257]).unwrap(), b"ab<|open|>");
        assert_eq!(tok.decode_alloc(&[256, 257]).unwrap(), b"ab<|open|>");
        assert!(matches!(tok.decode(&[257 + 256]), Err(Error::UnknownToken)));
        assert!(matches!(
            tok.decode_alloc(&[u32::MAX]),
            Err(Error::UnknownToken)
        ));
        // The 256th special is the last valid id.
        assert_eq!(
            tok.token_bytes(257 + 255),
            Some(b"<|reserved_token_512|>".as_slice())
        );
        assert_eq!(tok.token_bytes(257 + 256), None);
    }
}
