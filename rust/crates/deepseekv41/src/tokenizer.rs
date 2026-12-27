//! DeepSeek-V4.1's `tokenizer.json` written out as Hugging Face `tokenizers`
//! encodes and ByteLevel-decodes it, exactly.
//!
//! Port of `zig/src/families/deepseek_v41/serve/tokenizer.zig` (468 lines).

use std::collections::HashMap;

use serde_json::Value;
use tensorfold_core::tokenizer::unicode;

use crate::encoder::Encoder;

/// Upstream: `tokenizer.zig:7  pub const Error`.
#[derive(Debug)]
pub enum Error {
    InvalidTokenizer,
    Io(std::io::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::InvalidTokenizer => f.write_str("InvalidTokenizer"),
            Error::Io(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

/// The 32-bit id of a token; ids past the vocabulary decode to nothing (as
/// `tokenizers` skips unknown ids).
///
/// Upstream: `tokenizer.zig:10  pub const Id`.
pub type Id = u32;

/// A byte the vocabulary has no token for.
///
/// Upstream: `tokenizer.zig:13  pub const missing`.
pub const MISSING: Id = u32::MAX - 1;

// code point classes the pre-tokenizer reads
/// Upstream: `tokenizer.zig:16  pub const L`.
pub const L: u8 = 1;
/// Upstream: `tokenizer.zig:17  pub const M`.
pub const M: u8 = 2;
/// Upstream: `tokenizer.zig:18  pub const N`.
pub const N: u8 = 4;
/// Upstream: `tokenizer.zig:19  pub const P`.
pub const P: u8 = 8;
/// Upstream: `tokenizer.zig:20  pub const S`.
pub const S: u8 = 16;
/// Upstream: `tokenizer.zig:21  pub const WS`.
pub const WS: u8 = 32;
/// Upstream: `tokenizer.zig:22  pub const CJK`.
pub const CJK: u8 = 64;
/// Upstream: `tokenizer.zig:23  pub const CRLF`.
pub const CRLF: u8 = 128;

/// Classes of every code point below `TABLE_END`; the rest are looked up
/// (planes 3+ are almost empty).
///
/// Upstream: `tokenizer.zig:26  const table_end`.
pub const TABLE_END: usize = 0x30000;

/// Upstream: `tokenizer.zig:28  fn classOf`.
#[must_use]
pub fn class_of(cp: u32) -> u8 {
    let mut f: u8 = 0;
    let cat = unicode::bit(unicode::category(cp));
    if cat & unicode::LETTER != 0 {
        f |= L;
    }
    if cat & unicode::MARK != 0 {
        f |= M;
    }
    if cat & unicode::NUMBER != 0 {
        f |= N;
    }
    if cat & unicode::PUNCTUATION != 0 {
        f |= P;
    }
    if cat & unicode::SYMBOL != 0 {
        f |= S;
    }
    if unicode::is_space(cp) {
        f |= WS;
    }
    if (0x4E00..=0x9FA5).contains(&cp) || (0x3040..=0x30FF).contains(&cp) {
        f |= CJK;
    }
    if cp == u32::from(b'\r') || cp == u32::from(b'\n') {
        f |= CRLF;
    }
    f
}

/// GPT-2's byte alphabet: printable Latin-1 maps to itself, the other 68 bytes
/// to U+0100 onwards.
///
/// Upstream: `tokenizer.zig:43  const byte_chars`.
const fn byte_chars() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut next: u32 = 256;
    let mut b = 0usize;
    while b < 256 {
        let n = b as u8;
        let printable =
            (n >= b'!' && n <= b'~') || (n >= 0xA1 && n <= 0xAC) || n >= 0xAE;
        table[b] = if printable { b as u32 } else { next };
        if !printable {
            next += 1;
        }
        b += 1;
    }
    table
}

/// Upstream: `tokenizer.zig:43  const byte_chars`.
pub const BYTE_CHARS: [u32; 256] = byte_chars();

/// A merge table: (left, right) -> rank and merged id, the first rank wins.
///
/// Upstream: `tokenizer.zig:55  const Merges`.
#[derive(Debug, Default)]
struct Merges {
    map: HashMap<(Id, Id), u64>,
}

impl Merges {
    fn put(&mut self, left: Id, right: Id, rank: u32, id: Id) {
        self.map
            .entry((left, right))
            .or_insert((u64::from(rank) << 32) | u64::from(id));
    }

    fn get(&self, left: Id, right: Id) -> Option<u64> {
        self.map.get(&(left, right)).copied()
    }
}

/// Added tokens as a byte trie, matched leftmost-longest (`tokenizers`' Aho-Corasick
/// split).
///
/// Upstream: `tokenizer.zig:86  const Trie`.
#[derive(Debug)]
struct Trie {
    first: [u32; 256],
    edges: HashMap<u64, u32>,
    ends: Vec<Option<Id>>,
}

impl Default for Trie {
    fn default() -> Self {
        Trie {
            first: [0; 256],
            edges: HashMap::new(),
            ends: Vec::new(),
        }
    }
}

/// A matched added token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Hit {
    pub(crate) start: usize,
    pub(crate) end: usize,
    pub(crate) id: Id,
}

impl Trie {
    fn insert(&mut self, s: &[u8], id: Id) {
        if s.is_empty() {
            return;
        }
        if self.ends.is_empty() {
            self.ends.push(None);
        }
        let mut node: u32 = 0;
        for (i, &b) in s.iter().enumerate() {
            let slot: &mut u32 = if i == 0 {
                &mut self.first[b as usize]
            } else {
                self.edges.entry((u64::from(node) << 8) | u64::from(b)).or_insert(0)
            };
            if *slot == 0 {
                self.ends.push(None);
                *slot = u32::try_from(self.ends.len() - 1).expect("trie node fits");
            }
            node = *slot;
        }
        if self.ends[node as usize].is_none() {
            self.ends[node as usize] = Some(id);
        }
    }

    /// The leftmost match at or after `from`, longest at its start.
    fn next(&self, s: &[u8], from: usize) -> Option<Hit> {
        let mut i = from;
        while i < s.len() {
            let mut node = self.first[s[i] as usize];
            if node == 0 {
                i += 1;
                continue;
            }
            let mut best: Option<Hit> = None;
            let mut j = i + 1;
            loop {
                if let Some(id) = self.ends[node as usize] {
                    best = Some(Hit {
                        start: i,
                        end: j,
                        id,
                    });
                }
                if j == s.len() {
                    break;
                }
                match self.edges.get(&((u64::from(node) << 8) | u64::from(s[j]))) {
                    Some(&n) => node = n,
                    None => break,
                }
                j += 1;
            }
            if best.is_some() {
                return best;
            }
            i += 1;
        }
        None
    }
}

/// Upstream: `tokenizer.zig:128  pub const Tokenizer`.
#[derive(Debug)]
pub struct Tokenizer {
    /// Every id's decoded bytes: `bytes[offsets[id]..offsets[id + 1]]`.
    bytes: Vec<u8>,
    offsets: Vec<u32>,
    byte_id: [Id; 256],
    merges: Merges,
    raw: Trie,
    normalized: Trie,
    special: Vec<bool>,
    strings: Vec<String>,
    by_string: HashMap<String, Id>,
    classes: Vec<u8>,
}

impl Tokenizer {
    /// Upstream: `tokenizer.zig:145  Tokenizer.vocabSize`.
    #[must_use]
    pub fn vocab_size(&self) -> u32 {
        u32::try_from(self.offsets.len() - 1).expect("vocab fits u32")
    }

    /// Loads `dir/tokenizer.json` (or the file itself when `path` ends in .json).
    ///
    /// Upstream: `tokenizer.zig:148  Tokenizer.load`.
    ///
    /// # Errors
    /// [`Error::Io`] when the file cannot be read, [`Error::InvalidTokenizer`]
    /// for malformed tokenizer JSON.
    pub fn load(path: &str) -> Result<Tokenizer, Error> {
        let file = if path.ends_with(".json") {
            std::path::PathBuf::from(path)
        } else {
            std::path::Path::new(path).join("tokenizer.json")
        };
        let text = std::fs::read(&file)?;
        Tokenizer::parse(&text)
    }

    /// Upstream: `tokenizer.zig:158  Tokenizer.parse`.
    ///
    /// # Errors
    /// [`Error::InvalidTokenizer`] for malformed tokenizer JSON.
    pub fn parse(json_text: &[u8]) -> Result<Tokenizer, Error> {
        let doc: Value = serde_json::from_slice(json_text).map_err(|_| Error::InvalidTokenizer)?;
        let obj = doc.as_object().ok_or(Error::InvalidTokenizer)?;
        let model = obj.get("model").ok_or(Error::InvalidTokenizer)?;
        let mobj = model.as_object().ok_or(Error::InvalidTokenizer)?;
        let vocab = mobj.get("vocab").ok_or(Error::InvalidTokenizer)?;
        let merges = mobj.get("merges").ok_or(Error::InvalidTokenizer)?;
        let vobj = vocab.as_object().ok_or(Error::InvalidTokenizer)?;
        let marr = merges.as_array().ok_or(Error::InvalidTokenizer)?;
        // upstream defaults a missing added_tokens to an empty array
        let added: &[Value] = match obj.get("added_tokens") {
            Some(a) => a.as_array().ok_or(Error::InvalidTokenizer)?,
            None => &[],
        };

        let mut size: usize = 0;
        for v in vobj.values() {
            let id = v.as_i64().ok_or(Error::InvalidTokenizer)?;
            if id < 0 {
                return Err(Error::InvalidTokenizer);
            }
            size = size.max(usize::try_from(id).unwrap() + 1);
        }
        for x in added {
            let id = x
                .get("id")
                .and_then(Value::as_i64)
                .ok_or(Error::InvalidTokenizer)?;
            if id < 0 {
                return Err(Error::InvalidTokenizer);
            }
            size = size.max(usize::try_from(id).unwrap() + 1);
        }
        let mut strings: Vec<String> = vec![String::new(); size];
        let mut by_string: HashMap<String, Id> = HashMap::new();
        for (piece, v) in vobj {
            let id = v.as_i64().ok_or(Error::InvalidTokenizer)?;
            let id = Id::try_from(id).map_err(|_| Error::InvalidTokenizer)?;
            strings[id as usize] = piece.clone();
            by_string.insert(piece.clone(), id);
        }
        let mut special = vec![false; size];
        let mut raw = Trie::default();
        let mut normalized = Trie::default();
        for x in added {
            let content = x
                .get("content")
                .and_then(Value::as_str)
                .ok_or(Error::InvalidTokenizer)?;
            let id = x
                .get("id")
                .and_then(Value::as_i64)
                .ok_or(Error::InvalidTokenizer)?;
            let id = Id::try_from(id).map_err(|_| Error::InvalidTokenizer)?;
            let is_special = x
                .get("special")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let norm = x
                .get("normalized")
                .and_then(Value::as_bool)
                .unwrap_or(!is_special);
            if x.get("single_word").and_then(Value::as_bool) == Some(true) {
                return Err(Error::InvalidTokenizer);
            }
            let piece = content.to_owned();
            strings[id as usize] = piece.clone();
            by_string.insert(piece.clone(), id);
            special[id as usize] = is_special;
            if norm {
                normalized.insert(piece.as_bytes(), id);
            } else {
                raw.insert(piece.as_bytes(), id);
            }
        }

        // decoded bytes: a token whose characters are all in the byte alphabet maps
        // through it, else its own UTF-8
        let mut char_byte = [-1i16; 0x144];
        for (b, &cp) in BYTE_CHARS.iter().enumerate() {
            char_byte[cp as usize] = i16::try_from(b).expect("byte");
        }
        let mut offsets = vec![0u32; size + 1];
        let mut out: Vec<u8> = Vec::new();
        for (id, piece) in strings.iter().enumerate() {
            offsets[id] = u32::try_from(out.len()).expect("bytes fit u32");
            let start = out.len();
            let mut ok = true;
            for ch in piece.chars() {
                let cp = ch as usize;
                if cp >= char_byte.len() || char_byte[cp] < 0 {
                    ok = false;
                    break;
                }
                out.push(char_byte[cp] as u8);
            }
            if !ok {
                out.truncate(start);
                out.extend_from_slice(piece.as_bytes());
            }
        }
        offsets[size] = u32::try_from(out.len()).expect("bytes fit u32");

        let mut byte_id = [MISSING; 256];
        let mut buf = [0u8; 4];
        for (b, &cp) in BYTE_CHARS.iter().enumerate() {
            let ch = char::from_u32(cp).expect("byte char");
            let enc = ch.encode_utf8(&mut buf);
            byte_id[b] = by_string.get(enc).copied().unwrap_or(MISSING);
        }

        let mut merge_map = Merges::default();
        for (rank, m) in marr.iter().enumerate() {
            let (left, right): (&str, &str) = if let Some(pair) = m.as_str() {
                let sp = pair.find(' ').ok_or(Error::InvalidTokenizer)?;
                (&pair[..sp], &pair[sp + 1..])
            } else if let Some(pair) = m.as_array() {
                if pair.len() != 2 {
                    return Err(Error::InvalidTokenizer);
                }
                let l = pair[0].as_str().ok_or(Error::InvalidTokenizer)?;
                let r = pair[1].as_str().ok_or(Error::InvalidTokenizer)?;
                (l, r)
            } else {
                return Err(Error::InvalidTokenizer);
            };
            let joined = format!("{left}{right}");
            let l = *by_string.get(left).ok_or(Error::InvalidTokenizer)?;
            let r = *by_string.get(right).ok_or(Error::InvalidTokenizer)?;
            let id = *by_string.get(&joined).ok_or(Error::InvalidTokenizer)?;
            let rank = u32::try_from(rank).map_err(|_| Error::InvalidTokenizer)?;
            merge_map.put(l, r, rank, id);
        }

        let mut classes = vec![0u8; TABLE_END];
        for (cp, c) in classes.iter_mut().enumerate() {
            let cp = cp as u32;
            *c = if (0xD800..=0xDFFF).contains(&cp) {
                0
            } else {
                class_of(cp)
            };
        }
        Ok(Tokenizer {
            bytes: out,
            offsets,
            byte_id,
            merges: merge_map,
            raw,
            normalized,
            special,
            strings,
            by_string,
            classes,
        })
    }

    /// An id's bytes as the ByteLevel decoder gives them (possibly part of a
    /// character).
    ///
    /// Upstream: `tokenizer.zig:295  Tokenizer.tokenBytes`.
    #[must_use]
    pub fn token_bytes(&self, id: Id) -> &[u8] {
        if id as usize >= self.offsets.len() - 1 {
            return b"";
        }
        let i = id as usize;
        &self.bytes[self.offsets[i] as usize..self.offsets[i + 1] as usize]
    }

    /// The id of a whole token string (`convert_tokens_to_ids`): a special or
    /// added token's content included.
    ///
    /// Upstream: `tokenizer.zig:301  Tokenizer.tokenId`.
    #[must_use]
    pub fn token_id(&self, piece: &str) -> Option<Id> {
        self.by_string.get(piece).copied()
    }

    /// Upstream: `tokenizer.zig:305  Tokenizer.tokenString`.
    #[must_use]
    pub fn token_string(&self, id: Id) -> &str {
        self.strings
            .get(id as usize)
            .map(String::as_str)
            .unwrap_or("")
    }

    /// Upstream: `tokenizer.zig:309  Tokenizer.isSpecial`.
    #[must_use]
    pub fn is_special(&self, id: Id) -> bool {
        self.special.get(id as usize).copied().unwrap_or(false)
    }

    /// Upstream: `tokenizer.zig:313  Tokenizer.class`.
    #[must_use]
    pub fn class(&self, cp: u32) -> u8 {
        if (cp as usize) < TABLE_END {
            self.classes[cp as usize]
        } else {
            class_of(cp)
        }
    }

    /// `encode(text)` into a new id list.
    ///
    /// Upstream: `tokenizer.zig:328  Tokenizer.encodeAlloc`.
    #[must_use]
    pub fn encode_all(&self, text: &[u8]) -> Vec<Id> {
        let mut e = Encoder::new(self);
        let mut out = Vec::new();
        e.encode(text, &mut out);
        out
    }

    /// `decode(ids, skip_special_tokens=False)`: every id's bytes, then invalid
    /// UTF-8 as U+FFFD (from_utf8_lossy).
    ///
    /// Upstream: `tokenizer.zig:337  Tokenizer.decodeAlloc`.
    #[must_use]
    pub fn decode_all(&self, ids: &[Id]) -> Vec<u8> {
        let mut d = Detokenizer::new(self);
        let mut out = Vec::new();
        for &id in ids {
            d.push(id, &mut out);
        }
        d.flush(&mut out);
        out
    }

    pub(crate) fn byte_id(&self, b: u8) -> Id {
        self.byte_id[b as usize]
    }

    pub(crate) fn merge(&self, left: Id, right: Id) -> Option<u64> {
        self.merges.get(left, right)
    }

    pub(crate) fn raw_next(&self, s: &[u8], from: usize) -> Option<Hit> {
        self.raw.next(s, from)
    }

    pub(crate) fn normalized_next(&self, s: &[u8], from: usize) -> Option<Hit> {
        self.normalized.next(s, from)
    }
}

/// Text from ids a token at a time, equal to decoding all at once; invalid
/// maximal subparts become U+FFFD.
///
/// Upstream: `tokenizer.zig:362  pub const Detokenizer`.
pub struct Detokenizer<'a> {
    tok: &'a Tokenizer,
    held: [u8; 4],
    n: u8,
}

impl<'a> Detokenizer<'a> {
    /// A fresh detokenizer over `tok`.
    #[must_use]
    pub fn new(tok: &'a Tokenizer) -> Detokenizer<'a> {
        Detokenizer {
            tok,
            held: [0; 4],
            n: 0,
        }
    }

    /// Appends the text `id` completes to `out`.
    ///
    /// Upstream: `tokenizer.zig:370  Detokenizer.push`.
    pub fn push(&mut self, id: Id, out: &mut Vec<u8>) {
        let b = self.tok.token_bytes(id);
        if b.is_empty() {
            return;
        }
        if self.n == 0 && std::str::from_utf8(b).is_ok() {
            out.extend_from_slice(b);
            return;
        }
        for &x in b {
            self.byte(x, out);
        }
    }

    /// Whether a character is waiting for its next bytes.
    ///
    /// Upstream: `tokenizer.zig:381  Detokenizer.pending`.
    #[must_use]
    pub fn pending(&self) -> bool {
        self.n > 0
    }

    fn byte(&mut self, x: u8, out: &mut Vec<u8>) {
        self.held[self.n as usize] = x;
        self.n += 1;
        while self.n > 0 {
            match scan_prefix(&self.held[..self.n as usize]) {
                Scan::Incomplete => return,
                Scan::Char(len) => {
                    out.extend_from_slice(&self.held[..len]);
                    self.drop(len);
                }
                Scan::Invalid(len) => {
                    out.extend_from_slice("\u{FFFD}".as_bytes());
                    self.drop(len);
                }
            }
        }
    }

    fn drop(&mut self, len: usize) {
        let n = self.n as usize;
        self.held.copy_within(len..n, 0);
        self.n -= u8::try_from(len).expect("at most 4");
    }

    /// The end of the stream: a character still incomplete is one U+FFFD.
    ///
    /// Upstream: `tokenizer.zig:403  Detokenizer.flush`.
    pub fn flush(&mut self, out: &mut Vec<u8>) {
        if self.n > 0 {
            out.extend_from_slice("\u{FFFD}".as_bytes());
        }
        self.n = 0;
    }
}

enum Scan {
    Char(usize),
    Invalid(usize),
    Incomplete,
}

/// The sequence at the start of `s`: a whole character, an invalid maximal
/// subpart, or a prefix still open.
///
/// Upstream: `tokenizer.zig:414  fn scanPrefix`.
fn scan_prefix(s: &[u8]) -> Scan {
    let b = s[0];
    if b < 0x80 {
        return Scan::Char(1);
    }
    let mut lo: u8 = 0x80;
    let mut hi: u8 = 0xBF;
    let need: usize = match b {
        0xC2..=0xDF => 1,
        0xE0..=0xEF => 2,
        0xF0..=0xF4 => 3,
        _ => return Scan::Invalid(1),
    };
    if b == 0xE0 {
        lo = 0xA0;
    }
    if b == 0xED {
        hi = 0x9F;
    }
    if b == 0xF0 {
        lo = 0x90;
    }
    if b == 0xF4 {
        hi = 0x8F;
    }
    for j in 1..need + 1 {
        if j >= s.len() {
            return Scan::Incomplete;
        }
        if s[j] < lo || s[j] > hi {
            return Scan::Invalid(j);
        }
        lo = 0x80;
        hi = 0xBF;
    }
    Scan::Char(need + 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `tokenizer.zig:440`: byte-level BPE with merges in rank order,
    /// added tokens in two passes, and decode.
    #[test]
    fn byte_level_bpe_merges_added_tokens_and_decode() {
        let json = r#"{"added_tokens":[{"id":9,"content":"<s>","special":true,"normalized":false},{"id":10,"content":"<u>","special":false,"normalized":true}],
 "model":{"type":"BPE","vocab":{"a":0,"b":1,"Ġ":2,"ab":3,"Ġa":4,"Ġab":5,"1":6,"2":7,"12":8},"merges":["Ġ a","a b","Ġa b","1 2"]}}"#;
        let t = Tokenizer::parse(json.as_bytes()).expect("tokenizer");
        let ids = t.encode_all(b"ab ab<s>121<u>");
        assert_eq!(ids, vec![3, 5, 9, 8, 6, 10]);
        let text = t.decode_all(&ids);
        assert_eq!(text, b"ab ab<s>121<u>");
        // added token ids round-trip through tokenString/tokenId and special
        assert_eq!(t.token_id("<s>"), Some(9));
        assert!(t.is_special(9));
        assert!(!t.is_special(10));
        assert_eq!(t.token_string(9), "<s>");
    }

    /// Mirrors `tokenizer.zig:456`: the detokenizer holds a split character and
    /// replaces invalid bytes as from_utf8_lossy does.
    #[test]
    fn detokenizer_holds_split_character_and_replaces_invalid() {
        let json = r#"{"model":{"type":"BPE","vocab":{"a":0},"merges":[]}}"#;
        let t = Tokenizer::parse(json.as_bytes()).expect("tokenizer");
        let mut d = Detokenizer::new(&t);
        let mut out = Vec::new();
        let feed = |d: &mut Detokenizer<'_>, bytes: &[u8], out: &mut Vec<u8>| {
            for &x in bytes {
                d.byte(x, out);
            }
        };
        feed(&mut d, b"\xe4\xbd", &mut out);
        assert!(d.pending() && out.is_empty());
        feed(&mut d, &[0xa0], &mut out);
        assert_eq!(out, "你".as_bytes());
        feed(&mut d, b"\xe4x\xff\xf0\x9f", &mut out);
        d.flush(&mut out);
        assert_eq!(String::from_utf8(out).unwrap(), "你\u{FFFD}x\u{FFFD}\u{FFFD}");
    }
}
