//! The word-level models of tokenizer.json: BPE (merge ranks, byte fallback,
//! unk fusing), WordPiece and WordLevel.
//!
//! Port of `zig/src/core/tokenizer/model.zig` (297 lines). Host-safe: no
//! unsafe, no allocator plumbing. Zig's streaming `std.json.Scanner` loader is
//! adapted to a `serde_json::Value` document (the caller parses
//! `tokenizer.json` once), and the per-call arena `steps.Context` disappears:
//! `tokenize` appends to an owned `Vec<u32>`. The externally supplied
//! `vocab`/`tokens` maps are kept as in upstream so model-vocabulary ids and
//! added-token visibility (`Model::id`) behave identically.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};

use serde_json::Value;

use super::unicode;

/// Upstream: `model.zig:8  pub const Kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Bpe,
    WordPiece,
    WordLevel,
}

/// Upstream: `model.zig:9  pub const Error` (minus the JSON scanner errors,
/// which serde_json reports to the caller before `load` is reached).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnsupportedModel,
    InvalidTokenizer,
    UnknownTokenMissing,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::UnsupportedModel => "UnsupportedModel",
            Error::InvalidTokenizer => "InvalidTokenizer",
            Error::UnknownTokenMissing => "UnknownTokenMissing",
        })
    }
}

impl std::error::Error for Error {}

/// Upstream: `model.zig:11  pub const Merge`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Merge {
    pub rank: u32,
    pub id: u32,
}

/// The highest token id a tokenizer file may name: the id table is dense, so
/// a file's largest id sizes an allocation.
///
/// Upstream: `model.zig:14  pub const max_id`.
pub const MAX_ID: u32 = (1 << 24) - 1;

/// Upstream: `model.zig:16  pub const Model`.
#[derive(Clone, Debug)]
pub struct Model {
    pub kind: Kind,
    pub unk_token: Option<String>,
    pub prefix: Option<String>,
    pub suffix: Option<String>,
    pub fuse_unk: bool,
    pub byte_fallback: bool,
    pub ignore_merges: bool,
    pub max_chars: usize,
    pub merges: HashMap<u64, Merge>,
    pub byte_ids: [Option<u32>; 256],
    /// Ids at or past this are added tokens unless the model's vocabulary holds them.
    pub size: u32,
    pub added_only: HashSet<String>,
}

impl Model {
    /// Upstream: `model.zig:31  pub fn empty`.
    #[must_use]
    pub fn empty(kind: Kind) -> Model {
        Model {
            kind,
            unk_token: if kind == Kind::WordPiece {
                Some("[UNK]".to_string())
            } else {
                None
            },
            prefix: if kind == Kind::WordPiece {
                Some("##".to_string())
            } else {
                None
            },
            suffix: None,
            fuse_unk: false,
            byte_fallback: false,
            ignore_merges: false,
            max_chars: 100,
            merges: HashMap::new(),
            byte_ids: [None; 256],
            size: 0,
            added_only: HashSet::new(),
        }
    }

    /// Model-vocabulary id of `s`; added tokens outside the model vocabulary
    /// are invisible to the model.
    ///
    /// Upstream: `model.zig:36  pub fn id`.
    #[must_use]
    pub fn id(&self, vocab: &HashMap<String, u32>, s: &str) -> Option<u32> {
        let found = *vocab.get(s)?;
        if found >= self.size && self.added_only.contains(s) {
            return None;
        }
        Some(found)
    }

    fn unk(&self, vocab: &HashMap<String, u32>) -> Result<u32, Error> {
        let token = self
            .unk_token
            .as_deref()
            .ok_or(Error::UnknownTokenMissing)?;
        self.id(vocab, token).ok_or(Error::UnknownTokenMissing)
    }

    /// Upstream: `model.zig:46  pub fn tokenize`. `word` is valid UTF-8, as
    /// upstream's `unicode.decodeAt` walk assumes.
    pub fn tokenize(
        &self,
        vocab: &HashMap<String, u32>,
        word: &str,
        out: &mut Vec<u32>,
    ) -> Result<(), Error> {
        if word.is_empty() {
            return Ok(());
        }
        match self.kind {
            Kind::Bpe => self.bpe(vocab, word, out),
            Kind::WordPiece => self.wordpiece(vocab, word, out),
            Kind::WordLevel => {
                let id = match self.id(vocab, word) {
                    Some(id) => id,
                    None => self.unk(vocab)?,
                };
                out.push(id);
                Ok(())
            }
        }
    }

    fn pair(&self, left: u32, right: u32) -> Option<Merge> {
        self.merges
            .get(&((u64::from(left) << 32) | u64::from(right)))
            .copied()
    }

    fn bpe(
        &self,
        vocab: &HashMap<String, u32>,
        word: &str,
        out: &mut Vec<u32>,
    ) -> Result<(), Error> {
        if self.ignore_merges {
            if let Some(whole) = self.id(vocab, word) {
                out.push(whole);
                return Ok(());
            }
        }
        let mut symbols: Vec<Symbol> = Vec::new();
        let mut pending_unk: Option<u32> = None;
        let bytes = word.as_bytes();
        let mut i: usize = 0;
        while i < bytes.len() {
            let len = unicode::decode_at(bytes, i).len;
            let raw = &word[i..i + len];
            let mut piece = String::new();
            let s: &str = if (i > 0 && self.prefix.is_some())
                || (i + len == bytes.len() && self.suffix.is_some())
            {
                if i > 0 {
                    if let Some(prefix) = &self.prefix {
                        piece.push_str(prefix);
                    }
                }
                piece.push_str(raw);
                if i + len == bytes.len() {
                    if let Some(suffix) = &self.suffix {
                        piece.push_str(suffix);
                    }
                }
                &piece
            } else {
                raw
            };
            i += len;
            if let Some(found) = self.id(vocab, s) {
                if let Some(u) = pending_unk.take() {
                    symbols.push(Symbol::new(u));
                }
                symbols.push(Symbol::new(found));
                continue;
            }
            if self.byte_fallback {
                // tokenizers adds byte tokens without flushing a pending unk,
                // so the unk lands after them.
                let all = s.bytes().all(|b| self.byte_ids[usize::from(b)].is_some());
                if all {
                    for b in s.bytes() {
                        if let Some(id) = self.byte_ids[usize::from(b)] {
                            symbols.push(Symbol::new(id));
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
                    symbols.push(Symbol::new(u));
                }
                pending_unk = Some(self.unk(vocab)?);
            }
        }
        if let Some(u) = pending_unk {
            symbols.push(Symbol::new(u));
        }
        for k in 0..symbols.len() {
            symbols[k].prev = k as i32 - 1;
            symbols[k].next = if k + 1 < symbols.len() {
                (k + 1) as i32
            } else {
                -1
            };
        }
        let mut queue: BinaryHeap<Candidate> = BinaryHeap::new();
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
            symbols[pos].id = top.id;
            symbols[pos].next = symbols[right].next;
            symbols[right].alive = false;
            if symbols[pos].next >= 0 {
                let next = symbols[pos].next as usize;
                symbols[next].prev = top.pos as i32;
            }
            if symbols[pos].prev >= 0 {
                let prev = symbols[pos].prev as usize;
                if let Some(hit) = self.pair(symbols[prev].id, symbols[pos].id) {
                    queue.push(Candidate {
                        rank: hit.rank,
                        pos: symbols[pos].prev as u32,
                        id: hit.id,
                    });
                }
            }
            if symbols[pos].next >= 0 {
                let next = symbols[pos].next as usize;
                if let Some(hit) = self.pair(symbols[pos].id, symbols[next].id) {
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

    fn wordpiece(
        &self,
        vocab: &HashMap<String, u32>,
        word: &str,
        out: &mut Vec<u32>,
    ) -> Result<(), Error> {
        if word.chars().count() > self.max_chars {
            let unk = self.unk(vocab)?;
            out.push(unk);
            return Ok(());
        }
        let mark = out.len();
        let mut piece = String::new();
        let mut start: usize = 0;
        while start < word.len() {
            let mut end = word.len();
            let mut found: Option<u32> = None;
            while start < end {
                piece.clear();
                if start > 0 {
                    if let Some(prefix) = &self.prefix {
                        piece.push_str(prefix);
                    }
                }
                piece.push_str(&word[start..end]);
                if let Some(hit) = self.id(vocab, &piece) {
                    found = Some(hit);
                    break;
                }
                end -= 1;
                let bytes = word.as_bytes();
                while bytes[end] & 0xC0 == 0x80 {
                    end -= 1;
                }
            }
            let Some(hit) = found else {
                out.truncate(mark);
                let unk = self.unk(vocab)?;
                out.push(unk);
                return Ok(());
            };
            out.push(hit);
            start = end;
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
struct Symbol {
    id: u32,
    prev: i32,
    next: i32,
    alive: bool,
}

impl Symbol {
    fn new(id: u32) -> Symbol {
        Symbol {
            id,
            prev: 0,
            next: 0,
            alive: true,
        }
    }
}

/// Min-heap order on `(rank, pos)` matching upstream's `order` (`model.zig:58`).
#[derive(Clone, Copy, Debug)]
struct Candidate {
    rank: u32,
    pos: u32,
    id: u32,
}

impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.rank == other.rank && self.pos == other.pos
    }
}

impl Eq for Candidate {}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reversed for Rust's max-heap: smallest rank, then smallest pos, pops first.
        other
            .rank
            .cmp(&self.rank)
            .then_with(|| other.pos.cmp(&self.pos))
    }
}

/// Upstream helper `model.zig:159  fn nextString`: strings pass, null is
/// None, anything else is InvalidTokenizer.
fn next_string(v: &Value) -> Result<Option<&str>, Error> {
    match v {
        Value::String(s) => Ok(Some(s)),
        Value::Null => Ok(None),
        _ => Err(Error::InvalidTokenizer),
    }
}

/// Upstream helper `model.zig:168  fn nextBool`: null is false.
fn next_bool(v: &Value) -> Result<bool, Error> {
    match v {
        Value::Bool(b) => Ok(*b),
        Value::Null => Ok(false),
        _ => Err(Error::InvalidTokenizer),
    }
}

/// Upstream helper `model.zig:177  fn nextCount`: a non-negative integer, or
/// None for null or any unparseable number (negative, float, huge).
fn next_count(v: &Value) -> Result<Option<u64>, Error> {
    match v {
        Value::Number(n) => Ok(n.as_u64()),
        Value::Null => Ok(None),
        _ => Err(Error::InvalidTokenizer),
    }
}

/// Streams the "model" object: the vocabulary goes into `vocab` and `tokens`,
/// strings are owned by the returned model.
///
/// Upstream: `model.zig:186  pub fn load`. `doc` is the parsed `"model"`
/// member of tokenizer.json; `vocab` and `tokens` are the caller's external
/// maps (model vocabulary plus any added tokens the caller already inserted,
/// which is what upstream's `vocab.count()` sizes `Model::size` from).
pub fn load(
    doc: &Value,
    vocab: &mut HashMap<String, u32>,
    tokens: &mut HashMap<u32, String>,
) -> Result<Model, Error> {
    let Value::Object(object) = doc else {
        return Err(Error::InvalidTokenizer);
    };
    let mut kind: Option<&str> = None;
    let mut model = Model::empty(Kind::Bpe);
    let mut prefix: Option<String> = None;
    let mut have_prefix = false;
    let mut unk: Option<String> = None;
    let mut have_unk = false;
    let mut merges: Vec<(String, String)> = Vec::new();
    for (key, value) in object {
        match key.as_str() {
            "type" => kind = next_string(value)?,
            "vocab" => {
                let Value::Object(entries) = value else {
                    return Err(Error::UnsupportedModel);
                };
                for (token, count) in entries {
                    let Some(value) = next_count(count)? else {
                        return Err(Error::InvalidTokenizer);
                    };
                    let at = u32::try_from(value).map_err(|_| Error::InvalidTokenizer)?;
                    if at > MAX_ID {
                        return Err(Error::InvalidTokenizer);
                    }
                    vocab.insert(token.clone(), at);
                    tokens.insert(at, token.clone());
                }
            }
            "merges" => {
                let Value::Array(items) = value else {
                    return Err(Error::InvalidTokenizer);
                };
                for item in items {
                    match item {
                        Value::String(line) => {
                            if line.starts_with("#version") {
                                continue;
                            }
                            let mut parts = line.split(' ');
                            let left = parts.next().unwrap_or_default();
                            let Some(right) = parts.next() else {
                                return Err(Error::InvalidTokenizer);
                            };
                            if parts.next().is_some() {
                                return Err(Error::InvalidTokenizer);
                            }
                            merges.push((left.to_string(), right.to_string()));
                        }
                        Value::Array(pair) => {
                            if pair.len() != 2 {
                                return Err(Error::InvalidTokenizer);
                            }
                            let left = next_string(&pair[0])?.ok_or(Error::InvalidTokenizer)?;
                            let right = next_string(&pair[1])?.ok_or(Error::InvalidTokenizer)?;
                            merges.push((left.to_string(), right.to_string()));
                        }
                        _ => return Err(Error::InvalidTokenizer),
                    }
                }
            }
            "unk_token" => {
                unk = next_string(value)?.map(str::to_string);
                have_unk = true;
            }
            "continuing_subword_prefix" => {
                prefix = next_string(value)?.map(str::to_string);
                have_prefix = true;
            }
            "end_of_word_suffix" => {
                model.suffix = next_string(value)?.map(str::to_string);
            }
            "fuse_unk" => model.fuse_unk = next_bool(value)?,
            "byte_fallback" => model.byte_fallback = next_bool(value)?,
            "ignore_merges" => model.ignore_merges = next_bool(value)?,
            "max_input_chars_per_word" => {
                model.max_chars =
                    next_count(value)?.map_or(100, |n| usize::try_from(n).unwrap_or(usize::MAX));
            }
            "dropout" => {
                // BPE dropout samples merges at random, so no exact encoding exists.
                match value {
                    Value::Null => {}
                    Value::Number(n) => {
                        let parsed = n.as_f64().unwrap_or(1.0);
                        if parsed > 0.0 {
                            return Err(Error::UnsupportedModel);
                        }
                    }
                    _ => return Err(Error::InvalidTokenizer),
                }
            }
            _ => {}
        }
    }
    let name = kind.ok_or(Error::UnsupportedModel)?;
    model.kind = match name {
        "BPE" => Kind::Bpe,
        "WordPiece" => Kind::WordPiece,
        "WordLevel" => Kind::WordLevel,
        _ => return Err(Error::UnsupportedModel),
    };
    let defaults = Model::empty(model.kind);
    model.prefix = if have_prefix { prefix } else { defaults.prefix };
    model.unk_token = if have_unk {
        unk
    } else if model.kind == Kind::WordLevel {
        Some("<unk>".to_string())
    } else {
        defaults.unk_token
    };
    model.size = u32::try_from(vocab.len()).map_err(|_| Error::InvalidTokenizer)?;
    if model.kind != Kind::Bpe {
        return Ok(model);
    }
    if model.prefix.as_deref() == Some("") {
        model.prefix = None;
    }
    if model.suffix.as_deref() == Some("") {
        model.suffix = None;
    }
    if model.byte_fallback {
        for (b, slot) in model.byte_ids.iter_mut().enumerate() {
            let name = format!("<0x{b:02X}>");
            *slot = vocab.get(&name).copied();
        }
    }
    let skip = model.prefix.as_ref().map_or(0, String::len);
    for (rank, (left_token, right_token)) in merges.iter().enumerate() {
        let left = *vocab.get(left_token).ok_or(Error::InvalidTokenizer)?;
        let right = *vocab.get(right_token).ok_or(Error::InvalidTokenizer)?;
        if right_token.len() < skip {
            return Err(Error::InvalidTokenizer);
        }
        let mut joined = String::with_capacity(left_token.len() + right_token.len() - skip);
        joined.push_str(left_token);
        joined.push_str(&right_token[skip..]);
        let merged = *vocab.get(&joined).ok_or(Error::InvalidTokenizer)?;
        model.merges.insert(
            (u64::from(left) << 32) | u64::from(right),
            Merge {
                rank: u32::try_from(rank).map_err(|_| Error::InvalidTokenizer)?,
                id: merged,
            },
        );
    }
    Ok(model)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parsed(text: &str) -> Value {
        serde_json::from_str(text).expect("test JSON")
    }

    /// Loads a model document and returns the model with its vocab/tokens.
    type Loaded = (Model, HashMap<String, u32>, HashMap<u32, String>);

    fn load_model(model_json: &str) -> Result<Loaded, Error> {
        let doc = parsed(model_json);
        let mut vocab = HashMap::new();
        let mut tokens = HashMap::new();
        let model = load(&doc, &mut vocab, &mut tokens)?;
        Ok((model, vocab, tokens))
    }

    fn ids(model: &Model, vocab: &HashMap<String, u32>, word: &str) -> Result<Vec<u32>, Error> {
        let mut out = Vec::new();
        model.tokenize(vocab, word, &mut out)?;
        Ok(out)
    }

    /// Upstream `tokenizer_test.zig:12` model half: the byte-level BPE with
    /// merges from that walk's tokenizer.json (added tokens and
    /// normalizer/pre-tokenizer/decoder stay with the crate-backed engine).
    #[test]
    fn byte_level_bpe_with_merges_tokenizes_each_word() {
        let json = r###"{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false,"ignore_merges":false,
            "vocab":{"a":0,"b":1,"Ġ":2,"ab":3,"Ġa":4,"Ġab":5,"c":6},"merges":[["Ġ","a"],"a b","Ġa b"]}"###;
        let (model, vocab, tokens) = load_model(json).expect("loads");
        assert_eq!(model.kind, Kind::Bpe);
        assert_eq!(model.prefix, None);
        assert_eq!(model.suffix, None);
        assert_eq!(model.size, 7);
        assert_eq!(tokens.get(&5).map(String::as_str), Some("Ġab"));
        assert_eq!(ids(&model, &vocab, "ab").unwrap(), vec![3]);
        assert_eq!(ids(&model, &vocab, "Ġab").unwrap(), vec![5]);
        assert_eq!(ids(&model, &vocab, "c").unwrap(), vec![6]);
        assert_eq!(ids(&model, &vocab, "abc").unwrap(), vec![3, 6]);
        assert!(ids(&model, &vocab, "").unwrap().is_empty());
    }

    /// Upstream `tokenizer_test.zig:229` model half: sentencepiece-style BPE
    /// with byte fallback. Words mirror the pieces the tokenizer's
    /// normalizer/pre-tokenizer feed it ("hi", "▁h", and the UTF-8 bytes of
    /// "é" with no vocabulary entry).
    #[test]
    fn sentencepiece_style_bpe_with_byte_fallback() {
        let json = r###"{"type":"BPE","unk_token":"<unk>","fuse_unk":true,"byte_fallback":true,
            "vocab":{"<unk>":0,"<0xC3>":1,"<0xA9>":2,"h":3,"i":4,"▁":5,"hi":6,"▁h":7},"merges":["h i","▁ h"]}"###;
        let (model, vocab, _) = load_model(json).expect("loads");
        assert_eq!(model.byte_ids[0xC3], Some(1));
        assert_eq!(model.byte_ids[0xA9], Some(2));
        assert_eq!(model.byte_ids[0], None);
        assert_eq!(model.unk_token.as_deref(), Some("<unk>"));
        assert_eq!(ids(&model, &vocab, "hi").unwrap(), vec![6]);
        assert_eq!(ids(&model, &vocab, "▁h").unwrap(), vec![7]);
        assert_eq!(ids(&model, &vocab, "h\u{e9}").unwrap(), vec![3, 1, 2]);
    }

    /// Port-added: byte fallback keeps a pending unknown after the byte
    /// tokens, and `fuse_unk` joins adjacent unknown characters.
    #[test]
    fn unk_fusing_and_byte_fallback_order_follow_tokenizers() {
        let json = r###"{"type":"BPE","unk_token":"<unk>","fuse_unk":true,"byte_fallback":true,
            "vocab":{"<unk>":0,"<0xC3>":1,"<0xA9>":2,"a":3},"merges":[]}"###;
        let (model, vocab, _) = load_model(json).expect("loads");
        // "a" is known; U+00E9 falls back to bytes; U+2603 has no byte token, so one fused unk.
        assert_eq!(
            ids(&model, &vocab, "a\u{e9}\u{2603}\u{2603}").unwrap(),
            vec![3, 1, 2, 0]
        );
        let json = r###"{"type":"BPE","unk_token":"<unk>","fuse_unk":false,"byte_fallback":false,
            "vocab":{"<unk>":0,"a":3},"merges":[]}"###;
        let (model, vocab, _) = load_model(json).expect("loads");
        assert_eq!(
            ids(&model, &vocab, "a\u{2603}\u{2603}").unwrap(),
            vec![3, 0, 0]
        );
        // A missing unk token in the vocabulary is UnknownTokenMissing when an unknown is hit.
        let json = r###"{"type":"BPE","unk_token":"<unk>","vocab":{"a":0},"merges":[]}"###;
        let (model, vocab, _) = load_model(json).expect("loads");
        assert_eq!(
            ids(&model, &vocab, "ab").unwrap_err(),
            Error::UnknownTokenMissing
        );
        assert_eq!(ids(&model, &vocab, "a").unwrap(), vec![0]);
    }

    /// Port-added: `ignore_merges` emits a whole-word vocabulary entry before
    /// running BPE, and otherwise falls through to the merge walk. Prefix and
    /// suffix continue subwords and end-of-word suffixes are applied per
    /// upstream's `bpe`.
    #[test]
    fn ignore_merges_prefix_and_suffix_paths() {
        let json = r###"{"type":"BPE","ignore_merges":true,"continuing_subword_prefix":"##","end_of_word_suffix":"</w>",
            "vocab":{"a":0,"b":1,"ab":2,"##a":3,"##b":4,"##ab":5,"a</w>":6,"##b</w>":7,"d</w>":8},"merges":[]}"###;
        let (model, vocab, _) = load_model(json).expect("loads");
        // Whole word "ab" is taken before BPE.
        assert_eq!(ids(&model, &vocab, "ab").unwrap(), vec![2]);
        // "d" is not a whole-word entry, so the end-of-word suffix applies: "d</w>".
        assert_eq!(ids(&model, &vocab, "d").unwrap(), vec![8]);
        // "aa": first char "a", last char prefixed and suffixed "##a</w>" (absent, skipped).
        assert_eq!(ids(&model, &vocab, "aa").unwrap(), vec![0]);
        // "aab" under BPE (not a whole word): "a", "##a" then "##b</w>".
        assert_eq!(ids(&model, &vocab, "aab").unwrap(), vec![0, 3, 7]);
        let json = r###"{"type":"BPE","continuing_subword_prefix":"##","end_of_word_suffix":"</w>",
            "vocab":{"a":0,"##a":3,"##b</w>":7},"merges":[]}"###;
        let (model, vocab, _) = load_model(json).expect("loads");
        assert_eq!(ids(&model, &vocab, "aab").unwrap(), vec![0, 3, 7]);
    }

    /// Port-added: WordPiece greedy longest-match, continuation prefix,
    /// max-input-chars refusal and whole-word unknown rollback.
    #[test]
    fn wordpiece_defaults_and_longest_match() {
        let json =
            r###"{"type":"WordPiece","vocab":{"[UNK]":0,"he":1,"##llo":2,"hello":3,"##o":4}}"###;
        let (model, vocab, _) = load_model(json).expect("loads");
        assert_eq!(model.prefix.as_deref(), Some("##"));
        assert_eq!(model.unk_token.as_deref(), Some("[UNK]"));
        // Whole-word vocabulary entry wins before the greedy pieces.
        assert_eq!(ids(&model, &vocab, "hello").unwrap(), vec![3]);
        let json = r###"{"type":"WordPiece","vocab":{"[UNK]":0,"he":1,"##llo":2,"##o":4}}"###;
        let (model, vocab, _) = load_model(json).expect("loads");
        // "he" + "##llo" + "##o": longest match at each position.
        assert_eq!(ids(&model, &vocab, "helloo").unwrap(), vec![1, 2, 4]);
        // A tail with no match rolls the whole word back to a single unk.
        assert_eq!(ids(&model, &vocab, "hellox").unwrap(), vec![0]);
        // Over max_input_chars_per_word is unk without trying pieces.
        let json =
            r###"{"type":"WordPiece","max_input_chars_per_word":3,"vocab":{"[UNK]":0,"he":1}}"###;
        let (model, vocab, _) = load_model(json).expect("loads");
        assert_eq!(ids(&model, &vocab, "hell").unwrap(), vec![0]);
        assert_eq!(ids(&model, &vocab, "he").unwrap(), vec![1]);
    }

    /// Port-added: WordLevel looks up the whole word and falls back to its
    /// default `<unk>` token.
    #[test]
    fn wordlevel_whole_word_and_default_unk() {
        let json = r###"{"type":"WordLevel","vocab":{"?":0,"hello":1}}"###;
        let (model, vocab, _) = load_model(json).expect("loads");
        assert_eq!(model.unk_token.as_deref(), Some("<unk>"));
        // Default <unk> is not in this vocab, so an unknown word refuses.
        assert_eq!(
            ids(&model, &vocab, "world").unwrap_err(),
            Error::UnknownTokenMissing
        );
        let json = r###"{"type":"WordLevel","unk_token":"?","vocab":{"?":0,"hello":1}}"###;
        let (model, vocab, _) = load_model(json).expect("loads");
        assert_eq!(ids(&model, &vocab, "hello").unwrap(), vec![1]);
        assert_eq!(ids(&model, &vocab, "world").unwrap(), vec![0]);
    }

    /// Port-added: added tokens outside the model vocabulary are hidden from
    /// `Model::id` when the same spelling is listed as added-only, matching
    /// `model.zig:36`.
    #[test]
    fn added_only_ids_are_invisible_to_the_model() {
        let json = r###"{"type":"WordLevel","unk_token":"<unk>","vocab":{"<unk>":0,"a":1}}"###;
        let (mut model, mut vocab, _) = load_model(json).expect("loads");
        // An added token past the model's own vocabulary is hidden once listed added-only.
        vocab.insert("added".to_string(), 9);
        assert_eq!(model.id(&vocab, "added"), Some(9));
        model.added_only.insert("added".to_string());
        assert_eq!(model.id(&vocab, "added"), None);
        // An id inside the model's vocabulary stays visible regardless.
        model.added_only.insert("a".to_string());
        assert_eq!(model.id(&vocab, "a"), Some(1));
        assert_eq!(vocab.len(), 3);
        assert_eq!(model.size, 2);
    }

    /// Port-added: the loader's documented refusals and defaults, mirroring
    /// `model.zig:186-296` and the id-limit guards of `tokenizer_test.zig:521`
    /// and `:525`.
    #[test]
    fn load_refusals_and_defaults_match_upstream() {
        // Not an object / missing or unknown type.
        assert_eq!(load_model("[]").unwrap_err(), Error::InvalidTokenizer);
        assert_eq!(load_model("{}").unwrap_err(), Error::UnsupportedModel);
        assert_eq!(
            load_model(r###"{"type":"Unigram"}"###).unwrap_err(),
            Error::UnsupportedModel
        );
        // BPE without a continuing prefix keeps prefix None and unk None.
        let (model, _, _) =
            load_model(r###"{"type":"BPE","vocab":{"a":0},"merges":[]}"###).unwrap();
        assert_eq!(model.prefix, None);
        assert_eq!(model.unk_token, None);
        // BPE empty prefix/suffix become None.
        let json = r###"{"type":"BPE","continuing_subword_prefix":"","end_of_word_suffix":"","vocab":{"a":0},"merges":[]}"###;
        let (model, _, _) = load_model(json).unwrap();
        assert_eq!(model.prefix, None);
        assert_eq!(model.suffix, None);
        // WordPiece defaults survive explicit nulls? Upstream treats explicit null as "have", so unk becomes None.
        let json = r###"{"type":"WordPiece","unk_token":null,"continuing_subword_prefix":null,"vocab":{"a":0}}"###;
        let (model, _, _) = load_model(json).unwrap();
        assert_eq!(model.unk_token, None);
        assert_eq!(model.prefix, None);
        // Vocab not an object is UnsupportedModel; bad id forms are InvalidTokenizer.
        assert_eq!(
            load_model(r###"{"type":"BPE","vocab":[],"merges":[]}"###).unwrap_err(),
            Error::UnsupportedModel
        );
        assert_eq!(
            load_model(r###"{"type":"BPE","vocab":{"a":-1},"merges":[]}"###).unwrap_err(),
            Error::InvalidTokenizer
        );
        assert_eq!(
            load_model(r###"{"type":"BPE","vocab":{"a":1.5},"merges":[]}"###).unwrap_err(),
            Error::InvalidTokenizer
        );
        for bad in [u64::from(u32::MAX), u64::from(u32::MAX) - 1, 1 << 24] {
            let json = format!(r###"{{"type":"BPE","vocab":{{"a":0,"b":{bad}}},"merges":[]}}"###);
            assert_eq!(
                load_model(&json).unwrap_err(),
                Error::InvalidTokenizer,
                "id {bad}"
            );
        }
        // max_id itself is accepted.
        let json = format!(r###"{{"type":"BPE","vocab":{{"a":0,"b":{MAX_ID}}},"merges":[]}}"###);
        let (_, vocab, _) = load_model(&json).unwrap();
        assert_eq!(vocab.get("b"), Some(&MAX_ID));
        // Merges: #version lines skipped; malformed strings/arrays refused.
        let json =
            r###"{"type":"BPE","vocab":{"a":0,"b":1,"ab":2},"merges":["#version: 0.2","a b"]}"###;
        let (model, _, _) = load_model(json).unwrap();
        assert_eq!(model.merges.len(), 1);
        for bad in [
            r###"{"type":"BPE","vocab":{"a":0},"merges":["a"]}"###,
            r###"{"type":"BPE","vocab":{"a":0,"b":1},"merges":["a b c"]}"###,
            r###"{"type":"BPE","vocab":{"a":0,"b":1},"merges":[["a"]]}"###,
            r###"{"type":"BPE","vocab":{"a":0,"b":1},"merges":[["a",null]]}"###,
            r###"{"type":"BPE","vocab":{"a":0,"b":1},"merges":["a z"]}"###,
            r###"{"type":"BPE","vocab":{"a":0,"b":1},"merges":["a b"]}"###,
            r###"{"type":"BPE","vocab":{"a":0,"b":1},"merges":{}}"###,
        ] {
            assert_eq!(
                load_model(bad).unwrap_err(),
                Error::InvalidTokenizer,
                "{bad}"
            );
        }
        // Prefix skip in merge joining: "##a ##b" joins "##a" + "b" = "##ab".
        let json = r###"{"type":"BPE","continuing_subword_prefix":"##","vocab":{"##a":0,"##b":1,"##ab":2},"merges":["##a ##b"]}"###;
        let (model, _, _) = load_model(json).unwrap();
        assert_eq!(model.merges.len(), 1);
        // Too-short right merge token for the skip is refused.
        let json = r###"{"type":"BPE","continuing_subword_prefix":"##","vocab":{"a":0,"b":1,"ab":2},"merges":["a b"]}"###;
        assert_eq!(load_model(json).unwrap_err(), Error::InvalidTokenizer);
        // Dropout: null and zero/negative accepted; positive refused; other types invalid.
        for ok in [
            r###"{"type":"BPE","dropout":null,"vocab":{"a":0},"merges":[]}"###,
            r###"{"type":"BPE","dropout":0,"vocab":{"a":0},"merges":[]}"###,
        ] {
            assert!(load_model(ok).is_ok());
        }
        assert_eq!(
            load_model(r###"{"type":"BPE","dropout":0.1,"vocab":{"a":0},"merges":[]}"###)
                .unwrap_err(),
            Error::UnsupportedModel
        );
        assert_eq!(
            load_model(r###"{"type":"BPE","dropout":"x","vocab":{"a":0},"merges":[]}"###)
                .unwrap_err(),
            Error::InvalidTokenizer
        );
        // Bad flag/count types are InvalidTokenizer; unknown keys are skipped.
        assert_eq!(
            load_model(r###"{"type":"BPE","fuse_unk":1,"vocab":{"a":0},"merges":[]}"###)
                .unwrap_err(),
            Error::InvalidTokenizer
        );
        assert_eq!(
            load_model(
                r###"{"type":"BPE","max_input_chars_per_word":"x","vocab":{"a":0},"merges":[]}"###
            )
            .unwrap_err(),
            Error::InvalidTokenizer
        );
        let json = r###"{"type":"BPE","unknown":{"nested":[1,2,{"x":null}]},"vocab":{"a":0},"merges":[]}"###;
        assert!(load_model(json).is_ok());
        // Non-BPE models ignore the BPE-only byte fallback table even if set.
        let json = r###"{"type":"WordLevel","byte_fallback":true,"vocab":{"a":0}}"###;
        let (model, _, _) = load_model(json).unwrap();
        assert_eq!(model.byte_ids[0], None);
    }
}
