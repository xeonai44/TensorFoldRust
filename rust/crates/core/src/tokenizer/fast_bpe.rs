//! Fast single-thread ByteLevel-BPE encoder with reusable scratch, short-word
//! merges and piece cache.
//!
//! Port of `zig/src/core/tokenizer/fast_bpe.zig` (319 lines), the host helper
//! slice a tokenizer takes when its model is plain BPE with ByteLevel
//! pre-tokenization and a verified `fast_split` regex. Per ADR-003 the Rust
//! production encode path stays on the `tokenizers` crate; this module is an
//! unwired host helper, matching the Zig engine's fast path bit-for-bit.
//!
//! Adaptations (labelled where used):
//! - `BpeModel` is an explicit host model (vocab map + merges map +
//!   `ignore_merges`) instead of Zig's `*const models.Model` + vocab pointer.
//!   Added-only vocabulary entries are invisible to the model upstream, so
//!   callers only insert model-vocabulary tokens.
//! - `FastPath::detect` takes the already-qualified `fast_split::Kind`; the Zig
//!   `steps.Normalizer`/`PreTokenizer` sequence checks have no Rust host model
//!   parser to call yet, so callers pass `None` for unverified splits.
//! - Fallible allocations (`Allocator.Error`) become plain `Vec` growth; safe
//!   Rust has no allocator-failure channel. The upstream FailingAllocator leak
//!   sweep (`fast_bpe_test.zig:332`) is therefore not mirrored.
//! - `overrideSplit` (`fast_bpe_test.zig:251`) has no host split-override
//!   surface in this slice; `FastPath::detect` returning `None` for an
//!   unverified split is covered instead.
//! - The arena serialization walk (`fast_bpe_test.zig:286`) adapts to
//!   large-input bit-for-bit equality: Rust's global allocator is thread-safe
//!   and the test cannot observe allocator collisions without production
//!   `unsafe`, so there is no `ConcurrencyDetectingAllocator` analogue.
//! - Cache lookups re-check source and destination bounds before copying, so
//!   an externally reused `Scratch` across different buffers degrades to a
//!   cache miss instead of indexing out of bounds.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

use super::fast_split;
use crate::wyhash::Wyhash;

pub const CACHE_SLOTS: usize = 512;
pub const SMALL_BPE_LIMIT: usize = 24;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Symbol {
    pub id: u32,
    pub prev: i32,
    pub next: i32,
    pub alive: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Candidate {
    pub rank: u32,
    pub pos: u32,
    pub id: u32,
}

/// Priority order: lowest rank first, then earliest position
/// (`fast_bpe.zig:14  fn order`). `BinaryHeap` is a max-heap, so the
/// comparison is reversed.
impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .rank
            .cmp(&self.rank)
            .then_with(|| other.pos.cmp(&self.pos))
    }
}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// One GPT-2 byte-alphabet character's UTF-8 encoding; always 1 or 2 bytes
/// (`fast_bpe.zig:19  const ByteUtf8`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ByteUtf8 {
    pub bytes: [u8; 2],
    pub len: u8,
}

const fn build_byte_chars() -> [u32; 256] {
    // GPT-2's byte-to-character alphabet: printable Latin-1 maps to itself,
    // the other 68 bytes to U+0100 onwards (`steps.zig:209  byte_chars`).
    let mut table = [0u32; 256];
    let mut next: u32 = 256;
    let mut b = 0usize;
    while b < 256 {
        let printable =
            (b >= b'!' as usize && b <= b'~' as usize) || (b >= 0xA1 && b <= 0xAC) || b >= 0xAE;
        if printable {
            table[b] = b as u32;
        } else {
            table[b] = next;
            next += 1;
        }
        b += 1;
    }
    table
}

/// GPT-2 byte-level alphabet codepoints, indexed by byte
/// (`steps.zig:209  pub const byte_chars`).
#[allow(
    non_upper_case_globals,
    reason = "mirrors upstream fast_bpe.zig table name"
)]
pub const byte_chars: [u32; 256] = build_byte_chars();

const fn build_byte_utf8() -> [ByteUtf8; 256] {
    let mut table = [ByteUtf8 {
        bytes: [0, 0],
        len: 0,
    }; 256];
    let mut b = 0usize;
    while b < 256 {
        let cp = byte_chars[b];
        if cp < 0x80 {
            table[b] = ByteUtf8 {
                bytes: [cp as u8, 0],
                len: 1,
            };
        } else {
            // All remaining alphabet codepoints are <= 0x143: two-byte UTF-8.
            table[b] = ByteUtf8 {
                bytes: [0xC0 | ((cp >> 6) as u8), 0x80 | ((cp & 0x3F) as u8)],
                len: 2,
            };
        }
        b += 1;
    }
    table
}

/// UTF-8 bytes of each byte-level alphabet character
/// (`fast_bpe.zig:21  const byte_utf8`).
#[allow(
    non_upper_case_globals,
    reason = "mirrors upstream fast_bpe.zig table name"
)]
pub const byte_utf8: [ByteUtf8; 256] = build_byte_utf8();

/// A BPE merge: its rank (list position) and resulting vocabulary id
/// (`model.zig  const Merge`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Merge {
    pub rank: u32,
    pub id: u32,
}

/// Explicit host BPE model: vocabulary, ordered merge ranks and
/// `ignore_merges` (`fast_bpe.zig:111  pairMerge` and `model.id`).
#[derive(Clone, Debug, Default)]
pub struct BpeModel {
    pub ignore_merges: bool,
    vocab: HashMap<String, u32>,
    merges: HashMap<u64, Merge>,
}

impl BpeModel {
    /// Builds a model from a token vocabulary and ordered `(left, right)`
    /// merge token pairs. A merge's rank is its index in the list; merges
    /// whose inputs or concatenation are absent from `vocab` are ignored the
    /// way tokenizers' BPE loader ignores them.
    pub fn from_parts(
        vocab: impl IntoIterator<Item = (String, u32)>,
        merges: impl IntoIterator<Item = (String, String)>,
        ignore_merges: bool,
    ) -> BpeModel {
        let mut model = BpeModel {
            ignore_merges,
            vocab: HashMap::new(),
            merges: HashMap::new(),
        };
        for (token, id) in vocab {
            model.insert_vocab(token, id);
        }
        for (rank, (left, right)) in merges.into_iter().enumerate() {
            let joined = format!("{left}{right}");
            let ids = match (
                model.vocab.get(&left).copied(),
                model.vocab.get(&right).copied(),
                model.vocab.get(&joined).copied(),
            ) {
                (Some(l), Some(r), Some(id)) => Some((l, r, id)),
                _ => None,
            };
            if let Some((l, r, id)) = ids {
                model.insert_merge(l, r, id, rank as u32);
            }
        }
        model
    }

    /// Inserts one model-vocabulary token.
    pub fn insert_vocab(&mut self, token: impl Into<String>, id: u32) {
        self.vocab.insert(token.into(), id);
    }

    /// Inserts one merge keyed by its left/right token ids.
    pub fn insert_merge(&mut self, left: u32, right: u32, id: u32, rank: u32) {
        self.merges
            .insert(pair_key(left, right), Merge { rank, id });
    }

    /// Model-vocabulary id of raw token bytes
    /// (`fast_bpe.zig:112  model.id(vocab, s)`).
    #[must_use]
    pub fn id(&self, bytes: &[u8]) -> Option<u32> {
        let token = std::str::from_utf8(bytes).ok()?;
        self.vocab.get(token).copied()
    }

    /// Merge for the adjacent symbol ids (`fast_bpe.zig:111  pairMerge`).
    #[must_use]
    pub fn merge(&self, left: u32, right: u32) -> Option<Merge> {
        self.merges.get(&pair_key(left, right)).copied()
    }
}

fn pair_key(left: u32, right: u32) -> u64 {
    (u64::from(left) << 32) | u64::from(right)
}

/// Precomputed ByteLevel fast-path state for a tokenizer with a verified fast
/// regex split (`fast_bpe.zig:34  pub const FastPath`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FastPath {
    pub split: fast_split::Kind,
    pub byte_ids: [u32; 256],
}

impl FastPath {
    /// Detects whether the split and model qualify for the fused ByteLevel BPE
    /// fast path (`fast_bpe.zig:40  pub fn detect`).
    ///
    /// The caller has already checked the model kind/prefix/suffix,
    /// normalizer and pre-tokenizer sequence; `split` is `Some(kind)` only
    /// when `fast_split::detect` verified the Split regex. Every one of the
    /// 256 byte-level alphabet tokens must exist in the model vocabulary.
    #[must_use]
    pub fn detect(model: &BpeModel, split: Option<fast_split::Kind>) -> Option<FastPath> {
        let split = split?;
        let mut byte_ids = [0u32; 256];
        for b in 0..256usize {
            let u = byte_utf8[b];
            let len = usize::from(u.len);
            byte_ids[b] = model.id(&u.bytes[..len])?;
        }
        Some(FastPath { split, byte_ids })
    }
}

/// One direct-mapped piece-cache entry (`fast_bpe.zig:63  const CacheSlot`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheSlot {
    pub hash: u64,
    pub src_start: u32,
    pub src_len: u32,
    pub out_start: u32,
    pub out_len: u16,
}

/// Per-thread reusable buffers and piece cache; avoids per-word allocations
/// on normal pieces (`fast_bpe.zig:72  pub const Scratch`). Rust's `Drop`
/// releases the vectors, replacing `deinit`.
pub struct Scratch {
    pub bl_buf: [u8; 512],
    pub bl_heap: Vec<u8>,
    pub symbols: Vec<Symbol>,
    pub queue: BinaryHeap<Candidate>,
    pub cache: [CacheSlot; CACHE_SLOTS],
}

impl Default for Scratch {
    fn default() -> Self {
        Scratch {
            bl_buf: [0; 512],
            bl_heap: Vec::new(),
            symbols: Vec::new(),
            queue: BinaryHeap::new(),
            cache: [CacheSlot::default(); CACHE_SLOTS],
        }
    }
}

impl Scratch {
    #[must_use]
    pub fn new() -> Scratch {
        Scratch::default()
    }

    /// Clears every piece-cache slot (`fast_bpe.zig:85  pub fn resetCache`).
    pub fn reset_cache(&mut self) {
        self.cache = [CacheSlot::default(); CACHE_SLOTS];
    }
}

/// Byte-level encodes `piece` into scratch buffers (`fast_bpe.zig:90
/// byteLevelEncode`). Uses the inline 512-byte buffer when `piece.len * 2`
/// fits, otherwise the reusable heap buffer.
fn byte_level_encode<'a>(s: &'a mut Scratch, piece: &[u8]) -> &'a [u8] {
    if piece.len() * 2 <= s.bl_buf.len() {
        let mut n = 0usize;
        for &b in piece {
            let u = byte_utf8[usize::from(b)];
            s.bl_buf[n] = u.bytes[0];
            if u.len == 2 {
                s.bl_buf[n + 1] = u.bytes[1];
            }
            n += usize::from(u.len);
        }
        &s.bl_buf[..n]
    } else {
        s.bl_heap.clear();
        s.bl_heap.reserve(piece.len() * 2);
        for &b in piece {
            let u = byte_utf8[usize::from(b)];
            s.bl_heap.push(u.bytes[0]);
            if u.len == 2 {
                s.bl_heap.push(u.bytes[1]);
            }
        }
        &s.bl_heap
    }
}

/// Linear short-word BPE (`fast_bpe.zig:115  fn bpeSmall`).
fn bpe_small(model: &BpeModel, syms: &mut [Symbol], out: &mut Vec<u32>) {
    loop {
        let mut best_rank = u32::MAX;
        let mut best_id = 0u32;
        let mut best_left = 0usize;
        let mut best_right = 0usize;
        let mut i: i32 = 0;
        while i >= 0 {
            let li = i as usize;
            let ni = syms[li].next;
            if ni < 0 {
                break;
            }
            let ri = ni as usize;
            if let Some(hit) = model.merge(syms[li].id, syms[ri].id)
                && hit.rank < best_rank
            {
                best_rank = hit.rank;
                best_id = hit.id;
                best_left = li;
                best_right = ri;
            }
            i = ni;
        }
        if best_rank == u32::MAX {
            break;
        }
        syms[best_left].id = best_id;
        let right_next = syms[best_right].next;
        syms[best_left].next = right_next;
        syms[best_right].alive = false;
        if right_next >= 0 {
            syms[right_next as usize].prev = best_left as i32;
        }
    }
    let mut i: i32 = 0;
    while i >= 0 {
        let idx = i as usize;
        out.push(syms[idx].id);
        i = syms[idx].next;
    }
}

/// Heap-driven BPE for longer words (`fast_bpe.zig:151  fn bpeHeap`).
fn bpe_heap(
    model: &BpeModel,
    queue: &mut BinaryHeap<Candidate>,
    syms: &mut [Symbol],
    out: &mut Vec<u32>,
) {
    queue.clear();
    if syms.len() >= 2 {
        for k in 0..syms.len() - 1 {
            if let Some(hit) = model.merge(syms[k].id, syms[k + 1].id) {
                queue.push(Candidate {
                    rank: hit.rank,
                    pos: k as u32,
                    id: hit.id,
                });
            }
        }
    }
    while let Some(top) = queue.pop() {
        let pos = top.pos as usize;
        let sym = syms[pos];
        if !sym.alive || sym.next < 0 {
            continue;
        }
        let right = sym.next as usize;
        let Some(current) = model.merge(sym.id, syms[right].id) else {
            continue;
        };
        if current.id != top.id {
            continue;
        }
        syms[pos].id = top.id;
        let right_next = syms[right].next;
        syms[pos].next = right_next;
        syms[right].alive = false;
        if right_next >= 0 {
            syms[right_next as usize].prev = top.pos as i32;
        }
        let prev = syms[pos].prev;
        let next = syms[pos].next;
        if prev >= 0 {
            let pi = prev as usize;
            if let Some(hit) = model.merge(syms[pi].id, syms[pos].id) {
                queue.push(Candidate {
                    rank: hit.rank,
                    pos: pi as u32,
                    id: hit.id,
                });
            }
        }
        if next >= 0 {
            let ni = next as usize;
            if let Some(hit) = model.merge(syms[pos].id, syms[ni].id) {
                queue.push(Candidate {
                    rank: hit.rank,
                    pos: top.pos,
                    id: hit.id,
                });
            }
        }
    }
    for sym in syms {
        if sym.alive {
            out.push(sym.id);
        }
    }
}

/// Encodes one regex-split `span` from `text`, checking the local
/// direct-mapped piece cache first (`fast_bpe.zig:176  pub fn encodePiece`).
pub fn encode_piece(
    fast: &FastPath,
    model: &BpeModel,
    s: &mut Scratch,
    text: &[u8],
    span: [usize; 2],
    out: &mut Vec<u32>,
) {
    let piece = &text[span[0]..span[1]];
    if piece.is_empty() {
        return;
    }
    if piece.len() == 1 {
        out.push(fast.byte_ids[usize::from(piece[0])]);
        return;
    }

    let can_cache =
        piece.len() <= 64 && u32::try_from(text.len()).is_ok() && u32::try_from(out.len()).is_ok();
    let mut h: u64 = 0;
    if can_cache {
        h = Wyhash::hash(0, piece) | 1;
        let index = (h & (CACHE_SLOTS as u64 - 1)) as usize;
        let slot = s.cache[index];
        if slot.hash == h && slot.src_len as usize == piece.len() {
            let src_start = slot.src_start as usize;
            let src_end = src_start + slot.src_len as usize;
            let out_start = slot.out_start as usize;
            let out_end = out_start + usize::from(slot.out_len);
            // Bounds-checked adaptation: stale slots from a reused scratch
            // across different buffers miss instead of indexing out of bounds.
            if text.get(src_start..src_end) == Some(piece) && out_end <= out.len() {
                out.extend_from_within(out_start..out_end);
                return;
            }
        }
    }

    let out_before = out.len();
    if model.ignore_merges {
        let whole = {
            let bl = byte_level_encode(s, piece);
            model.id(bl)
        };
        if let Some(whole) = whole {
            out.push(whole);
            if can_cache {
                let index = (h & (CACHE_SLOTS as u64 - 1)) as usize;
                s.cache[index] = CacheSlot {
                    hash: h,
                    src_start: span[0] as u32,
                    src_len: piece.len() as u32,
                    out_start: out_before as u32,
                    out_len: 1,
                };
            }
            return;
        }
    }

    s.symbols.clear();
    s.symbols.reserve(piece.len());
    for (k, &b) in piece.iter().enumerate() {
        s.symbols.push(Symbol {
            id: fast.byte_ids[usize::from(b)],
            prev: k as i32 - 1,
            next: if k + 1 < piece.len() {
                (k + 1) as i32
            } else {
                -1
            },
            alive: true,
        });
    }
    if s.symbols.len() <= SMALL_BPE_LIMIT {
        bpe_small(model, &mut s.symbols, out);
    } else {
        bpe_heap(model, &mut s.queue, &mut s.symbols, out);
    }
    if can_cache {
        let produced = out.len() - out_before;
        if produced <= usize::from(u16::MAX) {
            let index = (h & (CACHE_SLOTS as u64 - 1)) as usize;
            s.cache[index] = CacheSlot {
                hash: h,
                src_start: span[0] as u32,
                src_len: piece.len() as u32,
                out_start: out_before as u32,
                out_len: produced as u16,
            };
        }
    }
}

/// Scans and encodes a raw `text` slice sequentially with one reusable
/// `Scratch` (`fast_bpe.zig:253  pub fn encodeSlice`).
pub fn encode_slice(fast: &FastPath, model: &BpeModel, text: &[u8], out: &mut Vec<u32>) {
    let mut s = Scratch::new();
    out.reserve(text.len() / 3 + 16);
    let mut pos = 0usize;
    while let Some(span) = fast_split::next(fast.split, text, &mut pos) {
        encode_piece(fast, model, &mut s, text, span, out);
    }
}

/// Encodes pre-computed regex `spans` inside `text` sequentially with one
/// reusable `Scratch` (`fast_bpe.zig:271  pub fn encodeSpans`).
pub fn encode_spans(
    fast: &FastPath,
    model: &BpeModel,
    text: &[u8],
    spans: &[[usize; 2]],
    out: &mut Vec<u32>,
) {
    let mut s = Scratch::new();
    s.reset_cache();
    out.reserve(spans.len() + 16);
    for &span in spans {
        encode_piece(fast, model, &mut s, text, span, out);
    }
}

/// Contiguous slice of an added-token split pass (`id != null` emits a
/// literal token id) (`fast_bpe.zig:290  pub const Segment`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Segment {
    pub start: usize,
    pub end: usize,
    pub id: Option<u32>,
}

/// Encodes already-split added/text `segs` sequentially while sharing
/// `Scratch` across text runs (`fast_bpe.zig:293  pub fn encodeSegmentsSerial`).
pub fn encode_segments_serial(
    fast: &FastPath,
    model: &BpeModel,
    text: &[u8],
    segs: &[Segment],
    out: &mut Vec<u32>,
) {
    let mut s = Scratch::new();
    let total: usize = segs
        .iter()
        .map(|seg| {
            if seg.id.is_some() {
                3
            } else {
                seg.end - seg.start
            }
        })
        .sum();
    out.reserve(total / 3 + segs.len() + 16);
    for seg in segs {
        if let Some(id) = seg.id {
            out.push(id);
            continue;
        }
        if seg.end == seg.start {
            continue;
        }
        let slice = &text[seg.start..seg.end];
        let mut pos = 0usize;
        while let Some(sp) = fast_split::next(fast.split, slice, &mut pos) {
            encode_piece(
                fast,
                model,
                &mut s,
                text,
                [seg.start + sp[0], seg.start + sp[1]],
                out,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::fast_bpe_parallel::{self, Config};
    use crate::tokenizer::fast_split::{self, Kind};
    use serde_json::{Value, json};

    const WORDS: &[&str] = &[
        "th",
        "the",
        "\u{0120}the",
        "in",
        "ing",
        "er",
        "re",
        "he",
        "ll",
        "llo",
        "hello",
        "\u{0120}hello",
        "\u{0120}a",
        "ab",
        "abc",
        "\u{0120}abc",
        "12",
        "123",
        "fn",
        "\u{0120}fn",
        "pu",
        "pub",
        "\u{0120}pub",
        "ur",
        "urn",
        "ret",
        "return",
        "\u{0120}return",
    ];

    const MERGES: &[(&str, &str)] = &[
        ("t", "h"),
        ("th", "e"),
        ("\u{0120}", "the"),
        ("i", "n"),
        ("in", "g"),
        ("e", "r"),
        ("r", "e"),
        ("h", "e"),
        ("l", "l"),
        ("ll", "o"),
        ("he", "llo"),
        ("\u{0120}", "hello"),
        ("\u{0120}", "a"),
        ("a", "b"),
        ("ab", "c"),
        ("\u{0120}", "abc"),
        ("1", "2"),
        ("12", "3"),
        ("f", "n"),
        ("\u{0120}", "fn"),
        ("p", "u"),
        ("pu", "b"),
        ("\u{0120}", "pub"),
        ("u", "r"),
        ("ur", "n"),
        ("re", "t"),
        ("ret", "urn"),
        ("\u{0120}", "return"),
    ];

    /// Port of `buildO200kTokenizerJson` (`fast_bpe_test.zig:10`): the 95
    /// printable ASCII bytes, the other 161 byte-level alphabet characters,
    /// the shared merge words and two added chat markers.
    fn build_o200k_tokenizer_json() -> String {
        let mut vocab = serde_json::Map::new();
        let mut id: u32 = 0;
        for b in 0x20u8..=0x7E {
            let c = char::from_u32(byte_chars[usize::from(b)]).unwrap();
            vocab.insert(c.to_string(), Value::from(id));
            id += 1;
        }
        for (b, cp) in byte_chars.iter().enumerate() {
            if (0x20..=0x7E).contains(&b) {
                continue;
            }
            let c = char::from_u32(*cp).unwrap();
            vocab.insert(c.to_string(), Value::from(id));
            id += 1;
        }
        for word in WORDS {
            vocab.insert((*word).to_string(), Value::from(id));
            id += 1;
        }
        let sys_id = id;
        let end_id = id + 1;
        let merges: Vec<Value> = MERGES
            .iter()
            .map(|(left, right)| json!([left, right]))
            .collect();
        let value = json!({
            "added_tokens": [
                {"id": sys_id, "content": "<|sys|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": end_id, "content": "<|end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {"type": "Split", "pattern": {"Regex": fast_split::O200K_PATTERN}, "behavior": "Isolated", "invert": false},
                    {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}
                ]
            },
            "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": "",
                "end_of_word_suffix": "",
                "fuse_unk": false,
                "byte_fallback": false,
                "ignore_merges": true,
                "vocab": Value::Object(vocab),
                "merges": Value::Array(merges)
            }
        });
        value.to_string()
    }

    fn build_model(json: &str) -> BpeModel {
        let value: Value = serde_json::from_str(json).unwrap();
        let model = &value["model"];
        let ignore_merges = model["ignore_merges"].as_bool().unwrap();
        let vocab = model["vocab"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(token, id)| (token.clone(), id.as_u64().unwrap() as u32));
        let merges = model["merges"].as_array().unwrap().iter().map(|pair| {
            let pair = pair.as_array().unwrap();
            (
                pair[0].as_str().unwrap().to_string(),
                pair[1].as_str().unwrap().to_string(),
            )
        });
        BpeModel::from_parts(vocab, merges, ignore_merges)
    }

    fn added_token_id(json: &str, content: &str) -> u32 {
        let value: Value = serde_json::from_str(json).unwrap();
        value["added_tokens"]
            .as_array()
            .unwrap()
            .iter()
            .find(|token| token["content"] == content)
            .map(|token| token["id"].as_u64().unwrap() as u32)
            .unwrap()
    }

    fn reference_tokenizer(json: &str) -> tokenizers::Tokenizer {
        tokenizers::Tokenizer::from_bytes(json.as_bytes()).unwrap()
    }

    fn without_added_tokens(json: &str) -> String {
        let mut value: Value = serde_json::from_str(json).unwrap();
        value["added_tokens"] = json!([]);
        value.to_string()
    }

    fn reference_encode(tok: &tokenizers::Tokenizer, bytes: &[u8]) -> Vec<u32> {
        let text = String::from_utf8_lossy(bytes);
        tok.encode(text.as_ref(), false).unwrap().get_ids().to_vec()
    }

    /// Port of `splitSegmentsForTest` (`fast_bpe_test.zig:134`).
    fn split_segments(text: &[u8], sys_id: u32, end_id: u32) -> Vec<Segment> {
        let mut segs = Vec::new();
        let mut i = 0usize;
        let mut start = 0usize;
        while i < text.len() {
            if text[i..].starts_with(b"<|sys|>") {
                if i > start {
                    segs.push(Segment {
                        start,
                        end: i,
                        id: None,
                    });
                }
                segs.push(Segment {
                    start: i,
                    end: i + 7,
                    id: Some(sys_id),
                });
                i += 7;
                start = i;
            } else if text[i..].starts_with(b"<|end|>") {
                if i > start {
                    segs.push(Segment {
                        start,
                        end: i,
                        id: None,
                    });
                }
                segs.push(Segment {
                    start: i,
                    end: i + 7,
                    id: Some(end_id),
                });
                i += 7;
                start = i;
            } else {
                i += 1;
            }
        }
        if start < text.len() {
            segs.push(Segment {
                start,
                end: text.len(),
                id: None,
            });
        }
        segs
    }

    /// Port of `splitAddedMasked` for the two unflagged test markers: added
    /// spellings are only searched in text runs outside the request spans.
    fn split_masked_segments(
        text: &[u8],
        spans: &[[usize; 2]],
        sys_id: u32,
        end_id: u32,
    ) -> Vec<Segment> {
        let mut hits: Vec<(usize, usize, u32)> = Vec::new();
        let mut run_start = 0usize;
        for idx in 0..=spans.len() {
            let end = if idx < spans.len() {
                spans[idx][0]
            } else {
                text.len()
            };
            let run = &text[run_start..end];
            let mut at = 0usize;
            while at < run.len() {
                if run[at..].starts_with(b"<|sys|>") {
                    hits.push((run_start + at, run_start + at + 7, sys_id));
                    at += 7;
                } else if run[at..].starts_with(b"<|end|>") {
                    hits.push((run_start + at, run_start + at + 7, end_id));
                    at += 7;
                } else {
                    at += 1;
                }
            }
            if idx < spans.len() {
                run_start = spans[idx][1];
            }
        }
        let mut segs = Vec::new();
        let mut done = 0usize;
        for (start, end, id) in hits {
            if start > done {
                segs.push(Segment {
                    start: done,
                    end: start,
                    id: None,
                });
            }
            segs.push(Segment {
                start,
                end,
                id: Some(id),
            });
            done = end;
        }
        if done < text.len() {
            segs.push(Segment {
                start: done,
                end: text.len(),
                id: None,
            });
        }
        segs
    }

    fn slow_from_segments(
        plain: &tokenizers::Tokenizer,
        text: &[u8],
        segs: &[Segment],
    ) -> Vec<u32> {
        let mut out = Vec::new();
        for seg in segs {
            if let Some(id) = seg.id {
                out.push(id);
            } else if seg.end > seg.start {
                out.extend(reference_encode(plain, &text[seg.start..seg.end]));
            }
        }
        out
    }

    /// Mirrors `fast_bpe_test.zig:157` "fast_bpe matches slow generic path
    /// across encode, encodePlain, encodeMasked and cache-growth": encode,
    /// plain (no added-token matching) and masked request spans all match the
    /// `tokenizers` crate reference over 120 varied lines with cache eviction,
    /// plus a lossy invalid-UTF-8 tail.
    #[test]
    fn fast_bpe_matches_slow_generic_path_across_encode_plain_masked_and_cache_growth() {
        let json = build_o200k_tokenizer_json();
        let model = build_model(&json);
        let fast = FastPath::detect(&model, Some(Kind::O200k)).expect("fast path");
        let slow_tok = reference_tokenizer(&json);
        let plain_tok = reference_tokenizer(&without_added_tokens(&json));
        let sys_id = added_token_id(&json, "<|sys|>");
        let end_id = added_token_id(&json, "<|end|>");

        let mut buf = Vec::new();
        for i in 0..120 {
            buf.extend_from_slice(
                format!("<|sys|>hello world pub fn return const 123456 café 🚀 #{i}<|end|>\n")
                    .as_bytes(),
            );
        }
        buf.extend_from_slice(b"<|sys|>partial\xffutf8<|end|>");
        let lossy = String::from_utf8_lossy(&buf);
        let bytes = lossy.as_bytes();

        let segs = split_segments(bytes, sys_id, end_id);
        let mut got = Vec::new();
        encode_segments_serial(&fast, &model, bytes, &segs, &mut got);
        let want = reference_encode(&slow_tok, bytes);
        assert_eq!(want, got);

        let mut got_plain = Vec::new();
        encode_slice(&fast, &model, bytes, &mut got_plain);
        let want_plain = reference_encode(&plain_tok, bytes);
        assert_eq!(want_plain, got_plain);

        let spans = [[0usize, 7], [15, 25]];
        let masked = &bytes[..80];
        let masked_segs = split_masked_segments(masked, &spans, sys_id, end_id);
        let mut got_masked = Vec::new();
        encode_segments_serial(&fast, &model, masked, &masked_segs, &mut got_masked);
        let want_masked = slow_from_segments(&plain_tok, masked, &masked_segs);
        assert_eq!(want_masked, got_masked);
    }

    /// Mirrors `fast_bpe_test.zig:198` "fast_bpe_parallel chunk, span and
    /// multi-segment paths match serial bit-for-bit" against the reference
    /// tokenizer.
    #[test]
    fn fast_bpe_parallel_chunk_span_and_multi_segment_paths_match_reference_bit_for_bit() {
        let json = build_o200k_tokenizer_json();
        let model = build_model(&json);
        let fast = FastPath::detect(&model, Some(Kind::O200k)).expect("fast path");
        let slow_tok = reference_tokenizer(&json);
        let sys_id = added_token_id(&json, "<|sys|>");
        let end_id = added_token_id(&json, "<|end|>");

        let cfg = Config {
            parallel_min_bytes: 64,
            parallel_max_threads: 4,
        };
        let wide_cfg = Config {
            parallel_min_bytes: 32,
            parallel_max_threads: 64,
        };

        let mut lines = Vec::new();
        for _ in 0..80 {
            lines.extend_from_slice(b"hello world pub fn return const 123456\n");
        }
        let mut got_chunks = Vec::new();
        fast_bpe_parallel::encode_with_config(&fast, &model, &lines, &mut got_chunks, cfg);
        let want_chunks = reference_encode(&slow_tok, &lines);
        assert_eq!(want_chunks, got_chunks);

        let mut got_wide = Vec::new();
        fast_bpe_parallel::encode_with_config(&fast, &model, &lines, &mut got_wide, wide_cfg);
        assert_eq!(want_chunks, got_wide);

        let mut single = Vec::new();
        for _ in 0..400 {
            single.extend_from_slice(b"hello world abc 123 ");
        }
        let mut got_spans = Vec::new();
        fast_bpe_parallel::encode_with_config(&fast, &model, &single, &mut got_spans, cfg);
        let want_spans = reference_encode(&slow_tok, &single);
        assert_eq!(want_spans, got_spans);

        let mut chat = Vec::new();
        for _ in 0..40 {
            chat.extend_from_slice(b"<|sys|>hello world const return<|end|>");
        }
        let segs = split_segments(&chat, sys_id, end_id);
        let mut got_chat = Vec::new();
        fast_bpe_parallel::encode_segments_with_config(
            &fast,
            &model,
            &chat,
            &segs,
            &mut got_chat,
            cfg,
        );
        let want_chat = reference_encode(&slow_tok, &chat);
        assert_eq!(want_chat, got_chat);
    }

    /// Adapts `fast_bpe_test.zig:286` "Tokenizer.encode serializes worker
    /// access on a non-thread-safe arena >= 128 KiB": without production
    /// `unsafe` we cannot install a collision-detecting allocator, so the walk
    /// asserts the large-input threshold exercises the parallel paths and
    /// matches the `tokenizers` reference bit-for-bit on all three shapes.
    #[test]
    fn large_encode_paths_match_reference_serialization_adapted() {
        let json = build_o200k_tokenizer_json();
        let model = build_model(&json);
        let fast = FastPath::detect(&model, Some(Kind::O200k)).expect("fast path");
        let slow_tok = reference_tokenizer(&json);
        let plain_tok = reference_tokenizer(&without_added_tokens(&json));
        let sys_id = added_token_id(&json, "<|sys|>");
        let end_id = added_token_id(&json, "<|end|>");

        let mut lines = Vec::new();
        while lines.len() < 160 * 1024 {
            lines.extend_from_slice(b"hello world pub fn return const 123456\n");
        }
        let mut got_lines = Vec::new();
        fast_bpe_parallel::encode(&fast, &model, &lines, &mut got_lines);
        let want_lines = reference_encode(&slow_tok, &lines);
        assert_eq!(want_lines, got_lines);

        let mut single = Vec::new();
        while single.len() < 160 * 1024 {
            single.extend_from_slice(b"hello world abc 123 ");
        }
        let mut got_single = Vec::new();
        fast_bpe_parallel::encode(&fast, &model, &single, &mut got_single);
        let want_single = reference_encode(&plain_tok, &single);
        assert_eq!(want_single, got_single);

        let mut chat = Vec::new();
        while chat.len() < 160 * 1024 {
            chat.extend_from_slice(b"<|sys|>hello world const return<|end|>");
        }
        let segs = split_segments(&chat, sys_id, end_id);
        let mut got_chat = Vec::new();
        fast_bpe_parallel::encode_segments(&fast, &model, &chat, &segs, &mut got_chat);
        let want_chat = reference_encode(&slow_tok, &chat);
        assert_eq!(want_chat, got_chat);
    }

    /// Port-added: `FastPath::detect` requires a verified split and a complete
    /// byte-level alphabet; this stands in for the unmodeled host
    /// `overrideSplit` availability walk (`fast_bpe_test.zig:251`), which is
    /// skipped because no host split-override surface exists in this slice.
    #[test]
    fn detect_requires_verified_split_and_complete_byte_alphabet() {
        let json = build_o200k_tokenizer_json();
        let model = build_model(&json);
        assert!(FastPath::detect(&model, Some(Kind::O200k)).is_some());
        assert!(FastPath::detect(&model, None).is_none());
        let empty = BpeModel::from_parts(Vec::new(), Vec::new(), true);
        assert!(FastPath::detect(&empty, Some(Kind::O200k)).is_none());
    }

    /// Port-added: the direct-mapped piece cache returns the previously
    /// emitted token ids on a hit and `reset_cache` clears every slot.
    #[test]
    fn piece_cache_hits_on_a_repeated_piece_and_resets() {
        let json = build_o200k_tokenizer_json();
        let model = build_model(&json);
        let fast = FastPath::detect(&model, Some(Kind::O200k)).unwrap();
        let text = b"hello world";
        let mut scratch = Scratch::new();
        let mut out = Vec::new();
        encode_piece(&fast, &model, &mut scratch, text, [0, 5], &mut out);
        let first = out.clone();
        assert!(!first.is_empty());
        encode_piece(&fast, &model, &mut scratch, text, [0, 5], &mut out);
        assert_eq!(out.len(), first.len() * 2);
        assert_eq!(&out[..first.len()], first.as_slice());
        assert_eq!(&out[first.len()..], first.as_slice());
        assert!(scratch.cache.iter().any(|slot| slot.hash != 0));
        scratch.reset_cache();
        assert!(
            scratch
                .cache
                .iter()
                .all(|slot| *slot == CacheSlot::default())
        );
    }

    /// Port-added: byte-level alphabet tables match `steps.zig`'s anchors.
    #[test]
    fn byte_alphabet_anchors_match_upstream() {
        assert_eq!(byte_chars[usize::from(b' ')], 0x120);
        assert_eq!(byte_chars[usize::from(b'\n')], 0x10A);
        assert_eq!(byte_chars[0xAD], 0x143);
        assert_eq!(byte_chars[usize::from(b'A')], u32::from(b'A'));
        let space = byte_utf8[usize::from(b' ')];
        assert_eq!(space.len, 2);
        assert_eq!(&space.bytes[..2], "\u{0120}".as_bytes());
        let letter = byte_utf8[usize::from(b'A')];
        assert_eq!(letter.len, 1);
        assert_eq!(letter.bytes[0], b'A');
    }
}
