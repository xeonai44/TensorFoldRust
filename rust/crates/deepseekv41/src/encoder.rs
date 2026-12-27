//! DeepSeek-V4.1's encoder: the pre-tokenizer splits and byte-level BPE, one
//! thread's state at a time.
//!
//! Port of `zig/src/families/deepseek_v41/serve/encoder.zig` (317 lines).

use tensorfold_core::tokenizer::unicode;

use crate::tokenizer::{
    Id, Tokenizer, CJK, CRLF, L, M, MISSING, N, P, S, WS,
};

const CACHE_SLOTS: usize = 1 << 15;
const KEY_MAX: usize = 22;
const IDS_MAX: usize = 8;
const NONE: u32 = u32::MAX;

#[derive(Clone, Copy)]
struct Slot {
    key: [u8; KEY_MAX],
    key_len: u8, // 0xFF: empty
    n: u8,
    ids: [Id; IDS_MAX],
}

impl Slot {
    const EMPTY: Slot = Slot {
        key: [0; KEY_MAX],
        key_len: 0xFF,
        n: 0,
        ids: [0; IDS_MAX],
    };
}

/// A merge waiting in the heap: ordered by rank, then position
/// (`tokenizers`' `Merge`).
#[derive(Clone, Copy)]
struct Pending {
    key: u64,
    id: Id,
}

/// One thread's encoding state: BPE scratch and a direct-mapped cache of short
/// pieces' ids.
///
/// Upstream: `encoder.zig:20  pub const Encoder`.
pub struct Encoder<'a> {
    tok: &'a Tokenizer,
    cache: Vec<Slot>,
    sym: Vec<Id>,
    prev: Vec<u32>,
    next: Vec<u32>,
    heap: Vec<Pending>,
}

impl<'a> Encoder<'a> {
    /// A fresh encoder over `tok`.
    #[must_use]
    pub fn new(tok: &'a Tokenizer) -> Encoder<'a> {
        Encoder {
            tok,
            cache: vec![Slot::EMPTY; CACHE_SLOTS],
            sym: Vec::new(),
            prev: Vec::new(),
            next: Vec::new(),
            heap: Vec::new(),
        }
    }

    /// Appends the ids of `text` to `out`. Invalid UTF-8 reads as U+FFFD.
    ///
    /// Upstream: `encoder.zig:58  Encoder.encode`.
    pub fn encode(&mut self, text: &[u8], out: &mut Vec<Id>) {
        let mut lossy: Vec<u8> = Vec::new();
        let valid: &[u8] = if std::str::from_utf8(text).is_ok() {
            text
        } else {
            append_lossy(&mut lossy, text);
            &lossy
        };
        let mut done: usize = 0;
        let mut at: usize = 0;
        while let Some(hit) = self.tok.raw_next(valid, at) {
            self.normalized_pass(&valid[done..hit.start], out);
            out.push(hit.id);
            done = hit.end;
            at = hit.end;
        }
        self.normalized_pass(&valid[done..], out);
    }

    fn normalized_pass(&mut self, s: &[u8], out: &mut Vec<Id>) {
        let mut done: usize = 0;
        while let Some(hit) = self.tok.normalized_next(s, done) {
            self.digits(&s[done..hit.start], out);
            out.push(hit.id);
            done = hit.end;
        }
        self.digits(&s[done..], out);
    }

    /// Split 1: `\p{N}{1,3}` isolated.
    ///
    /// Upstream: `encoder.zig:101  Encoder.digits`.
    fn digits(&mut self, s: &[u8], out: &mut Vec<Id>) {
        let t = self.tok;
        let mut gap: usize = 0;
        let mut i: usize = 0;
        while i < s.len() {
            let d = cp_at(s, i);
            if t.class(d.cp) & N == 0 {
                i += d.len;
                continue;
            }
            self.cjk(&s[gap..i], out);
            let mut j = i;
            let mut count: usize = 0;
            while j < s.len() && count < 3 {
                let x = cp_at(s, j);
                if t.class(x.cp) & N == 0 {
                    break;
                }
                j += x.len;
                count += 1;
            }
            self.piece(&s[i..j], out); // a run of numbers has no further split
            i = j;
            gap = j;
        }
        self.cjk(&s[gap..], out);
    }

    /// Split 2: the CJK and kana runs isolated.
    ///
    /// Upstream: `encoder.zig:128  Encoder.cjk`.
    fn cjk(&mut self, s: &[u8], out: &mut Vec<Id>) {
        if s.is_empty() {
            return;
        }
        let t = self.tok;
        let mut gap: usize = 0;
        let mut i: usize = 0;
        while i < s.len() {
            if s[i] < 0xE3 || s[i] > 0xE9 {
                // every CJK and kana code point here is 3 bytes from E3 to E9
                i += cp_at(s, i).len;
                continue;
            }
            let d = cp_at(s, i);
            if t.class(d.cp) & CJK == 0 {
                i += d.len;
                continue;
            }
            self.words(&s[gap..i], out);
            let mut j = i + d.len;
            while j < s.len() {
                let x = cp_at(s, j);
                if t.class(x.cp) & CJK == 0 {
                    break;
                }
                j += x.len;
            }
            self.words(&s[i..j], out);
            i = j;
            gap = j;
        }
        self.words(&s[gap..], out);
    }

    /// Split 3: the word regex, leftmost-first, as matches and the gaps between
    /// them.
    ///
    /// Upstream: `encoder.zig:156  Encoder.words`.
    fn words(&mut self, s: &[u8], out: &mut Vec<Id>) {
        if s.is_empty() {
            return;
        }
        let t = self.tok;
        let mut gap: usize = 0;
        let mut i: usize = 0;
        while i < s.len() {
            let Some(end) = match_at(t, s, i) else {
                i += cp_at(s, i).len;
                continue;
            };
            if gap < i {
                self.piece(&s[gap..i], out);
            }
            self.piece(&s[i..end], out);
            i = end;
            gap = end;
        }
        if gap < s.len() {
            self.piece(&s[gap..], out);
        }
    }

    fn hash_of(s: &[u8]) -> u64 {
        // cache slot hash only: any deterministic hash preserves exactness
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &b in s {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    }

    /// A piece's BPE ids, through the cache.
    ///
    /// Upstream: `encoder.zig:216  Encoder.piece`.
    fn piece(&mut self, s: &[u8], out: &mut Vec<Id>) {
        if s.len() == 1 {
            let id = self.tok.byte_id(s[0]);
            if id != MISSING {
                out.push(id);
            }
            return;
        }
        if s.len() <= KEY_MAX {
            let idx = (Self::hash_of(s) & (CACHE_SLOTS as u64 - 1)) as usize;
            {
                let slot = &self.cache[idx];
                if usize::from(slot.key_len) == s.len() && slot.key[..s.len()] == *s {
                    out.extend_from_slice(&slot.ids[..usize::from(slot.n)]);
                    return;
                }
            }
            let before = out.len();
            self.bpe(s, out);
            let got_len = out.len() - before;
            if got_len <= IDS_MAX {
                let slot = &mut self.cache[idx];
                slot.key[..s.len()].copy_from_slice(s);
                slot.key_len = s.len() as u8;
                slot.n = got_len as u8;
                slot.ids[..got_len].copy_from_slice(&out[before..]);
            }
            return;
        }
        self.bpe(s, out);
    }

    /// `tokenizers`' `Word::merge_all`: a min-heap of (rank, position) merges,
    /// stale ones skipped.
    ///
    /// Upstream: `encoder.zig:236  Encoder.bpe`.
    fn bpe(&mut self, s: &[u8], out: &mut Vec<Id>) {
        let n = s.len();
        if n == 0 {
            return;
        }
        self.sym.resize(n, 0);
        self.prev.resize(n, 0);
        self.next.resize(n, 0);
        for (i, &b) in s.iter().enumerate() {
            self.sym[i] = self.tok.byte_id(b);
            self.prev[i] = if i == 0 { NONE } else { (i - 1) as u32 };
            self.next[i] = if i + 1 == n { NONE } else { (i + 1) as u32 };
        }
        self.heap.clear();
        for i in 0..n - 1 {
            if let Some(v) = self.tok.merge(self.sym[i], self.sym[i + 1]) {
                self.push(Pending {
                    key: ((v >> 32) << 32) | i as u64,
                    id: v as Id,
                });
            }
        }
        while let Some(top) = self.pop() {
            let pos = (top.key & 0xffff_ffff) as usize;
            if self.sym[pos] == NONE {
                continue; // merged into its left neighbour
            }
            let right = self.next[pos];
            if right == NONE {
                continue;
            }
            let Some(v) = self.tok.merge(self.sym[pos], self.sym[right as usize]) else {
                continue;
            };
            if v as Id != top.id {
                continue; // the pair changed since this merge was queued
            }
            self.sym[pos] = top.id;
            self.sym[right as usize] = NONE;
            self.next[pos] = self.next[right as usize];
            let nr = self.next[right as usize];
            if nr != NONE {
                self.prev[nr as usize] = pos as u32;
            }
            let left = self.prev[pos];
            if left != NONE {
                if let Some(pv) = self.tok.merge(self.sym[left as usize], self.sym[pos]) {
                    self.push(Pending {
                        key: ((pv >> 32) << 32) | u64::from(left),
                        id: pv as Id,
                    });
                }
            }
            if self.next[pos] != NONE {
                if let Some(nv) = self.tok.merge(self.sym[pos], self.sym[self.next[pos] as usize]) {
                    self.push(Pending {
                        key: ((nv >> 32) << 32) | pos as u64,
                        id: nv as Id,
                    });
                }
            }
        }
        let mut i = 0u32;
        while i != NONE {
            if self.sym[i as usize] != MISSING {
                out.push(self.sym[i as usize]);
            }
            i = self.next[i as usize];
        }
    }

    fn push(&mut self, p: Pending) {
        self.heap.push(p);
        let mut i = self.heap.len() - 1;
        while i > 0 {
            let parent = (i - 1) / 2;
            if self.heap[parent].key <= p.key {
                break;
            }
            let moved = self.heap[parent];
            self.heap[i] = moved;
            i = parent;
        }
        self.heap[i] = p;
    }

    fn pop(&mut self) -> Option<Pending> {
        if self.heap.is_empty() {
            return None;
        }
        let top = self.heap[0];
        let last = self.heap.pop().expect("non-empty");
        let n = self.heap.len();
        if n == 0 {
            return Some(top);
        }
        let mut i: usize = 0;
        loop {
            let l = 2 * i + 1;
            if l >= n {
                break;
            }
            let c = if l + 1 < n && self.heap[l + 1].key < self.heap[l].key {
                l + 1
            } else {
                l
            };
            if self.heap[c].key >= last.key {
                break;
            }
            let moved = self.heap[c];
            self.heap[i] = moved;
            i = c;
        }
        self.heap[i] = last;
        Some(top)
    }
}

fn cp_at(s: &[u8], i: usize) -> unicode::Decoded {
    unicode::decode_at(s, i)
}

fn append_lossy(out: &mut Vec<u8>, bytes: &[u8]) {
    if std::str::from_utf8(bytes).is_ok() {
        out.extend_from_slice(bytes);
        return;
    }
    let mut i: usize = 0;
    while i < bytes.len() {
        let step = unicode::scan(bytes, i);
        if step.cp.is_none() {
            out.extend_from_slice("\u{FFFD}".as_bytes());
        } else {
            out.extend_from_slice(&bytes[i..i + step.len]);
        }
        i += step.len;
    }
}

/// The end of the word regex's match starting at `i`, or null.
///
/// Upstream: `encoder.zig:174  Encoder.matchAt`.
fn match_at(t: &Tokenizer, s: &[u8], i: usize) -> Option<usize> {
    let c0 = cp_at(s, i);
    let f0 = t.class(c0.cp);
    let j = i + c0.len;
    let c1: Option<unicode::Decoded> = if j < s.len() { Some(cp_at(s, j)) } else { None };
    let f1: u8 = if let Some(c) = c1 { t.class(c.cp) } else { 0 };
    // [!-/:-@[-`{-~][A-Za-z]+
    if c0.cp < 0x80 {
        let b = c0.cp as u8;
        if b.is_ascii_graphic() && !b.is_ascii_alphanumeric() && b != b' ' {
            if let Some(c) = c1 {
                if c.cp < 0x80 && (c.cp as u8).is_ascii_alphabetic() {
                    let mut k = j + 1;
                    while k < s.len() && s[k].is_ascii_alphabetic() {
                        k += 1;
                    }
                    return Some(k);
                }
            }
        }
    }
    // [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
    if f0 & (CRLF | L | P | S) == 0 && f1 & (L | M) != 0 {
        return Some(run_of(t, s, j + c1.expect("checked").len, L | M));
    }
    if f0 & (L | M) != 0 {
        return Some(run_of(t, s, j, L | M));
    }
    // ' '?[\p{P}\p{S}]+[\r\n]*
    if c0.cp == u32::from(b' ') && f1 & (P | S) != 0 {
        return Some(run_of(
            t,
            s,
            run_of(t, s, j + c1.expect("checked").len, P | S),
            CRLF,
        ));
    }
    if f0 & (P | S) != 0 {
        return Some(run_of(t, s, run_of(t, s, j, P | S), CRLF));
    }
    if f0 & WS == 0 {
        return None;
    }
    // \s*[\r\n]+ | \s+(?!\S) | \s+
    let mut last_crlf: Option<usize> = if f0 & CRLF != 0 { Some(i) } else { None };
    let mut last_start = i;
    let mut k = j;
    while k < s.len() {
        let x = cp_at(s, k);
        let fx = t.class(x.cp);
        if fx & WS == 0 {
            break;
        }
        if fx & CRLF != 0 {
            last_crlf = Some(k);
        }
        last_start = k;
        k += x.len;
    }
    if let Some(p) = last_crlf {
        return Some(p + 1);
    }
    if k == s.len() {
        return Some(k);
    }
    if last_start > i {
        return Some(last_start); // give the last space back to the next word
    }
    Some(k)
}

fn run_of(t: &Tokenizer, s: &[u8], from: usize, mask: u8) -> usize {
    let mut k = from;
    while k < s.len() {
        let x = cp_at(s, k);
        if t.class(x.cp) & mask == 0 {
            break;
        }
        k += x.len;
    }
    k
}
