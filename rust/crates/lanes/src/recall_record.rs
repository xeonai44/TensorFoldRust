//! Recall's record in RAM: the ids a server read and wrote, segments ended by
//! `mark`, found by their 8-token keys.
//!
//! Port of `zig/src/core/lanes/recall_record.zig` (271 lines). Its allocations
//! are infallible here (Rust aborts on OOM); `room` stays the caller's check.

use tensorfold_core::wyhash::Wyhash;

/// Ends a segment: no key spans it and no copy crosses it.
pub const MARK: u32 = u32::MAX;
/// Tokens a key covers: the shortest match the record finds.
pub const KEY_LEN: u32 = 8;
/// Ids a chunk holds (one chunk file's).
pub const CHUNK_TOKENS: u32 = 1 << 20;
/// Candidates a search checks at most, newest first: a lookup's time is
/// bounded by it.
pub const MAX_STEPS: u32 = 64;
/// Tokens a match is extended back at most.
pub const MAX_MATCH: u32 = 64;
/// Positions a record numbers before it stops taking ids (a reload numbers
/// them from 0 again).
const LIMIT: u64 = u32::MAX as u64 - 4 * CHUNK_TOKENS as u64;

struct Chunk {
    ids: Vec<u32>,
    /// Each position's distance back to the previous position in its key's
    /// bucket (0: none).
    back: Vec<u32>,
}

/// A context's longest match: its length, and the position of the id that
/// followed it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Match {
    pub len: u32,
    pub at: u32,
}

/// A continuation found for a context, and its match's length.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Found {
    pub at: u32,
    pub len: u32,
}

/// A run of ids the record holds: its length and its first position.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Run {
    pub len: usize,
    pub at: u32,
}

/// The record: chunks of ids linked by their 8-token keys' buckets.
pub struct Record {
    chunks: Vec<Chunk>,
    /// The oldest held chunk's number: positions start at
    /// `first * CHUNK_TOKENS`.
    first: u32,
    /// One past the newest position.
    end: u32,
    /// Each bucket's newest position plus one (0: none).
    heads: Vec<u32>,
    /// The newest ids, the next key's.
    last: [u32; KEY_LEN as usize],
    /// Ids since the last mark.
    run: u32,
}

impl Record {
    /// An empty record whose key table has `2^bucket_bits` buckets (fixed:
    /// growth never rebuilds the index).
    ///
    /// Upstream: `recall_record.zig:41  pub fn init`.
    pub fn init(bucket_bits: u32) -> Record {
        Record {
            chunks: Vec::new(),
            first: 0,
            end: 0,
            heads: vec![0; 1usize << bucket_bits],
            last: [MARK; KEY_LEN as usize],
            run: 0,
        }
    }

    /// The oldest held position.
    ///
    /// Upstream: `recall_record.zig:60  pub fn base`.
    pub fn base(&self) -> u32 {
        self.first * CHUNK_TOKENS
    }

    /// Ids held, marks included.
    ///
    /// Upstream: `recall_record.zig:65  pub fn held`.
    pub fn held(&self) -> u32 {
        self.end - self.base()
    }

    /// The oldest held chunk's number.
    pub fn first(&self) -> u32 {
        self.first
    }

    /// One past the newest position.
    pub fn end(&self) -> u32 {
        self.end
    }

    /// Chunks held.
    pub fn chunks_len(&self) -> usize {
        self.chunks.len()
    }

    /// Bytes the record takes in RAM: its chunks' ids and links, and the key
    /// table.
    ///
    /// Upstream: `recall_record.zig:70  pub fn ramBytes`.
    pub fn ram_bytes(&self) -> u64 {
        self.chunks.len() as u64 * u64::from(CHUNK_TOKENS) * 8 + self.heads.len() as u64 * 4
    }

    /// The id at `p`.
    ///
    /// Upstream: `recall_record.zig:74  pub fn id`.
    pub fn id(&self, p: u32) -> u32 {
        self.chunks[(p / CHUNK_TOKENS - self.first) as usize].ids[(p % CHUNK_TOKENS) as usize]
    }

    fn back_of(&self, p: u32) -> u32 {
        self.chunks[(p / CHUNK_TOKENS - self.first) as usize].back[(p % CHUNK_TOKENS) as usize]
    }

    fn bucket(&self, key: &[u32; KEY_LEN as usize]) -> usize {
        let mut h = Wyhash::init(0x5eca11);
        for t in key {
            h.update(&t.to_ne_bytes());
        }
        (h.final_() as usize) & (self.heads.len() - 1)
    }

    /// Whether `n` more ids fit before the positions run out.
    ///
    /// Upstream: `recall_record.zig:87  pub fn room`.
    pub fn room(&self, n: usize) -> bool {
        u64::from(self.end) + (n as u64) < LIMIT
    }

    /// `ids` then a mark, each new position indexed; the caller checks `room`
    /// first.
    ///
    /// Upstream: `recall_record.zig:92  pub fn add`.
    pub fn add(&mut self, ids: &[u32]) {
        for t in ids {
            self.push(*t);
        }
        self.push(MARK);
    }

    /// One id at the end; a full newest chunk takes a new one first.
    ///
    /// Upstream: `recall_record.zig:98  pub fn push`.
    pub fn push(&mut self, t: u32) {
        let p = self.end;
        if p as usize == self.base() as usize + self.chunks.len() * CHUNK_TOKENS as usize {
            self.chunks.push(Chunk { ids: vec![0; CHUNK_TOKENS as usize], back: vec![0; CHUNK_TOKENS as usize] });
        }
        let at = (p % CHUNK_TOKENS) as usize;
        self.end = p + 1;
        if t == MARK {
            self.run = 0;
            self.chunks.last_mut().unwrap().ids[at] = t;
            self.chunks.last_mut().unwrap().back[at] = 0;
            return;
        }
        self.last.copy_within(1.., 0);
        self.last[KEY_LEN as usize - 1] = t;
        self.run += 1;
        let mut back = 0;
        if self.run >= KEY_LEN {
            let b = self.bucket(&self.last);
            if self.heads[b] != 0 {
                back = p - (self.heads[b] - 1);
            }
            self.heads[b] = p + 1;
        }
        let c = self.chunks.last_mut().unwrap();
        c.ids[at] = t;
        c.back[at] = back;
    }

    /// The oldest chunk freed (never the newest): links into it end the
    /// searches that reach them.
    ///
    /// Upstream: `recall_record.zig:126  pub fn dropOldest`.
    pub fn drop_oldest(&mut self) -> bool {
        if self.chunks.len() < 2 {
            return false;
        }
        self.chunks.remove(0);
        self.first += 1;
        true
    }

    /// Every id gone and the key table zeroed: positions start at 0 again.
    ///
    /// Upstream: `recall_record.zig:134  pub fn clear`.
    pub fn clear(&mut self) {
        self.chunks.clear();
        self.heads.fill(0);
        self.first = 0;
        self.end = 0;
        self.run = 0;
        self.last = [MARK; KEY_LEN as usize];
    }

    /// Whether the key ending at `p` holds `key`.
    ///
    /// Upstream: `recall_record.zig:145  fn keyAt`.
    fn key_at(&self, p: u32, key: &[u32]) -> bool {
        let from = p + 1 - KEY_LEN;
        key.iter().enumerate().all(|(i, t)| self.id(from + i as u32) == *t)
    }

    /// The bucket's chain, newest first, at most `MAX_STEPS`, each held whole.
    ///
    /// Upstream: `recall_record.zig:152  const Walk`.
    fn walk(&self, key: &[u32; KEY_LEN as usize]) -> Walk<'_> {
        Walk { r: self, head: self.heads[self.bucket(key)], steps: 0 }
    }

    /// How far back from the key ending at `p` the record matches the
    /// context's tail (`KEY_LEN` to `MAX_MATCH`).
    ///
    /// Upstream: `recall_record.zig:172  fn extend`.
    fn extend(&self, p: u32, ctx: &[u32]) -> u32 {
        let mut n: u32 = KEY_LEN;
        while n < MAX_MATCH && (n as usize) < ctx.len() && p >= self.base() + n {
            let t = self.id(p - n);
            if t == MARK || t != ctx[ctx.len() - 1 - n as usize] {
                break;
            }
            n += 1;
        }
        n
    }

    /// The longest match of `ctx`'s last ids with an id after it, the newest
    /// of equal length.
    ///
    /// Upstream: `recall_record.zig:182  pub fn longest`.
    pub fn longest(&self, ctx: &[u32]) -> Match {
        if (ctx.len() as u32) < KEY_LEN {
            return Match::default();
        }
        let key: [u32; KEY_LEN as usize] = ctx[ctx.len() - KEY_LEN as usize..].try_into().unwrap();
        let mut best = Match::default();
        let mut w = self.walk(&key);
        while let Some(p) = w.next() {
            if !self.key_at(p, &key) || p + 1 >= self.end || self.id(p + 1) == MARK {
                continue;
            }
            let n = self.extend(p, ctx);
            if n <= best.len {
                continue;
            }
            best = Match { len: n, at: p + 1 };
            if n == MAX_MATCH {
                break;
            }
        }
        best
    }

    /// The ids from `at` up to a mark, the end or `out.len`, copied into
    /// `out`.
    ///
    /// Upstream: `recall_record.zig:198  pub fn copy`.
    pub fn copy<'o>(&self, at: u32, out: &'o mut [u32]) -> &'o [u32] {
        let mut n: usize = 0;
        while n < out.len() && u64::from(at) + (n as u64) < u64::from(self.end) {
            let t = self.id(at + n as u32);
            if t == MARK {
                break;
            }
            out[n] = t;
            n += 1;
        }
        &out[..n]
    }

    /// Up to `out.len` continuations of `ctx` matching `min` ids or more whose
    /// first `span` ids differ, newest first.
    ///
    /// Upstream: `recall_record.zig:209  pub fn continuations`.
    pub fn continuations(
        &self,
        ctx: &[u32],
        min: u32,
        span: usize,
        scratch: &mut [u32],
        out: &mut [Found],
    ) -> usize {
        if (ctx.len() as u32) < KEY_LEN || out.is_empty() {
            return 0;
        }
        let key: [u32; KEY_LEN as usize] = ctx[ctx.len() - KEY_LEN as usize..].try_into().unwrap();
        let mut n: usize = 0;
        let mut w = self.walk(&key);
        while let Some(p) = w.next() {
            if !self.key_at(p, &key) || p + 1 >= self.end || self.id(p + 1) == MARK {
                continue;
            }
            let len = self.extend(p, ctx);
            if len < min {
                continue;
            }
            let seen = {
                let mine = self.copy(p + 1, &mut scratch[..span]);
                out[..n].iter().any(|f| self.same(f.at, mine))
            };
            if seen {
                continue;
            }
            out[n] = Found { at: p + 1, len };
            n += 1;
            if n == out.len() {
                break;
            }
        }
        n
    }

    /// Whether the ids from `at` start with `ids` and stop there or continue
    /// past them.
    ///
    /// Upstream: `recall_record.zig:238  fn same`.
    fn same(&self, at: u32, ids: &[u32]) -> bool {
        for (i, t) in ids.iter().enumerate() {
            let q = u64::from(at) + i as u64;
            if q >= u64::from(self.end) || self.id(q as u32) != *t {
                return false;
            }
        }
        true
    }

    /// The longest prefix of `s` the record holds in one run, and the position
    /// where it starts (len 0: none).
    ///
    /// Upstream: `recall_record.zig:247  pub fn heldRun`.
    pub fn held_run(&self, s: &[u32]) -> Run {
        if (s.len() as u32) < KEY_LEN {
            return Run::default();
        }
        let key: [u32; KEY_LEN as usize] = s[..KEY_LEN as usize].try_into().unwrap();
        let mut best = Run::default();
        let mut w = self.walk(&key);
        while let Some(p) = w.next() {
            if !self.key_at(p, &key) {
                continue;
            }
            let mut n: usize = KEY_LEN as usize;
            while n < s.len() {
                let q = u64::from(p) + 1 + (n as u64) - KEY_LEN as u64;
                if q >= u64::from(self.end) {
                    break;
                }
                let t = self.id(q as u32);
                if t == MARK || t != s[n] {
                    break;
                }
                n += 1;
            }
            if n <= best.len {
                continue;
            }
            best = Run { len: n, at: p + 1 - KEY_LEN };
            if n == s.len() {
                break;
            }
        }
        best
    }
}

/// A bucket's chain walked newest first.
///
/// Upstream: `recall_record.zig:152  const Walk`.
struct Walk<'a> {
    r: &'a Record,
    head: u32,
    steps: u32,
}

impl Walk<'_> {
    fn next(&mut self) -> Option<u32> {
        if self.steps == MAX_STEPS || self.head < self.r.base() + KEY_LEN {
            return None;
        }
        self.steps += 1;
        let p = self.head - 1;
        let d = self.r.back_of(p);
        self.head = if d == 0 { 0 } else { p - d + 1 };
        Some(p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A plain scan's longest match of `ctx`'s tail with an id after it, the
    /// newest of equal length (0: none).
    fn scan_longest(ids: &[u32], ctx: &[u32]) -> Match {
        let mut best = Match::default();
        if (ctx.len() as u32) < KEY_LEN {
            return best;
        }
        let mut p = ids.len();
        while p > 0 {
            p -= 1;
            if p + 1 >= ids.len() || ids[p + 1] == MARK {
                continue;
            }
            let mut n: u32 = 0;
            while n < MAX_MATCH && (n as usize) < ctx.len() && p >= n as usize {
                if ids[p - n as usize] == MARK || ids[p - n as usize] != ctx[ctx.len() - 1 - n as usize] {
                    break;
                }
                n += 1;
            }
            if n >= KEY_LEN && n > best.len {
                best = Match { len: n, at: (p + 1) as u32 };
            }
        }
        best
    }

    fn scan_held(ids: &[u32], s: &[u32]) -> usize {
        let mut best: usize = 0;
        if (s.len() as u32) < KEY_LEN {
            return 0;
        }
        for q in 0..ids.len() {
            let mut n: usize = 0;
            while n < s.len() && q + n < ids.len() && ids[q + n] != MARK && ids[q + n] == s[n] {
                n += 1;
            }
            if n >= KEY_LEN as usize {
                best = best.max(n);
            }
        }
        best
    }

    /// Positions whose key (the `KEY_LEN` ids ending there, no mark) equals
    /// `key`.
    fn count_keys(ids: &[u32], key: &[u32]) -> usize {
        if key.len() < KEY_LEN as usize || ids.len() < KEY_LEN as usize {
            return 0;
        }
        let mut n = 0;
        for p in KEY_LEN as usize - 1..ids.len() {
            if ids[p + 1 - KEY_LEN as usize..=p] == *key {
                n += 1;
            }
        }
        n
    }

    /// A tiny deterministic generator (the walk only needs a repeatable one).
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn range(&mut self, lo: usize, hi: usize) -> usize {
            lo + (self.next() as usize) % (hi - lo + 1)
        }
        fn below(&mut self, n: u32) -> u32 {
            (self.next() % u64::from(n)) as u32
        }
    }

    /// Mirrors `recall_record_test.zig:35`: longest and heldRun equal plain
    /// scans over segments of a small alphabet.
    #[test]
    fn longest_and_held_run_equal_plain_scans() {
        let mut rng = Rng(11);
        for _ in 0..60 {
            let mut rec = Record::init(16);
            let mut all: Vec<u32> = Vec::new();
            let symbols = rng.range(2, 6) as u32;
            for _ in 0..rng.range(1, 12) {
                let n = rng.range(1, 40);
                let seg: Vec<u32> = (0..n).map(|_| rng.below(symbols)).collect();
                rec.add(&seg);
                all.extend_from_slice(&seg);
                all.push(MARK);
            }
            for _ in 0..20 {
                let n = rng.range(1, 30);
                let ctx: Vec<u32> = (0..n).map(|_| rng.below(symbols)).collect();
                let want = scan_longest(&all, &ctx);
                let got = rec.longest(&ctx);
                // a walk stops after max_steps candidates (colliding keys
                // count too): compare where it saw them all
                let tail = if n >= KEY_LEN as usize {
                    count_keys(&all, &ctx[n - KEY_LEN as usize..])
                } else {
                    0
                };
                if tail <= MAX_STEPS as usize / 2 {
                    assert_eq!(want.len, got.len);
                    if want.len > 0 {
                        assert_eq!(want.at, got.at);
                    }
                } else {
                    assert!(got.len <= want.len);
                }
                if count_keys(&all, &ctx[..n.min(KEY_LEN as usize)]) > MAX_STEPS as usize / 2 {
                    continue;
                }
                assert_eq!(scan_held(&all, &ctx), rec.held_run(&ctx).len);
            }
        }
    }

    /// Mirrors `recall_record_test.zig:80`: no key spans a mark and a copy
    /// stops at one.
    #[test]
    fn no_key_spans_a_mark_and_a_copy_stops_at_one() {
        let mut rec = Record::init(12);
        rec.add(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
        rec.add(&[11, 12, 13]);
        let mut out = [0u32; 8];
        let m = rec.longest(&[3, 4, 5, 6, 7, 8, 9, 10]);
        assert_eq!(m.len, 0); // its continuation is the mark
        let hit = rec.longest(&[0, 1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(hit.len, 8);
        assert_eq!(rec.copy(hit.at, &mut out), [9, 10]);
        assert_eq!(rec.longest(&[6, 7, 8, 9, 10, 11, 12, 13]).len, 0); // across the join
    }

    /// Mirrors `recall_record_test.zig:94`: continuations are distinct, newest
    /// first, and shorter matches than `min` are left out.
    #[test]
    fn continuations_are_distinct_newest_first_and_min_bounds_them() {
        let mut rec = Record::init(12);
        let key = [1u32, 2, 3, 4, 5, 6, 7, 8];
        let mut seg = key.to_vec();
        seg.extend_from_slice(&[20, 21]);
        rec.add(&seg);
        let mut seg = vec![9, 9];
        seg.extend_from_slice(&key);
        seg.extend_from_slice(&[30, 31]);
        rec.add(&seg);
        let mut seg = key.to_vec();
        seg.extend_from_slice(&[20, 21, 22]);
        rec.add(&seg);
        let mut scratch = [0u32; 4];
        let mut out = [Found::default(); 4];
        let mut ctx = vec![9, 9];
        ctx.extend_from_slice(&key);
        let n = rec.continuations(&ctx, 8, 2, &mut scratch, &mut out);
        assert_eq!(n, 2);
        let mut got = [0u32; 4];
        // the newest of the 20, 21 pair
        assert_eq!(rec.copy(out[0].at, &mut got), [20, 21, 22]);
        assert_eq!(rec.copy(out[1].at, &mut got), [30, 31]);
        assert_eq!(out[1].len, 10);
        assert_eq!(rec.continuations(&ctx, 10, 2, &mut scratch, &mut out), 1);
    }

    /// Mirrors `recall_record_test.zig:113`: a dropped chunk's matches are
    /// gone, later ones stay, and clear empties the record.
    #[test]
    fn a_dropped_chunks_matches_are_gone_and_clear_empties() {
        let mut rec = Record::init(16);
        let early = [100u32, 101, 102, 103, 104, 105, 106, 107, 108, 109];
        rec.add(&early);
        let filler: Vec<u32> = (0..CHUNK_TOKENS + 50).map(|i| 1000 + i % 5000).collect();
        rec.add(&filler);
        let late = [200u32, 201, 202, 203, 204, 205, 206, 207, 208, 209];
        rec.add(&late);
        assert!(rec.longest(&early[..9]).len > 0);
        assert!(rec.drop_oldest());
        assert_eq!(rec.longest(&early[..9]).len, 0);
        assert_eq!(rec.longest(&late[..9]).len, 9);
        assert!(!rec.drop_oldest()); // the newest chunk stays
        rec.clear();
        assert_eq!(rec.held(), 0);
        assert_eq!(rec.longest(&late[..9]).len, 0);
        rec.add(&late);
        assert_eq!(rec.longest(&late[..9]).len, 9);
    }
}
