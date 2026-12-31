//! Engram's host side: table layout, n-gram hashes of a window's tokens, a
//! rank's heads, and the synthetic index rows.
//!
//! Port of `zig/src/families/deepseek_v41/engram_host.zig` (366 lines).

use crate::engram_hash::{self, TokenMap};

/// Upstream: `engram_host.zig:4  pub const dead_id`.
pub const DEAD_ID: i64 = -1;
/// Upstream: `engram_host.zig:5  pub const max_layers`.
pub const MAX_LAYERS: usize = 4;
/// Upstream: `engram_host.zig:6  pub const max_ngram`.
pub const MAX_NGRAM: usize = 8;
/// Upstream: `engram_host.zig:7  pub const max_cols`.
pub const MAX_COLS: usize = 64;

/// Why an Engram host operation is refused (upstream's error set plus the
/// hash module's).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadEngramHost,
    NotEngram,
    EngramReadFailed,
    BadEngramOutput,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadEngramHost => "BadEngramHost",
            Error::NotEngram => "NotEngram",
            Error::EngramReadFailed => "EngramReadFailed",
            Error::BadEngramOutput => "BadEngramOutput",
        })
    }
}

impl std::error::Error for Error {}

/// Where a window's table rows come from (local NVMe shards or a remote
/// service); every source gives the same bytes
/// (`engram_host.zig:10  pub const Source`).
pub trait Source {
    /// Starts fetching Engram layer index `li`'s rows `idx`; returns at once.
    ///
    /// # Errors
    /// A source refusal.
    fn issue(&mut self, li: usize, idx: &[i64]) -> Result<(), Error>;
    /// Layer index `li`'s rows `idx` as bf16 bits `[idx.len, dim]`.
    ///
    /// # Errors
    /// A source refusal.
    fn rows(
        &mut self,
        li: usize,
        idx: &[i64],
        dim: usize,
        out: &mut [u16],
    ) -> Result<(), Error>;
}

/// Upstream: `engram_host.zig:21  pub const Host`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Host {
    pub layer_ids: Vec<u32>,
    pub max_ngram: u32,
    pub heads: u32,
    /// Token id -> compressed id.
    pub token_map: Vec<u32>,
    pub pad_id: i64,
    pub map_bytes: Option<Vec<u8>>,
    pub mult: [[i64; MAX_NGRAM]; MAX_LAYERS],
    pub primes: [[i64; MAX_COLS]; MAX_LAYERS],
    pub offsets: [[i64; MAX_COLS]; MAX_LAYERS],
}

impl Host {
    fn blank(layer_ids: Vec<u32>, max_ngram: u32, heads: u32, pad_id: i64) -> Host {
        Host {
            layer_ids,
            max_ngram,
            heads,
            token_map: Vec::new(),
            pad_id,
            map_bytes: None,
            mult: [[0; MAX_NGRAM]; MAX_LAYERS],
            primes: [[0; MAX_COLS]; MAX_LAYERS],
            offsets: [[0; MAX_COLS]; MAX_LAYERS],
        }
    }

    /// Upstream: `engram_host.zig:34  Host.cols`.
    #[must_use]
    pub fn cols(&self) -> u32 {
        (self.max_ngram - 1) * self.heads
    }

    /// Prime bucket sizes: for each layer and order the next unused primes
    /// above `vocab_size - 1` (reference order)
    /// (`engram_host.zig:39  Host.layout`).
    pub fn layout(&mut self, vocab_size: u64) {
        let mut seen: Vec<i64> = Vec::new();
        let layers = self.layer_ids.len();
        let heads = self.heads as usize;
        for li in 0..layers {
            let mut col: usize = 0;
            for _ in 0..self.max_ngram - 1 {
                let mut cur: i64 = (vocab_size - 1) as i64;
                for _ in 0..heads {
                    cur += 1;
                    while !is_prime(cur as u64) || seen.contains(&cur) {
                        cur += 1;
                    }
                    seen.push(cur);
                    self.primes[li][col] = cur;
                    col += 1;
                }
            }
            let mut acc: i64 = 0;
            for c in 0..col {
                self.offsets[li][c] = acc;
                acc += self.primes[li][c];
            }
        }
    }

    /// Table rows `[t][layers][cols]` of `ids` after `lookback` (oldest first;
    /// short: sequence start); past map: dead (`engram_host.zig:64  Host.hash`).
    pub fn hash(&self, ids: &[u32], lookback: &[u32], out: &mut [i64]) {
        let nb = lookback.len();
        let layers = self.layer_ids.len();
        let cols = self.cols() as usize;
        assert_eq!(out.len(), ids.len() * layers * cols);
        for t in 0..ids.len() {
            for li in 0..layers {
                let mut blocked = false;
                let mut tokens = [0u32; MAX_NGRAM];
                for (shift, token_slot) in tokens
                    .iter_mut()
                    .take(self.max_ngram as usize)
                    .enumerate()
                {
                    let j = (t + nb) as i64 - shift as i64;
                    let before = j < 0;
                    let v: i64 = if before {
                        self.pad_id
                    } else {
                        let j = j as usize;
                        self.src(if j < nb {
                            lookback[j]
                        } else {
                            ids[j - nb]
                        })
                    };
                    blocked = blocked || before || v == DEAD_ID;
                    *token_slot = if blocked { self.pad_id as u32 } else { v as u32 };
                }
                let mult: Vec<u64> = self.mult[li][..self.max_ngram as usize]
                    .iter()
                    .map(|&v| v as u64)
                    .collect();
                let primes: Vec<u32> = self.primes[li][..cols]
                    .iter()
                    .map(|&v| v as u32)
                    .collect();
                let offsets: Vec<u32> = self.offsets[li][..cols]
                    .iter()
                    .map(|&v| v as u32)
                    .collect();
                let mut values = vec![0u32; cols];
                engram_hash::hash_values(
                    &tokens[..self.max_ngram as usize],
                    &mult,
                    &primes,
                    &offsets,
                    self.heads as usize,
                    &mut values,
                );
                let base = (t * layers + li) * cols;
                for (i, v) in values.into_iter().enumerate() {
                    out[base + i] = i64::from(v);
                }
            }
        }
    }

    fn src(&self, id: u32) -> i64 {
        if let Some(bytes) = &self.map_bytes {
            let at = id as usize * 4;
            if at + 4 > bytes.len() {
                return DEAD_ID;
            }
            return i64::from(u32::from_le_bytes([
                bytes[at],
                bytes[at + 1],
                bytes[at + 2],
                bytes[at + 3],
            ]));
        }
        self.token_map.get(id as usize).copied().unwrap_or(0) as i64
    }

    /// `(first head, heads)` rank `rank` of `world` owns: complete heads,
    /// TP-major (`engram_host.zig:91  Host.headShard`).
    #[must_use]
    pub fn head_shard(&self, rank: u32, world: u32) -> [u32; 2] {
        let n = self.cols();
        let part = n.div_ceil(world);
        let h0 = (rank * part).min(n);
        [h0, (h0 + part).min(n) - h0]
    }

    /// This rank's heads' global rows of Engram layer `layer` for a window's
    /// `ids` after `lookback`: `idx [n][heads]`
    /// (`engram_host.zig:98  Host.shardIndex`).
    ///
    /// # Errors
    /// [`Error::BadEngramHost`] for a bad rank/world, [`Error::NotEngram`]
    /// when the layer is not an Engram layer.
    pub fn shard_index(
        &self,
        ids: &[u32],
        lookback: &[u32],
        layer: u32,
        rank: u32,
        world: u32,
    ) -> Result<Vec<i64>, Error> {
        if world == 0 || rank >= world {
            return Err(Error::BadEngramHost);
        }
        let Some(li) = self.layer_ids.iter().position(|&l| l == layer) else {
            return Err(Error::NotEngram);
        };
        let layers = self.layer_ids.len();
        let cols = self.cols() as usize;
        let sh = self.head_shard(rank, world);
        let mut hashes = vec![0i64; ids.len() * layers * cols];
        self.hash(ids, lookback, &mut hashes);
        let mut idx = Vec::with_capacity(ids.len() * sh[1] as usize);
        for t in 0..ids.len() {
            let base = (t * layers + li) * cols + sh[0] as usize;
            idx.extend_from_slice(&hashes[base..base + sh[1] as usize]);
        }
        Ok(idx)
    }

    /// [`Host::shard_index`] of every Engram layer from one hash pass: layer
    /// index `li`'s rows into `out[li]` (`[ids.len][heads]`)
    /// (`engram_host.zig:111  Host.shardIndexAll`).
    ///
    /// # Errors
    /// [`Error::BadEngramHost`] for bad rank/world or output sizes.
    pub fn shard_index_all(
        &self,
        ids: &[u32],
        lookback: &[u32],
        rank: u32,
        world: u32,
        hashes: &mut [i64],
        out: &mut [Vec<i64>],
    ) -> Result<(), Error> {
        if world == 0 || rank >= world {
            return Err(Error::BadEngramHost);
        }
        let layers = self.layer_ids.len();
        let cols = self.cols() as usize;
        let sh = self.head_shard(rank, world);
        if out.len() != layers || hashes.len() != ids.len() * layers * cols {
            return Err(Error::BadEngramHost);
        }
        for o in out.iter() {
            if o.len() != ids.len() * sh[1] as usize {
                return Err(Error::BadEngramHost);
            }
        }
        self.hash(ids, lookback, hashes);
        for (li, o) in out.iter_mut().enumerate() {
            for t in 0..ids.len() {
                let base = (t * layers + li) * cols + sh[0] as usize;
                let dst = t * sh[1] as usize;
                o[dst..dst + sh[1] as usize]
                    .copy_from_slice(&hashes[base..base + sh[1] as usize]);
            }
        }
        Ok(())
    }

    /// Engram layer `layer`'s window rows, this rank's heads, bf16
    /// `[ids.len, heads x dim]`: from `source` or index rows
    /// (`engram_host.zig:125  Host.windowRows`).
    ///
    /// # Errors
    /// The shard refusal, [`Error::BadEngramOutput`] for a short output, or a
    /// source refusal.
    #[allow(clippy::too_many_arguments)]
    pub fn window_rows(
        &self,
        source: Option<&mut dyn Source>,
        ids: &[u32],
        lookback: &[u32],
        layer: u32,
        rank: u32,
        world: u32,
        dim: usize,
        out: &mut [u16],
    ) -> Result<(), Error> {
        let idx = self.shard_index(ids, lookback, layer, rank, world)?;
        let Some(source) = source else {
            return index_rows(&idx, dim, out);
        };
        let li = self
            .layer_ids
            .iter()
            .position(|&l| l == layer)
            .ok_or(Error::NotEngram)?;
        source.rows(li, &idx, dim, out)
    }

    /// Starts reading a coming window's rows on every Engram layer
    /// (`engram_host.zig:135  Host.prefetch`). A wrong guess costs a read;
    /// errors are returned for the caller to log.
    pub fn prefetch(
        &self,
        source: &mut dyn Source,
        ids: &[u32],
        lookback: &[u32],
        rank: u32,
        world: u32,
    ) {
        for (li, &layer) in self.layer_ids.iter().enumerate() {
            let Ok(idx) = self.shard_index(ids, lookback, layer, rank, world) else {
                return;
            };
            let _ = source.issue(li, &idx);
        }
    }

    /// Upstream: `engram_host.zig:144  Host.fromTokenMap`.
    ///
    /// # Errors
    /// [`Error::BadEngramHost`] when the layer buffer is shorter than the
    /// release's layer count.
    pub fn from_token_map(map: &TokenMap<'_>, layer_buf: &mut [u32]) -> Result<Host, Error> {
        let layers = engram_hash::LAYERS.len();
        if layer_buf.len() < layers {
            return Err(Error::BadEngramHost);
        }
        let mut h = Host::blank(
            layer_buf[..layers].to_vec(),
            engram_hash::ORDER as u32,
            engram_hash::HEADS as u32,
            i64::from(engram_hash::PAD_ID),
        );
        h.map_bytes = Some(map.bytes.to_vec());
        for (i, meta) in engram_hash::LAYERS.iter().enumerate() {
            layer_buf[i] = meta.layer_id;
            for (j, &v) in meta.multipliers.iter().enumerate() {
                h.mult[i][j] = v as i64;
            }
            for (j, &v) in meta.primes.iter().enumerate() {
                h.primes[i][j] = i64::from(v);
            }
            for (j, &v) in meta.offsets.iter().enumerate() {
                h.offsets[i][j] = i64::from(v);
            }
        }
        Ok(h)
    }

    /// Loads the recipe's canonical file (`engram_host.zig:158  pub fn load`).
    ///
    /// # Errors
    /// [`Error::BadEngramHost`] for non-release geometry, or the token map
    /// parser's refusal (mapped to [`Error::BadEngramHost`]).
    pub fn load(
        bytes: &[u8],
        heads: u32,
        pad_token: u32,
        vocab_size: u64,
        layer_buf: &mut [u32],
    ) -> Result<Host, Error> {
        if heads != 8 || pad_token != 2 || vocab_size != 16_000_000 {
            return Err(Error::BadEngramHost);
        }
        let map = TokenMap::parse(bytes).map_err(|_| Error::BadEngramHost)?;
        Self::from_token_map(&map, layer_buf)
    }

    /// Legacy fixture adapter only; production load requires the pinned
    /// canonical map (`engram_host.zig:165  pub fn loadLegacyFixture`).
    ///
    /// # Errors
    /// [`Error::BadEngramHost`] for a bad magic/header geometry, positive
    /// multiplier, out-of-range map entry or a non-map pad id.
    pub fn load_legacy_fixture(
        bytes: &[u8],
        heads: u32,
        pad_token: u32,
        vocab_size: u64,
        layer_buf: &mut [u32],
    ) -> Result<Host, Error> {
        if bytes.len() < 24 || &bytes[0..8] != b"DSV41EH1" {
            return Err(Error::BadEngramHost);
        }
        let read_u32 = |at: usize| -> u32 {
            u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
        };
        let l = read_u32(8) as usize;
        let m = read_u32(12);
        let v = read_u32(16) as usize;
        if l == 0
            || l > MAX_LAYERS
            || !(2..=MAX_NGRAM as u32).contains(&m)
            || heads == 0
            || heads > (MAX_COLS as u32) / (m - 1)
            || l > layer_buf.len()
            || pad_token >= v as u32
            || !(2..=16_000_000).contains(&vocab_size)
        {
            return Err(Error::BadEngramHost);
        }
        let expected = 24 + 4 * l + 8 * l * m as usize + 4 * v;
        if bytes.len() != expected {
            return Err(Error::BadEngramHost);
        }
        let mut at = 24;
        for (i, slot) in layer_buf.iter_mut().take(l).enumerate() {
            *slot = read_u32(at + 4 * i);
        }
        at += 4 * l;
        let mut h = Host::blank(layer_buf[..l].to_vec(), m, heads, 0);
        for row in h.mult.iter_mut().take(l) {
            for slot in row.iter_mut().take(m as usize) {
                let value = i64::from_le_bytes(
                    bytes[at..at + 8]
                        .try_into()
                        .map_err(|_| Error::BadEngramHost)?,
                );
                if value <= 0 {
                    return Err(Error::BadEngramHost);
                }
                *slot = value;
                at += 8;
            }
        }
        if bytes.len() - at < 4 * v {
            return Err(Error::BadEngramHost);
        }
        h.map_bytes = Some(bytes[at..at + 4 * v].to_vec());
        for id in 0..v {
            let entry = u32::from_le_bytes([
                bytes[at + 4 * id],
                bytes[at + 4 * id + 1],
                bytes[at + 4 * id + 2],
                bytes[at + 4 * id + 3],
            ]);
            if entry >= 99_092 {
                return Err(Error::BadEngramHost);
            }
        }
        h.pad_id = h.src(pad_token);
        h.layout(vocab_size);
        Ok(h)
    }
}

/// The committed ids before `start` (last `keep_n`): the tail, then kept
/// leading rows of `pending`; null: unreachable
/// (`engram_host.zig:200  pub fn lookbackAt`). Fills `buf` and returns the
/// `(start, len)` of the kept slice.
#[must_use]
pub fn lookback_at(
    tail: &[u32],
    pos: u64,
    pending: Option<&[u32]>,
    start: u64,
    keep_n: usize,
    buf: &mut [u32],
) -> Option<(usize, usize)> {
    if start < pos {
        return None;
    }
    let k = (start - pos) as usize;
    let extra: &[u32] = match pending {
        Some(p) => p.get(..k)?,
        None => {
            if k == 0 {
                &[]
            } else {
                return None;
            }
        }
    };
    if tail.len() + extra.len() > buf.len() {
        return None;
    }
    buf[..tail.len()].copy_from_slice(tail);
    buf[tail.len()..tail.len() + extra.len()].copy_from_slice(extra);
    let m = tail.len() + extra.len();
    let n = m.min(keep_n);
    Some((m - n, n))
}

/// A slot's Engram tail after keeping `ids`: the last `keep_n` of tail + ids,
/// into `tail`; returns its new length (`engram_host.zig:213  pub fn tailAfter`).
pub fn tail_after(tail: &mut [u32], len: usize, keep_n: usize, ids: &[u32]) -> usize {
    let old = &tail[..len];
    let take = &ids[ids.len().saturating_sub(keep_n)..];
    let mut all = Vec::with_capacity(old.len() + take.len());
    all.extend_from_slice(old);
    all.extend_from_slice(take);
    let m = all.len();
    let k = m.min(keep_n);
    tail[..k].copy_from_slice(&all[m - k..]);
    k
}

/// Small primes, then Miller-Rabin with bases 2, 7, 61 (exact below 4.7e9)
/// (`engram_host.zig:235  pub fn isPrime`).
#[must_use]
pub fn is_prime(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    for p in [2u64, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37] {
        if n % p == 0 {
            return n == p;
        }
    }
    let mut d = n - 1;
    let mut r: u32 = 0;
    while d % 2 == 0 {
        r += 1;
        d /= 2;
    }
    for a in [2u64, 7, 61] {
        let mut x = pow_mod(a, d, n);
        if x == 1 || x == n - 1 {
            continue;
        }
        let mut ok = false;
        for _ in 1..r {
            x = ((u128::from(x) * u128::from(x)) % u128::from(n)) as u64;
            if x == n - 1 {
                ok = true;
                break;
            }
        }
        if !ok {
            return false;
        }
    }
    true
}

fn pow_mod(b0: u64, e0: u64, m: u64) -> u64 {
    let mut b = u128::from(b0 % m);
    let mut e = e0;
    let mut r: u128 = 1;
    let mm = u128::from(m);
    while e > 0 {
        if e & 1 == 1 {
            r = r * b % mm;
        }
        b = b * b % mm;
        e >>= 1;
    }
    r as u64
}

/// Synthetic rows: row `i`, value `j` =
/// `(((i * 2654435761 + j * 40503) % 511) - 255) / 1024`, exact in bf16, into
/// `out` (`engram_host.zig:258  pub fn indexRows`).
///
/// # Errors
/// [`Error::BadEngramOutput`] when `out` is shorter than `rows.len() * dim`.
pub fn index_rows(rows: &[i64], dim: usize, out: &mut [u16]) -> Result<(), Error> {
    if out.len() < rows.len() * dim {
        return Err(Error::BadEngramOutput);
    }
    for (r, &i) in rows.iter().enumerate() {
        for j in 0..dim {
            let raw = i
                .wrapping_mul(2_654_435_761)
                .wrapping_add((j as i64).wrapping_mul(40_503));
            let v = raw.rem_euclid(511) - 255;
            let f = v as f32 / 1024.0;
            out[r * dim + j] = (f.to_bits() >> 16) as u16;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: engram_host.zig:224 "an Engram warm's lookback at a draft
    /// before its window's keep is the window's tail after it". Deterministic
    /// xorshift replaces `std.Random.DefaultPrng`.
    #[test]
    fn engram_warm_lookback_matches_tail_after_keep() {
        let mut state: u64 = 56;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..500 {
            let keep_n = 3usize;
            let mut tail = [0u32; MAX_NGRAM];
            let len = (next() % (keep_n as u64 + 1)) as usize;
            for t in tail.iter_mut().take(len) {
                *t = next() as u32;
            }
            let mut pend = [0u32; 6];
            let pn = 1 + (next() % 6) as usize;
            for t in pend.iter_mut().take(pn) {
                *t = next() as u32;
            }
            let pos: u64 = 100 + next() % 51;
            let kept = (next() % pn as u64) as usize;
            let start = pos + kept as u64 + 1;
            let mut buf = [0u32; 2 * MAX_NGRAM + 64];
            let (at, n) = lookback_at(&tail[..len], pos, Some(&pend[..pn]), start, keep_n, &mut buf)
                .expect("lookback reachable");
            let before = &buf[at..at + n];
            let mut after = tail;
            let alen = tail_after(&mut after, len, keep_n, &pend[..kept + 1]);
            assert_eq!(before, &after[..alen]);
            let mut buf2 = [0u32; 2 * MAX_NGRAM + 64];
            let (at2, n2) =
                lookback_at(&after[..alen], start, None, start, keep_n, &mut buf2).unwrap();
            assert_eq!(before, &buf2[at2..at2 + n2]);
        }
    }

    /// Upstream: engram_host.zig:296 "the n-gram hashes: the reference
    /// NgramHasher on the release config and tokenizer
    /// (fixtures/engram-hash-ref.bin)".
    #[test]
    fn ngram_hashes_reference_hasher_on_release_config() {
        let fx = include_bytes!("../fixtures/engram-hash-ref.bin");
        let read_u32 =
            |at: usize| u32::from_le_bytes([fx[at], fx[at + 1], fx[at + 2], fx[at + 3]]);
        let read_i64 = |at: usize| -> i64 {
            i64::from_le_bytes(fx[at..at + 8].try_into().expect("eight"))
        };
        let l = read_u32(8) as usize;
        let m = read_u32(12) as usize;
        let v = read_u32(16) as usize;
        let mut at: usize = 24 + 4 * l + 8 * l * m;
        let mut map = vec![0u32; v];
        let used = read_u32(at) as usize;
        at += 4;
        for _ in 0..used {
            map[read_u32(at) as usize] = read_u32(at + 4);
            at += 8;
        }
        let mut file = Vec::new();
        file.extend_from_slice(&fx[0..24 + 4 * l + 8 * l * m]);
        for word in &map {
            file.extend_from_slice(&word.to_le_bytes());
        }
        let mut ids_buf = [0u32; MAX_LAYERS];
        let h = Host::load_legacy_fixture(&file, 8, 2, 16_000_000, &mut ids_buf).unwrap();
        assert_eq!(h.primes[0][0], 16_000_057);
        assert_eq!(h.primes[1][23], 16_000_889);
        assert_eq!(h.offsets[0][23], 368_005_705);
        let cases = read_u32(at) as usize;
        at += 4;
        for _ in 0..cases {
            let n = read_u32(at) as usize;
            let nb = read_u32(at + 4) as usize;
            at += 8;
            let ids: Vec<u32> = (0..n).map(|i| read_u32(at + 4 * i)).collect();
            at += 4 * n;
            let lb: Vec<u32> = (0..nb).map(|i| read_u32(at + 4 * i)).collect();
            at += 4 * nb;
            let mut got = vec![0i64; n * l * h.cols() as usize];
            h.hash(&ids, &lb, &mut got);
            for (i, g) in got.iter().enumerate() {
                assert_eq!(read_i64(at + 8 * i), *g);
            }
            at += 8 * got.len();
        }
        assert_eq!(at, fx.len());
        assert_eq!(h.head_shard(1, 2), [12, 12]);
        assert_eq!(h.head_shard(2, 3), [16, 8]);
        let ids = [5u32, 900, 77, 2, 128_000, 31, 31, 4096, 9];
        let look = [12u32, 7];
        for [rank, world] in [[0u32, 1u32], [1, 2], [2, 3]] {
            let sh = h.head_shard(rank, world);
            let mut hashes = vec![0i64; ids.len() * l * h.cols() as usize];
            let mut outs: Vec<Vec<i64>> = (0..l)
                .map(|_| vec![0i64; ids.len() * sh[1] as usize])
                .collect();
            h.shard_index_all(&ids, &look, rank, world, &mut hashes, &mut outs)
                .unwrap();
            for (li, &layer) in h.layer_ids.iter().enumerate() {
                let want = h.shard_index(&ids, &look, layer, rank, world).unwrap();
                assert_eq!(want, outs[li]);
            }
        }
        assert!(!is_prime(1));
        assert!(is_prime(16_000_057));
        assert!(!is_prime(16_000_059));
    }

    /// Port-added: synthetic index rows decode to exact BF16 values and a
    /// short output is refused.
    #[test]
    fn port_added_index_rows_and_short_output() {
        let mut out = [0u16; 4];
        index_rows(&[0, 1], 2, &mut out).unwrap();
        // row 0 j 0: (0 - 255) / 1024 = -0.2490234375 -> bf16 0xbe7f
        assert_eq!(out[0], (f32::to_bits(-255.0f32 / 1024.0) >> 16) as u16);
        assert_eq!(
            index_rows(&[0, 1], 2, &mut out[..3]),
            Err(Error::BadEngramOutput)
        );
    }

    /// Mirrors `engram_boundary_test.zig:5` "truncated legacy Engram metadata
    /// is rejected before reading fields".
    #[test]
    fn truncated_legacy_engram_metadata_is_rejected_before_reading_fields() {
        let mut b = [0u8; 24];
        b[0..8].copy_from_slice(b"DSV41EH1");
        b[8..12].copy_from_slice(&2u32.to_le_bytes());
        b[12..16].copy_from_slice(&4u32.to_le_bytes());
        b[16..20].copy_from_slice(&100u32.to_le_bytes());
        let mut ids = [0u32; 4];
        assert_eq!(
            Host::load_legacy_fixture(&b, 8, 2, 16_000_000, &mut ids),
            Err(Error::BadEngramHost)
        );
    }
}
