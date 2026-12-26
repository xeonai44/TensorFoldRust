//! DSpark host glue: block ids/positions, context rows, keyed params, the
//! Markov chain rule and candidate selection; drafts only ever propose.
//!
//! Port of `zig/src/families/deepseek_v41/draft/dspark.zig` (405 lines) and
//! its host test `dspark_test.zig` (adapted: deterministic portable PRNG in
//! place of `std.Random.DefaultPrng`). The Zig vector-lane loops (`@Vector(8)`)
//! are sequential per lane in Rust: each lane's summation order is unchanged,
//! so the bits agree (`dspark_test.zig`'s exactness check).
//! `candidateRows` runs its rows one after another instead of on threads
//! (the result per row is independent and unchanged).

use tensorfold_core::bf16_round;
use tensorfold_engine::sampling::exp;
use tensorfold_lanes::sampling::{choose, Sampling};

/// The drafter's dimensions from the checkpoint's config (`dspark_*` and
/// `sliding_window`).
///
/// Upstream: `dspark.zig:10  pub const Shape`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub block: u32,
    pub noise: u32,
    pub window: u32,
    pub rank: u32,
    pub hidden: u32,
    pub candidates: u32,
}

impl Default for Shape {
    fn default() -> Shape {
        Shape {
            block: 5,
            noise: 128799,
            window: 128,
            rank: 256,
            hidden: 4096,
            candidates: 64,
        }
    }
}

impl Shape {
    /// The context ring's rows: a power of two holding the window and the block.
    ///
    /// Upstream: `dspark.zig:19  ring`.
    #[must_use]
    pub fn ring(self) -> u32 {
        (self.window + self.block).next_power_of_two()
    }
}

/// Block ids `[anchor, noise x (n - 1)]` for one slot.
///
/// Upstream: `dspark.zig:25  pub fn blockIds`.
pub fn block_ids(s: Shape, anchor: u32, out: &mut [u32]) {
    out.fill(s.noise);
    if let Some(first) = out.first_mut() {
        *first = anchor;
    }
}

/// A slot's draft rows sit at `P .. P + n - 1` (P: the pending token's position).
///
/// Upstream: `dspark.zig:31  pub fn positions`.
pub fn positions(p: u64, out: &mut [u64]) {
    for (i, o) in out.iter_mut().enumerate() {
        *o = p + i as u64;
    }
}

/// The context a draft row sees: positions `first .. P - 1` (at most `window`,
/// not before `valid`), ring slots in order.
///
/// Upstream: `dspark.zig:36  pub const Context`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Context {
    pub first: u64,
    pub count: u32,
}

impl Context {
    /// Upstream: `dspark.zig:40  of`.
    #[must_use]
    pub fn of(s: Shape, p: u64, valid: u64) -> Context {
        let a = p.saturating_sub(u64::from(s.window)).max(valid);
        Context {
            first: a,
            count: if p > a { (p - a) as u32 } else { 0 },
        }
    }

    /// The ring slots of the context rows (the attention's "compressed"
    /// list), `-1` past them; `out.len` = window.
    ///
    /// Upstream: `dspark.zig:47  slots`.
    pub fn slots(self, s: Shape, out: &mut [i32]) {
        let ring = u64::from(s.ring());
        out.fill(-1);
        for (i, o) in out.iter_mut().take(self.count as usize).enumerate() {
            *o = ((self.first + i as u64) % ring) as i32;
        }
    }
}

/// The chain kernel's per-slot parameters: `(seed, POS0, top_k, sampled)` and
/// `(T, top_p, min_p)`.
///
/// Upstream: `dspark.zig:54  pub const Params`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Params {
    pub seed: u64,
    pub pos0: u64,
    pub top_k: u32,
    pub sampled: bool,
    pub temperature: f64,
    pub top_p: f64,
    pub min_p: f64,
}

impl Default for Params {
    fn default() -> Params {
        Params {
            seed: 0,
            pos0: 0,
            top_k: 0,
            sampled: false,
            temperature: 1.0,
            top_p: 1.0,
            min_p: 0.0,
        }
    }
}

impl Params {
    /// For a slot whose pending token sits at `p`: the first draft is the token
    /// at `p + 1`, keyed there.
    ///
    /// Upstream: `dspark.zig:63  of`.
    #[must_use]
    pub fn of(smp: Option<Sampling>, p: u64) -> Params {
        let Some(s) = smp else {
            return Params {
                pos0: p + 1,
                ..Params::default()
            };
        };
        if s.temperature <= 0.0 {
            return Params {
                pos0: p + 1,
                ..Params::default()
            };
        }
        Params {
            seed: s.seed & ((1u64 << 63) - 1),
            pos0: p + 1,
            top_k: s.top_k,
            sampled: true,
            temperature: s.temperature,
            top_p: s.top_p,
            min_p: s.min_p,
        }
    }

    /// Upstream: `dspark.zig:71  sampling`.
    #[must_use]
    pub fn sampling(self) -> Option<Sampling> {
        if !self.sampled {
            return None;
        }
        Some(Sampling {
            seed: self.seed,
            temperature: self.temperature,
            top_k: self.top_k,
            top_p: self.top_p,
            min_p: self.min_p,
        })
    }
}

/// bf16 bits as fp32 (exact: the low 16 bits are zero).
///
/// Upstream: `dspark.zig:76  pub fn bf16`.
#[must_use]
pub fn bf16(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Round to nearest even to bf16 bits.
///
/// Upstream: `dspark.zig:80  pub const toBf16`.
#[must_use]
pub fn to_bf16(v: f32) -> u16 {
    bf16_round::bits(v)
}

/// The Markov head's tables (bf16 `[V, rank]`) and the confidence head's
/// projection (fp32 `[hidden + rank]`).
///
/// Upstream: `dspark.zig:83  pub const Markov`.
#[derive(Clone, Copy, Debug)]
pub struct Markov<'a> {
    /// `markov_head.embed`
    pub w1: &'a [u16],
    /// `markov_head.head`
    pub w2: &'a [u16],
    pub rank: u32,
    pub conf: Option<&'a [f32]>,
}

impl Markov<'_> {
    /// `markov_w2[id] . markov_w1[prev]` (bf16 products, fp32 sum).
    ///
    /// Upstream: `dspark.zig:91  bias`.
    #[must_use]
    pub fn bias(&self, prev: u32, id: u32) -> f32 {
        let rank = self.rank as usize;
        let a = &self.w1[prev as usize * rank..][..rank];
        let b = &self.w2[id as usize * rank..][..rank];
        let mut acc = 0.0f32;
        for (&x, &y) in a.iter().zip(b) {
            acc += bf16(x) * bf16(y);
        }
        acc
    }

    /// sigmoid(`w_conf . [h ; markov_w1[prev]]`).
    ///
    /// Upstream: `dspark.zig:99  confidence`.
    #[must_use]
    pub fn confidence(&self, hid: &[f32], prev: u32) -> f32 {
        if self.conf.is_none() {
            return 0.5;
        }
        let cw = self.conf.unwrap_or(&[]);
        let mut acc = 0.0f32;
        for (&h, &w) in hid.iter().zip(&cw[..hid.len()]) {
            acc += h * w;
        }
        self.confidence_after(acc, hid.len(), prev)
    }

    /// Each row's hidden confidence part `w_conf[0..d] . h`, rows in vector
    /// lanes, each in index order: same bits.
    ///
    /// Upstream: `dspark.zig:107  hidDots`.
    pub fn hid_dots(&self, hid: &[f32], rows: usize, out: &mut [f32]) {
        let cw = self.conf.unwrap_or(&[]);
        if rows == 0 {
            return;
        }
        let d = hid.len() / rows;
        for (r, o) in out.iter_mut().take(rows).enumerate() {
            let row = &hid[r * d..][..d];
            let mut acc = 0.0f32;
            for (&h, &w) in row.iter().zip(cw) {
                acc += h * w;
            }
            *o = acc;
        }
    }

    /// A confidence from its hidden part (`hidDots`): the Markov part after
    /// `prev` added in order, then the sigmoid.
    ///
    /// Upstream: `dspark.zig:127  confidenceAfter`.
    #[must_use]
    pub fn confidence_after(&self, hid_part: f32, d: usize, prev: u32) -> f32 {
        let Some(cw) = self.conf else {
            return 0.5;
        };
        let rank = self.rank as usize;
        let mut acc = hid_part;
        let me = &self.w1[prev as usize * rank..][..rank];
        for (&x, &w) in me.iter().zip(&cw[d..][..rank]) {
            acc += bf16(x) * w;
        }
        (1.0 / (1.0 + exp(-f64::from(acc)))) as f32
    }
}

/// `z = base + Markov bias after prev` (`-inf` where id < 0); candidates in
/// vector lanes, each in rank order: same bits.
///
/// Upstream: `dspark.zig:141  pub fn markovZ`.
pub fn markov_z(m: &Markov<'_>, ids: &[i32], base: &[f32], prev: u32, z: &mut [f32]) {
    let rank = m.rank as usize;
    let a = &m.w1[prev as usize * rank..][..rank];
    for (j, &id) in ids.iter().enumerate() {
        if id < 0 {
            z[j] = f32::NEG_INFINITY;
            continue;
        }
        let row = &m.w2[id as usize * rank..][..rank];
        let mut acc = 0.0f32;
        for (&x, &y) in a.iter().zip(row) {
            acc += bf16(x) * bf16(y);
        }
        z[j] = base[j] + acc;
    }
}

/// The first of (value desc, id asc) among live candidates.
///
/// Upstream: `dspark.zig:166  pub fn greedy`.
#[must_use]
pub fn greedy(ids: &[i32], z: &[f32]) -> Option<u32> {
    let mut best: Option<usize> = None;
    for (i, (&id, &v)) in ids.iter().zip(z).enumerate() {
        if id < 0 {
            continue;
        }
        match best {
            Some(b) => {
                if v > z[b] || (v == z[b] && id < ids[b]) {
                    best = Some(i);
                }
            }
            None => best = Some(i),
        }
    }
    best.map(|b| ids[b] as u32)
}

/// Sampler refusals (upstream's inferred error set: `MismatchedSamplingInputs`,
/// `NoAllowedToken`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    MismatchedSamplingInputs,
    NoAllowedToken,
    Candidates,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::MismatchedSamplingInputs => "MismatchedSamplingInputs",
            Error::NoAllowedToken => "NoAllowedToken",
            Error::Candidates => "Candidates",
        })
    }
}

impl std::error::Error for Error {}

impl From<tensorfold_lanes::sampling::SamplingError> for Error {
    fn from(e: tensorfold_lanes::sampling::SamplingError) -> Self {
        match e {
            tensorfold_lanes::sampling::SamplingError::MismatchedSamplingInputs => {
                Error::MismatchedSamplingInputs
            }
            tensorfold_lanes::sampling::SamplingError::NoAllowedToken => Error::NoAllowedToken,
        }
    }
}

/// The keyed choice over a row's live candidates (greedy when `s` is null).
///
/// Upstream: `dspark.zig:178  pub fn pick`.
///
/// # Errors
/// The sampler's refusal; [`Error::NoAllowedToken`] when there is no live
/// candidate under sampling.
pub fn pick(
    ids: &[i32],
    z: &[f32],
    position: u64,
    s: Option<Sampling>,
) -> Result<Option<u32>, Error> {
    let Some(smp) = s else {
        return Ok(greedy(ids, z));
    };
    let mut vals: Vec<f64> = Vec::new();
    let mut live: Vec<u64> = Vec::new();
    for (&id, &v) in ids.iter().zip(z) {
        if id >= 0 {
            vals.push(f64::from(v));
            live.push(id as u64);
        }
    }
    if live.is_empty() {
        return Ok(None);
    }
    Ok(Some(choose(&vals, &live, position, smp)? as u32))
}

/// One slot's chain: candidates `ids` / base logits `base` `[n][c]` -> drafts
/// and confidences `[n]`.
///
/// Upstream: `dspark.zig:193  pub fn chain`.
///
/// # Errors
/// The sampler's refusal.
#[allow(clippy::too_many_arguments)]
pub fn chain(
    m: &Markov<'_>,
    ids: &[i32],
    base: &[f32],
    c: usize,
    anchor: u32,
    params: Params,
    hid: Option<&[f32]>,
    drafts: &mut [u32],
    conf: &mut [f32],
) -> Result<(), Error> {
    let mut z = vec![0.0f32; c];
    let d = hid.map_or(0, |h| h.len() / drafts.len());
    // every row's hidden part of its confidence at once (it does not depend on the chain)
    let mut hp = vec![0.0f32; drafts.len()];
    if let Some(h) = hid {
        if m.conf.is_some() {
            m.hid_dots(&h[..d * drafts.len()], drafts.len(), &mut hp);
        }
    }
    let mut prev = anchor;
    for i in 0..drafts.len() {
        let row_ids = &ids[i * c..][..c];
        markov_z(m, row_ids, &base[i * c..][..c], prev, &mut z);
        let tok = pick(row_ids, &z, params.pos0 + i as u64, params.sampling())?.unwrap_or(prev);
        conf[i] = if hid.is_some() {
            m.confidence_after(hp[i], d, prev)
        } else {
            0.5
        };
        drafts[i] = tok;
        prev = tok;
    }
    Ok(())
}

/// The chain over the whole vocabulary (the release's rule): each draft the
/// keyed pick of `base + bias(prev)`.
///
/// Upstream: `dspark.zig:213  pub fn chainFull`.
///
/// # Errors
/// The sampler's refusal.
#[allow(clippy::too_many_arguments)]
pub fn chain_full(
    m: &Markov<'_>,
    logits: &[f32],
    v: usize,
    anchor: u32,
    params: Params,
    hid: Option<&[f32]>,
    drafts: &mut [u32],
    conf: &mut [f32],
) -> Result<(), Error> {
    let d = hid.map_or(0, |h| h.len() / drafts.len());
    let ids: Vec<i32> = (0..v as i32).collect();
    let mut z = vec![0.0f32; v];
    let mut prev = anchor;
    for i in 0..drafts.len() {
        for ((o, &b), id) in z.iter_mut().zip(&logits[i * v..][..v]).zip(0..) {
            *o = b + m.bias(prev, id as u32);
        }
        let tok = pick(&ids, &z, params.pos0 + i as u64, params.sampling())?.unwrap_or(prev);
        conf[i] = match hid {
            Some(h) => m.confidence(&h[i * d..][..d], prev),
            None => 0.5,
        };
        drafts[i] = tok;
        prev = tok;
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
struct Ranked {
    value: f32,
    id: u32,
}

fn ranked_before(a: Ranked, b: Ranked) -> bool {
    a.value > b.value || (a.value == b.value && a.id < b.id)
}

/// A row's best `ids.len` by (value desc, id asc) as token ids (`id0`: first
/// column), bounded selection, no full sort.
///
/// Upstream: `dspark.zig:237  pub fn candidates`.
///
/// # Errors
/// None upstream; kept as a result for parity with the allocator-free port.
pub fn candidates(
    logits: &[f32],
    id0: u32,
    ids: &mut [i32],
    vals: &mut [f32],
) -> Result<(), Error> {
    let k = ids.len().min(logits.len());
    let mut best = vec![Ranked { value: 0.0, id: 0 }; k];
    candidates_with(&mut best, logits, id0, ids, vals);
    Ok(())
}

/// The most candidates a row keeps on `candidateRows`' threads.
///
/// Upstream: `dspark.zig:244  pub const max_candidates`.
pub const MAX_CANDIDATES: usize = 256;

/// `candidates` of `ids.len / k` rows of `logits` (row r at r * `v`), past the
/// first on threads of their own upstream; sequential here (same per-row bits).
///
/// Upstream: `dspark.zig:247  pub fn candidateRows`.
///
/// # Errors
/// [`Error::Candidates`] when `k` is 0 or past [`MAX_CANDIDATES`], or the
/// slices are not whole rows.
pub fn candidate_rows(
    logits: &[f32],
    v: usize,
    k: usize,
    ids: &mut [i32],
    vals: &mut [f32],
) -> Result<(), Error> {
    if k == 0 || k > MAX_CANDIDATES {
        return Err(Error::Candidates);
    }
    let rows = ids.len() / k;
    if ids.len() != rows * k || vals.len() != ids.len() || v.checked_mul(rows).is_none_or(|n| n > logits.len()) {
        return Err(Error::Candidates);
    }
    for r in 0..rows {
        let lg = &logits[r * v..][..v];
        let mut best = vec![Ranked { value: 0.0, id: 0 }; k.min(v)];
        candidates_with(
            &mut best,
            lg,
            0,
            &mut ids[r * k..][..k],
            &mut vals[r * k..][..k],
        );
    }
    Ok(())
}

/// `candidates` with the ranked list in `best` (`min(ids.len, logits.len)` entries).
///
/// Upstream: `dspark.zig:264  fn candidatesWith`.
fn candidates_with(best: &mut [Ranked], logits: &[f32], id0: u32, ids: &mut [i32], vals: &mut [f32]) {
    let k = best.len();
    let mut n = 0usize;
    for (i, &value) in logits.iter().enumerate() {
        take(best, &mut n, value, i);
    }
    for ((o, v), r) in ids[..k].iter_mut().zip(vals[..k].iter_mut()).zip(best[..k].iter()) {
        *o = (r.id + id0) as i32;
        *v = r.value;
    }
    for o in ids[k..].iter_mut() {
        *o = -1;
    }
    for v in vals[k..].iter_mut() {
        *v = f32::NEG_INFINITY;
    }
}

/// Value `v` of id `i` into the ranked list `best` holding `n` (full at
/// `best.len`: only one ranked before its last).
///
/// Upstream: `dspark.zig:309  inline fn take`.
fn take(best: &mut [Ranked], n: &mut usize, v: f32, i: usize) {
    let k = best.len();
    let r = Ranked {
        value: v,
        id: i as u32,
    };
    if *n == k {
        if k == 0 || !ranked_before(r, best[k - 1]) {
            return;
        }
        *n -= 1;
    }
    let mut j = *n;
    while j > 0 && ranked_before(r, best[j - 1]) {
        best[j] = best[j - 1];
        j -= 1;
    }
    best[j] = r;
    *n += 1;
}

/// `window = [pending, d_1 .. d_k]`, `chosen = the target's choice after each
/// row` -> drafts kept.
///
/// Upstream: `dspark.zig:381  pub fn accept`.
#[must_use]
pub fn accept(window: &[u32], chosen: &[u32]) -> usize {
    if window.is_empty() {
        return 0;
    }
    let mut a = 0usize;
    for (&d, &c) in window[1..].iter().zip(&chosen[..window.len() - 1]) {
        if d != c {
            break;
        }
        a += 1;
    }
    a
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Adapted deterministic generator in place of Zig's `std.Random.DefaultPrng`.
    struct Prng(u64);

    impl Prng {
        fn new(seed: u64) -> Prng {
            Prng(seed)
        }
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }
        fn int_range_at_most(&mut self, lo: i32, hi: i32) -> i32 {
            let span = (hi - lo + 1) as u64;
            lo + (self.next() % span) as i32
        }
        fn unit(&mut self) -> f64 {
            ((self.next() >> 11) as f64) / f64::from(1u32 << 21) * 2.0 - 1.0
        }
        /// A roughly normal draw (sum of uniforms), finite.
        fn float_norm(&mut self) -> f32 {
            let mut s = 0.0f64;
            for _ in 0..12 {
                s += self.unit();
            }
            s as f32
        }
    }

    /// Adapted: `dspark.zig:289` (same property; sequential rows).
    #[test]
    fn candidates_of_several_rows_equals_each_row_alone() {
        let mut prng = Prng::new(4106);
        let v = 3001;
        let rows = 7;
        let mut logits = vec![0.0f32; rows * v];
        for (i, x) in logits.iter_mut().enumerate() {
            *x = if (i / v) % 2 == 0 {
                prng.int_range_at_most(-9, 9) as f32
            } else {
                prng.float_norm()
            };
        }
        let mut ids = vec![0i32; rows * 64];
        let mut vals = vec![0.0f32; rows * 64];
        candidate_rows(&logits, v, 64, &mut ids, &mut vals).unwrap();
        for r in 0..rows {
            let mut one = vec![0i32; 64];
            let mut ov = vec![0.0f32; 64];
            candidates(&logits[r * v..][..v], 0, &mut one, &mut ov).unwrap();
            assert_eq!(one, ids[r * 64..][..64]);
            assert_eq!(ov, vals[r * 64..][..64]);
        }
    }

    /// Adapted: `dspark.zig:323` (same property; portable PRNG).
    #[test]
    fn candidates_the_bounded_selection_equals_the_first_k_of_a_full_sort_ties_by_id() {
        let mut prng = Prng::new(4101);
        let logits: Vec<f32> = (0..5000)
            .map(|_| prng.int_range_at_most(-40, 40) as f32)
            .collect();
        let mut all: Vec<Ranked> = logits
            .iter()
            .enumerate()
            .map(|(i, &v)| Ranked {
                value: v,
                id: i as u32,
            })
            .collect();
        // stable insertion sort by ranked_before (same order as Zig's pdq here)
        for i in 1..all.len() {
            let x = all[i];
            let mut j = i;
            while j > 0 && ranked_before(x, all[j - 1]) {
                all[j] = all[j - 1];
                j -= 1;
            }
            all[j] = x;
        }
        for k in [1usize, 3, 64, 200] {
            let mut ids = vec![0i32; 256];
            let mut vals = vec![0.0f32; 256];
            candidates(&logits, 7, &mut ids[..k + 2], &mut vals[..k + 2]).unwrap();
            for (r, (&i, &v)) in all[..k].iter().zip(ids[..k].iter().zip(vals[..k].iter())) {
                assert_eq!((r.id + 7) as i32, i);
                assert_eq!(r.value, v);
            }
        }
        let mut ids = vec![0i32; 4];
        let mut vals = vec![0.0f32; 4];
        candidates(&[1.0, 3.0, 3.0], 10, &mut ids, &mut vals).unwrap();
        assert_eq!(ids, [11, 12, 10, -1]);
    }

    /// Adapted: `dspark.zig:350` (same property; portable PRNG).
    #[test]
    fn candidates_rows_with_nan_infinities_and_long_ties_equal_a_stable_full_sort_whatever_their_length() {
        let mut prng = Prng::new(4102);
        for case in 0..60usize {
            let len = 1 + (prng.next() % 3000) as usize;
            let logits: Vec<f32> = (0..len)
                .map(|_| match prng.next() % 40 {
                    0 => f32::NAN,
                    1 => f32::INFINITY,
                    2 => f32::NEG_INFINITY,
                    _ => {
                        if case % 3 == 0 {
                            prng.int_range_at_most(-3, 3) as f32
                        } else {
                            prng.float_norm()
                        }
                    }
                })
                .collect();
            // the reference: the scalar bounded selection, value by value
            let k = 64usize.min(len);
            let mut want = vec![Ranked { value: 0.0, id: 0 }; k];
            let mut n = 0usize;
            for (i, &v) in logits.iter().enumerate() {
                take(&mut want, &mut n, v, i);
            }
            let mut ids = vec![0i32; 64];
            let mut vals = vec![0.0f32; 64];
            candidates(&logits, 3, &mut ids, &mut vals).unwrap();
            for (r, (&i, &v)) in want[..k].iter().zip(ids[..k].iter().zip(vals[..k].iter())) {
                assert_eq!((r.id + 3) as i32, i);
                assert_eq!(r.value.to_bits(), v.to_bits());
            }
        }
    }

    /// Mirrors `dspark.zig:390  test "the context ring and the block's ids"`.
    #[test]
    fn the_context_ring_and_the_blocks_ids() {
        let s = Shape::default();
        assert_eq!(s.ring(), 256);
        let c = Context::of(s, 300, 0);
        assert_eq!(c.first, 172);
        assert_eq!(c.count, 128);
        let mut sl = [0i32; 128];
        c.slots(s, &mut sl);
        assert_eq!(sl[0], 172);
        assert_eq!(sl[127], 299 % 256);
        assert_eq!(Context::of(s, 10, 10).count, 0);
        let mut ids = [0u32; 5];
        block_ids(s, 42, &mut ids);
        assert_eq!(ids, [42, 128799, 128799, 128799, 128799]);
        assert_eq!(accept(&[1, 5, 6, 9], &[5, 6, 7, 8]), 2);
    }

    fn reference_bias(m: &Markov<'_>, prev: u32, id: u32) -> f32 {
        let rank = m.rank as usize;
        let a = &m.w1[prev as usize * rank..][..rank];
        let b = &m.w2[id as usize * rank..][..rank];
        let mut acc = 0.0f32;
        for (&x, &y) in a.iter().zip(b) {
            acc += bf16(x) * bf16(y);
        }
        acc
    }

    fn reference_confidence(m: &Markov<'_>, hid: &[f32], prev: u32) -> f32 {
        let Some(cw) = m.conf else {
            return 0.5;
        };
        let mut acc = 0.0f32;
        for (&h, &w) in hid.iter().zip(cw) {
            acc += h * w;
        }
        let rank = m.rank as usize;
        let me = &m.w1[prev as usize * rank..][..rank];
        for (&x, &w) in me.iter().zip(&cw[hid.len()..][..rank]) {
            acc += bf16(x) * w;
        }
        (1.0 / (1.0 + exp(-f64::from(acc)))) as f32
    }

    /// Mirrors `dspark_test.zig:26  test "the chain's lanes: markovZ and the confidences bit for bit the one-at-a-time sums (the served shape and ragged ones)"`.
    #[test]
    fn the_chains_lanes_markov_z_and_the_confidences_bit_for_bit_the_one_at_a_time_sums() {
        let mut prng = Prng::new(0x4101_5eed);
        let vocab = 700usize;
        for (rank, c, d_all) in [(256usize, 64usize, 4096usize), (256, 64, 5120), (13, 21, 37), (1, 1, 1)] {
            let w1: Vec<u16> = (0..vocab * rank)
                .map(|_| to_bf16(prng.float_norm() * 0.3))
                .collect();
            let w2: Vec<u16> = (0..vocab * rank)
                .map(|_| to_bf16(prng.float_norm() * 0.3))
                .collect();
            let cw: Vec<f32> = (0..d_all + rank)
                .map(|_| prng.float_norm() * 0.05)
                .collect();
            let m = Markov {
                w1: &w1,
                w2: &w2,
                rank: rank as u32,
                conf: Some(&cw),
            };
            let n = 5usize;
            let mut ids = vec![0i32; n * c];
            for (i, x) in ids.iter_mut().enumerate() {
                *x = if i % 9 == 4 {
                    -1
                } else {
                    (prng.next() % vocab as u64) as i32
                };
            }
            let base: Vec<f32> = (0..n * c).map(|_| prng.float_norm() * 4.0).collect();
            let hid: Vec<f32> = (0..n * d_all)
                .map(|_| bf16(to_bf16(prng.float_norm())))
                .collect();
            let mut z = vec![0.0f32; c];
            for _ in 0..8 {
                let prev = (prng.next() % vocab as u64) as u32;
                for i in 0..n {
                    markov_z(
                        &m,
                        &ids[i * c..][..c],
                        &base[i * c..][..c],
                        prev,
                        &mut z,
                    );
                    for ((&id, &b), &got) in ids[i * c..][..c].iter().zip(&base[i * c..][..c]).zip(&z) {
                        let want = if id < 0 {
                            f32::NEG_INFINITY
                        } else {
                            b + reference_bias(&m, prev, id as u32)
                        };
                        assert_eq!(want.to_bits(), got.to_bits());
                    }
                }
                for i in 0..n {
                    let want = reference_confidence(&m, &hid[i * d_all..][..d_all], prev);
                    let got = m.confidence(&hid[i * d_all..][..d_all], prev);
                    assert_eq!(want.to_bits(), got.to_bits());
                }
            }
            for sampled in [false, true] {
                let params = if sampled {
                    Params {
                        seed: 77,
                        pos0: 1000,
                        sampled: true,
                        temperature: 0.7,
                        top_p: 0.9,
                        top_k: 20,
                        min_p: 0.0,
                    }
                } else {
                    Params {
                        pos0: 1000,
                        ..Params::default()
                    }
                };
                let mut drafts = [0u32; 5];
                let mut conf = [0.0f32; 5];
                chain(
                    &m,
                    &ids,
                    &base,
                    c,
                    3,
                    params,
                    Some(&hid),
                    &mut drafts,
                    &mut conf,
                )
                .unwrap();
                let mut prev = 3u32;
                for i in 0..n {
                    let row = &ids[i * c..][..c];
                    for ((&id, &b), o) in row.iter().zip(&base[i * c..][..c]).zip(z.iter_mut()) {
                        *o = if id < 0 {
                            f32::NEG_INFINITY
                        } else {
                            b + reference_bias(&m, prev, id as u32)
                        };
                    }
                    let tok = pick(row, &z, params.pos0 + i as u64, params.sampling())
                        .unwrap()
                        .unwrap_or(prev);
                    assert_eq!(tok, drafts[i]);
                    let want = reference_confidence(&m, &hid[i * d_all..][..d_all], prev);
                    assert_eq!(want.to_bits(), conf[i].to_bits());
                    prev = tok;
                }
            }
        }
    }
}
