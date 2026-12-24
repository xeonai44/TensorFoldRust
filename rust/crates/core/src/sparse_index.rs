//! A sparse-attention indexer's key selection in float64, for any model's
//! policy: the reference its kernels follow.
//!
//! Port of `zig/src/core/sparse_index.zig` (298 lines). The port drops the
//! allocator arguments: selections and intermediate rows own their storage
//! (`Vec`), and `Selection::deinit` is no longer needed. Policies borrow
//! slices, as upstream's `Query` and `Keys` do.

use crate::nvfp4_store::{self, Format, GROUP};

/// The activation on each head's dot product before heads are combined
/// (upstream sparse_index.zig:6 Phi).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Phi {
    #[default]
    Relu,
    Identity,
}

/// How heads combine into one score (upstream sparse_index.zig:8 Reduce).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Reduce {
    #[default]
    Sum,
    Max,
}

/// A block's summary key from its keys (each key first scaled to unit RMS
/// when `norm_first`) (upstream sparse_index.zig:10 Summary).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Summary {
    #[default]
    Mean,
    Max,
    First,
    Last,
}

/// What a later layer takes from the layer that selected (upstream
/// sparse_index.zig:12 Reuse).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Reuse {
    None,
    #[default]
    Final,
    Pool,
}

/// The keys block summaries average: the original keys, or the token keys
/// as stored (`keys_nvfp4` read back) (upstream sparse_index.zig:14
/// SummaryInput).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SummaryInput {
    Original,
    #[default]
    Stored,
}

/// The selection policy (upstream sparse_index.zig:16 Policy).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Policy {
    /// Tokens selected a query.
    pub topk: usize,
    /// Keys a block summary covers; 1: one stage, no summaries.
    pub block: usize,
    /// Blocks the first stage keeps; 0: all.
    pub pool_blocks: usize,
    /// The first keys, always attended.
    pub sink: usize,
    /// The most recent keys (the query's own included), always attended.
    pub local: usize,
    /// Sink and local keys count inside `topk` (else they come on top).
    pub mandatory_in_topk: bool,
    /// A model rule: a query whose keys all fit the budget attends every key,
    /// unscored.
    pub dense: bool,
    pub phi: Phi,
    pub reduce: Reduce,
    pub summary: Summary,
    /// Summaries average unit-RMS keys.
    pub norm_first: bool,
    /// The last, incomplete block is summarised from the keys it has (else
    /// left out).
    pub open_block: bool,
    /// Index key heads a key row holds; query head `h` reads key head
    /// `h / (heads / key_heads)`.
    pub key_heads: usize,
    /// Times every score.
    pub scale: f64,
    /// Token keys scored as stored in NVFP4 and read back (`None`: as given).
    pub keys_nvfp4: Option<Format>,
    /// The same for the queries.
    pub queries_nvfp4: Option<Format>,
    /// Each block summary stored in NVFP4 and read back before scoring.
    pub summary_nvfp4: Option<Format>,
    /// Summaries from the original keys or from the stored token keys.
    pub summary_input: SummaryInput,
}

impl Default for Policy {
    fn default() -> Policy {
        Policy {
            topk: 0,
            block: 1,
            pool_blocks: 0,
            sink: 0,
            local: 0,
            mandatory_in_topk: false,
            dense: false,
            phi: Phi::default(),
            reduce: Reduce::default(),
            summary: Summary::default(),
            norm_first: false,
            open_block: true,
            key_heads: 1,
            scale: 1.0,
            keys_nvfp4: None,
            queries_nvfp4: None,
            summary_nvfp4: None,
            summary_input: SummaryInput::default(),
        }
    }
}

/// The selections' refusals (upstream's error set: policy, foreign pool,
/// NVFP4's NaN, and `check`'s four).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadPolicy,
    ForeignPool,
    #[allow(non_camel_case_types)]
    NaN,
    Unsorted,
    Future,
    MissingMandatory,
    OverBudget,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadPolicy => "BadPolicy",
            Error::ForeignPool => "ForeignPool",
            Error::NaN => "NaN",
            Error::Unsorted => "Unsorted",
            Error::Future => "Future",
            Error::MissingMandatory => "MissingMandatory",
            Error::OverBudget => "OverBudget",
        })
    }
}

impl std::error::Error for Error {}

impl std::convert::From<nvfp4_store::Error> for Error {
    fn from(e: nvfp4_store::Error) -> Error {
        match e {
            nvfp4_store::Error::NaN => Error::NaN,
        }
    }
}

/// The first stage's blocks for keys `0..t`: the open (incomplete) last one
/// only when `open_block` (upstream sparse_index.zig:38 blocks).
pub fn blocks(p: Policy, t: usize) -> usize {
    if p.open_block {
        (t + p.block) / p.block
    } else {
        (t + 1) / p.block
    }
}

/// One query position's index heads `[heads, dim]` and optional per-head
/// weights (upstream sparse_index.zig:43 Query).
#[derive(Clone, Copy, Debug)]
pub struct Query<'a> {
    pub q: &'a [f64],
    pub heads: usize,
    pub weights: Option<&'a [f64]>,
    pub layer: u32,
    pub seq: u64,
}

impl<'a> Query<'a> {
    /// A query with no weights, layer 0 and sequence 0 (upstream's defaults).
    pub fn new(q: &'a [f64], heads: usize) -> Query<'a> {
        Query {
            q,
            heads,
            weights: None,
            layer: 0,
            seq: 0,
        }
    }
}

/// Index keys `[n, dim]`, position `i` at row `i` (upstream
/// sparse_index.zig:46 Keys).
#[derive(Clone, Copy, Debug)]
pub struct Keys<'a> {
    pub k: &'a [f64],
    pub dim: usize,
}

/// The larger of `a` and `b`, NaN kept (as the kernels' `(b > a || b != b)
/// ? b : a`) (upstream sparse_index.zig:49 larger).
fn larger(a: f64, b: f64) -> f64 {
    if b > a || b.is_nan() { b } else { a }
}

/// `scale * sum` (or `max`) over heads of `w_h * phi(q_h . its key head)`;
/// NaN propagates through phi and max (upstream sparse_index.zig:54 score).
pub fn score(p: Policy, q: Query<'_>, key: &[f64]) -> f64 {
    let dim = key.len() / p.key_heads;
    let group = q.heads / p.key_heads;
    let mut acc: f64 = if p.reduce == Reduce::Max {
        f64::NEG_INFINITY
    } else {
        0.0
    };
    for h in 0..q.heads {
        let mut dot: f64 = 0.0;
        let qh = &q.q[h * dim..][..dim];
        let kh = &key[(h / group) * dim..][..dim];
        for (&a, &b) in qh.iter().zip(kh.iter()) {
            dot += a * b;
        }
        if p.phi == Phi::Relu && dot < 0.0 {
            dot = 0.0;
        }
        let w = q.weights.map(|ws| ws[h]).unwrap_or(1.0);
        acc = if p.reduce == Reduce::Max {
            larger(acc, w * dot)
        } else {
            acc + w * dot
        };
    }
    acc * p.scale
}

/// The scores' one order, core's and the kernels': any NaN above +inf, -0
/// equal to +0 (upstream sparse_index.zig:69 above).
pub fn above(a: f64, b: f64) -> bool {
    if a.is_nan() {
        return !b.is_nan();
    }
    !b.is_nan() && a > b
}

fn same(a: f64, b: f64) -> bool {
    a == b || (a.is_nan() && b.is_nan())
}

#[derive(Clone, Copy, Debug)]
struct Scored {
    pos: u32,
    s: f64,
}

/// Higher score first (in `above`'s order); on equal scores the lower
/// position (upstream sparse_index.zig:81 before).
fn before(a: Scored, b: Scored) -> bool {
    above(a.s, b.s) || (same(a.s, b.s) && a.pos < b.pos)
}

fn cmp_scored(a: &Scored, b: &Scored) -> std::cmp::Ordering {
    if before(*a, *b) {
        std::cmp::Ordering::Less
    } else if before(*b, *a) {
        std::cmp::Ordering::Greater
    } else {
        std::cmp::Ordering::Equal
    }
}

/// The positions query `t` of layer `owner` attends and its first stage's
/// kept candidates (for reuse), both ascending (upstream
/// sparse_index.zig:86 Selection).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Selection {
    pub keys: Vec<u32>,
    pub pool: Vec<u32>,
    pub t: usize,
    pub owner: u32,
    /// The sequence (stream) whose keys it picked: a pool never crosses into
    /// another.
    pub seq: u64,
}

fn mandatory(p: Policy, t: usize, i: usize) -> bool {
    i < p.sink || i + p.local > t
}

/// Block `b`'s summary over positions `[b * block, min((b + 1) * block,
/// t + 1))` into `out`; NaN propagates (upstream sparse_index.zig:104
/// summarise).
///
/// # Panics
/// When `out` is not one key wide (upstream's matching slice walk traps).
pub fn summarise(p: Policy, keys: Keys<'_>, b: usize, t: usize, out: &mut [f64]) {
    assert_eq!(out.len(), keys.dim);
    let lo = b * p.block;
    let hi = (lo + p.block).min(t + 1);
    out.fill(if p.summary == Summary::Max {
        f64::NEG_INFINITY
    } else {
        0.0
    });
    for i in lo..hi {
        let k = &keys.k[i * keys.dim..][..keys.dim];
        let mut r: f64 = 1.0;
        if p.norm_first {
            let mut ss: f64 = 0.0;
            for &v in k {
                ss += v * v;
            }
            r = if ss > 0.0 {
                1.0 / (ss / keys.dim as f64).sqrt()
            } else if ss == 0.0 {
                0.0
            } else {
                ss
            };
        }
        let take = match p.summary {
            Summary::First => i == lo,
            Summary::Last => i + 1 == hi,
            _ => true,
        };
        if take {
            for (o, &v) in out.iter_mut().zip(k.iter()) {
                *o = if p.summary == Summary::Max {
                    larger(*o, v * r)
                } else {
                    *o + v * r
                };
            }
        }
    }
    if p.summary == Summary::Mean {
        let n = (hi - lo) as f64;
        for o in out.iter_mut() {
            *o /= n;
        }
    }
}

/// The most keys a selection at `t` may hold: `topk`, with the mandatory
/// keys inside it or on top (upstream sparse_index.zig:131 budget).
pub fn budget(p: Policy, t: usize) -> usize {
    let mut m: usize = 0;
    for i in 0..=t {
        if mandatory(p, t, i) {
            m += 1;
        }
    }
    if p.mandatory_in_topk {
        p.topk.max(m)
    } else {
        p.topk + m
    }
}

/// Every block fits the first stage's pool, the open one included (or there
/// is none): the stage keeps every key (upstream sparse_index.zig:138
/// fitsPool).
fn fits_pool(p: Policy, t: usize) -> bool {
    (p.pool_blocks == 0 || blocks(p, t) <= p.pool_blocks)
        && (p.open_block || (t + 1) % p.block == 0)
}

/// Rows of `x` (`width` wide) stored as NVFP4 under `f` and read back
/// (upstream sparse_index.zig:143 rounded).
fn rounded(f: Format, x: &[f64], width: usize) -> Result<Vec<f64>, Error> {
    if width % GROUP != 0 {
        return Err(Error::BadPolicy);
    }
    let mut out = vec![0.0f64; x.len()];
    let mut row = vec![0f32; width];
    let mut codes = vec![0u8; width / 2];
    let mut scales = vec![0u8; width / GROUP];
    for i in 0..x.len() / width {
        for (y, &v) in row.iter_mut().zip(x[i * width..][..width].iter()) {
            *y = v as f32;
        }
        nvfp4_store::quantize(f, &row, &mut codes, &mut scales)?;
        nvfp4_store::dequantize(f, &codes, &scales, &mut out[i * width..][..width]);
    }
    Ok(out)
}

/// Block `b`'s summary as scored: from the original or the stored keys
/// (`summary_input`), then stored itself if asked (upstream
/// sparse_index.zig:162 summaryInto).
fn summary_into(
    p: Policy,
    original: Keys<'_>,
    stored: Keys<'_>,
    b: usize,
    t: usize,
    out: &mut [f64],
) -> Result<(), Error> {
    let source = if p.summary_input == SummaryInput::Original {
        original
    } else {
        stored
    };
    summarise(p, source, b, t, out);
    let Some(f) = p.summary_nvfp4 else {
        return Ok(());
    };
    let r = rounded(f, out, out.len() / p.key_heads)?;
    out.copy_from_slice(&r);
    Ok(())
}

/// Block `b`'s summary at `t` under `p`'s three precisions (token keys,
/// summary, the summary's input), as select scores it (upstream
/// sparse_index.zig:171 blockSummary).
///
/// # Errors
/// [`Error::BadPolicy`] when a head's width is not whole NVFP4 groups, or
/// [`Error::NaN`] when NVFP4 refuses a row.
pub fn block_summary(
    p: Policy,
    keys: Keys<'_>,
    b: usize,
    t: usize,
    out: &mut [f64],
) -> Result<(), Error> {
    let n = (t + 1) * keys.dim;
    let kq = match p.keys_nvfp4 {
        Some(f) => Some(rounded(f, &keys.k[..n], keys.dim / p.key_heads)?),
        None => None,
    };
    let stored = Keys {
        k: kq.as_deref().unwrap_or(keys.k),
        dim: keys.dim,
    };
    summary_into(p, keys, stored, b, t, out)
}

/// Another layer's selection a follower rescores: its pool, for the same
/// sequence and `t`, and from `owner` (upstream sparse_index.zig:179 From).
#[derive(Clone, Copy, Debug)]
pub struct From<'a> {
    pub sel: &'a Selection,
    pub owner: u32,
}

/// The query at position `t` (keys `0..t`) under `p`; `pool_from`: rescore
/// that pool instead of searching (upstream sparse_index.zig:182 select).
///
/// # Errors
/// [`Error::ForeignPool`] for another position's, owner's or sequence's
/// pool, and [`Error::BadPolicy`] or [`Error::NaN`] for a malformed policy or
/// a refused NVFP4 row.
pub fn select(
    p: Policy,
    q: Query<'_>,
    keys: Keys<'_>,
    t: usize,
    pool_from: Option<From<'_>>,
) -> Result<Selection, Error> {
    run(p, q, keys, t, pool_from, true)
}

/// `select` without its pool shortcut: every stage scored, the path the
/// shortcut must equal (dense is a rule, kept) (upstream sparse_index.zig:187
/// selectStaged).
pub fn select_staged(
    p: Policy,
    q: Query<'_>,
    keys: Keys<'_>,
    t: usize,
    pool_from: Option<From<'_>>,
) -> Result<Selection, Error> {
    run(p, q, keys, t, pool_from, false)
}

/// Keys of `a` (ascending) not in `b`: how many picks a change of scores
/// moved across the top-k boundary (upstream sparse_index.zig:192 flips).
pub fn flips(a: &[u32], b: &[u32]) -> usize {
    let mut n: usize = 0;
    let mut j: usize = 0;
    for &x in a {
        while j < b.len() && b[j] < x {
            j += 1;
        }
        if j == b.len() || b[j] != x {
            n += 1;
        }
    }
    n
}

fn run(
    p: Policy,
    q_in: Query<'_>,
    keys_in: Keys<'_>,
    t: usize,
    pool_from: Option<From<'_>>,
    shortcuts: bool,
) -> Result<Selection, Error> {
    // A foreign pool (another position's, or not the owner's this layer
    // follows) is refused, not read.
    if let Some(f) = pool_from {
        if f.sel.t != t || f.sel.owner != f.owner || f.sel.seq != q_in.seq {
            return Err(Error::ForeignPool);
        }
    }
    if p.topk == 0
        || p.block == 0
        || p.key_heads == 0
        || keys_in.k.len() < (t + 1) * keys_in.dim
    {
        return Err(Error::BadPolicy);
    }
    if q_in.heads % p.key_heads != 0 || keys_in.dim % p.key_heads != 0 {
        return Err(Error::BadPolicy);
    }
    // Dense (a policy rule, not a shortcut): when every causal key fits the
    // final budget, all are attended.
    if p.dense && pool_from.is_none() && t < budget(p, t) {
        let all: Vec<u32> = (0..=t).map(|i| i as u32).collect();
        return Ok(Selection {
            keys: all.clone(),
            pool: all,
            t,
            owner: q_in.layer,
            seq: q_in.seq,
        });
    }
    // Scores from NVFP4-stored keys or queries when the policy asks (the
    // rounding's effect on the boundary).
    let kq = match p.keys_nvfp4 {
        Some(f) => Some(rounded(
            f,
            &keys_in.k[..(t + 1) * keys_in.dim],
            keys_in.dim / p.key_heads,
        )?),
        None => None,
    };
    let qq = match p.queries_nvfp4 {
        Some(f) => Some(rounded(f, q_in.q, q_in.q.len() / q_in.heads)?),
        None => None,
    };
    let keys = Keys {
        k: kq.as_deref().unwrap_or(keys_in.k),
        dim: keys_in.dim,
    };
    let q = Query {
        q: qq.as_deref().unwrap_or(q_in.q),
        ..q_in
    };
    // The candidates: every causal key, the first stage's blocks, or the
    // pool handed down.
    let mut cands: Vec<u32> = Vec::new();
    if let Some(f) = pool_from {
        for &i in &f.sel.pool {
            if i as usize <= t {
                cands.push(i);
            }
        }
    } else if p.block == 1 || (shortcuts && fits_pool(p, t)) {
        // One stage, or every block would be kept: tokens scored directly.
        for i in 0..=t {
            cands.push(i as u32);
        }
    } else {
        let n_blocks = blocks(p, t);
        let mut sum = vec![0.0f64; keys.dim];
        let mut scored = Vec::with_capacity(n_blocks);
        for b in 0..n_blocks {
            summary_into(p, keys_in, keys, b, t, &mut sum)?;
            scored.push(Scored {
                pos: b as u32,
                s: score(p, q, &sum),
            });
        }
        scored.sort_by(cmp_scored);
        let keep = if p.pool_blocks == 0 {
            n_blocks
        } else {
            n_blocks.min(p.pool_blocks)
        };
        for s in &scored[..keep] {
            let start = s.pos as usize * p.block;
            let end = ((s.pos as usize + 1) * p.block).min(t + 1);
            for i in start..end {
                cands.push(i as u32);
            }
        }
        // Keys of a block left out (the open one) are only reachable as
        // mandatory keys.
    }
    cands.sort_unstable();
    let pool = cands.clone();
    // The second stage: tokens by their own score; mandatory keys apart
    // unless they count inside topk.
    let mut scored: Vec<Scored> = Vec::new();
    for &i in &cands {
        let at = i as usize;
        if p.mandatory_in_topk || !mandatory(p, t, at) {
            scored.push(Scored {
                pos: i,
                s: score(p, q, &keys.k[at * keys.dim..][..keys.dim]),
            });
        }
    }
    scored.sort_by(cmp_scored);
    let mut in_keys = vec![false; t + 1];
    let mut left = p.topk;
    let mut count: usize = 0;
    for (i, x) in in_keys.iter_mut().enumerate() {
        *x = mandatory(p, t, i);
        if *x {
            count += 1;
        }
        if *x && p.mandatory_in_topk {
            left = left.saturating_sub(1);
        }
    }
    let mut taken: usize = 0;
    for s in &scored {
        if taken == left {
            break;
        }
        let at = s.pos as usize;
        if in_keys[at] {
            continue;
        }
        in_keys[at] = true;
        taken += 1;
    }
    let mut out = Vec::with_capacity(count + taken);
    for (i, &x) in in_keys.iter().enumerate() {
        if x {
            out.push(i as u32);
        }
    }
    Ok(Selection {
        keys: out,
        pool,
        t,
        owner: q_in.layer,
        seq: q_in.seq,
    })
}

/// What a selection must be: ascending, no repeats, never past `t`, every
/// mandatory key in, at most the budget (upstream sparse_index.zig:281
/// check).
///
/// # Errors
/// [`Error::Unsorted`], [`Error::Future`], [`Error::MissingMandatory`] or
/// [`Error::OverBudget`].
pub fn check(p: Policy, t: usize, keys: &[u32]) -> Result<(), Error> {
    for (j, &k) in keys.iter().enumerate() {
        if j > 0 && keys[j - 1] >= k {
            return Err(Error::Unsorted);
        }
        if k as usize > t {
            return Err(Error::Future);
        }
    }
    for i in 0..=t {
        if mandatory(p, t, i) && keys.binary_search(&(i as u32)).is_err() {
            return Err(Error::MissingMandatory);
        }
    }
    if keys.len() > budget(p, t) {
        return Err(Error::OverBudget);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::zig_random::Random;
    use crate::nvfp4_store::Format;

    const DIM: usize = 8;
    const HEADS: usize = 3;

    /// Upstream draws `std.Random.floatNorm(f64)`, which is ziggurat in Zig
    /// 0.17; the port's walks derive a normal draw from two of the same
    /// `Random::float` draws by Box-Muller. The walks assert properties and
    /// relations between policies, not pinned random values.
    fn normal(rng: &mut Random) -> f64 {
        let u1 = rng.float().max(f64::MIN_POSITIVE);
        let u2 = rng.float();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    fn randoms(seed: u64, n: usize) -> Vec<f64> {
        let mut prng = Random::new(seed);
        (0..n).map(|_| normal(&mut prng)).collect()
    }

    struct Rig {
        keys: Vec<f64>,
        q: Vec<f64>,
    }

    impl Rig {
        fn init(seed: u64, n: usize) -> Rig {
            Rig {
                keys: randoms(seed, n * DIM),
                q: randoms(seed + 1, HEADS * DIM),
            }
        }

        fn sel(&self, p: Policy, t: usize) -> Result<Selection, Error> {
            select(
                p,
                Query::new(&self.q, HEADS),
                Keys {
                    k: &self.keys,
                    dim: DIM,
                },
                t,
                None,
            )
        }
    }

    fn flat() -> Policy {
        Policy {
            topk: 16,
            sink: 2,
            local: 4,
            ..Policy::default()
        }
    }

    fn two() -> Policy {
        Policy {
            topk: 16,
            block: 4,
            pool_blocks: 6,
            sink: 2,
            local: 4,
            ..Policy::default()
        }
    }

    /// Upstream: `sparse_index_test.zig:36  test "sparse index: every
    /// selection is causal, ascending, without repeats, keeps its mandatory
    /// keys and its budget"`.
    #[test]
    fn every_selection_is_causal_ascending_without_repeats_keeps_its_mandatory_keys_and_its_budget() {
        let r = Rig::init(1, 200);
        let policies = [
            flat(),
            two(),
            Policy {
                topk: 16,
                block: 4,
                pool_blocks: 6,
                sink: 2,
                local: 4,
                mandatory_in_topk: true,
                ..Policy::default()
            },
        ];
        for p in policies {
            for t in [0usize, 1, 5, 17, 63, 64, 65, 199] {
                let s = r.sel(p, t).expect("select");
                check(p, t, &s.keys).expect("valid selection");
            }
        }
    }

    /// Upstream: `sparse_index_test.zig:48  test "sparse index: the check
    /// catches a future key, a repeat, a missing sink key and one key over
    /// budget (planted)"`.
    #[test]
    fn the_check_catches_a_future_key_a_repeat_a_missing_sink_key_and_one_key_over_budget() {
        let r = Rig::init(2, 100);
        let s = r.sel(flat(), 60).expect("select");
        let mut bad = s.keys.clone();
        bad.push(61); // the next position: the future
        assert_eq!(check(flat(), 60, &bad), Err(Error::Future));
        let last = *s.keys.last().expect("keys");
        *bad.last_mut().expect("key") = last; // the last one again
        assert_eq!(check(flat(), 60, &bad), Err(Error::Unsorted));
        // key 0, a sink key
        assert_eq!(
            check(flat(), 60, &s.keys[1..]),
            Err(Error::MissingMandatory)
        );
        let over: Vec<u32> = (0..=60).collect();
        assert_eq!(check(flat(), 60, &over), Err(Error::OverBudget));
    }

    /// Upstream: `sparse_index_test.zig:67  test "sparse index: at most topk
    /// plus mandatory keys in context: every key is attended, whatever the
    /// scores or stages"`.
    #[test]
    fn at_most_topk_plus_mandatory_keys_in_context_every_key_is_attended() {
        let r = Rig::init(3, 40);
        let policies = [
            flat(),
            two(),
            Policy {
                topk: 22,
                block: 4,
                pool_blocks: 6,
                ..Policy::default()
            },
        ];
        for p in policies {
            let most = if p.mandatory_in_topk {
                p.topk
            } else {
                p.topk + p.sink + p.local
            };
            let t = most.min(22) - 1; // 22 keys: within every policy's reach
            let s = r.sel(p, t).expect("select");
            assert_eq!(s.keys.len(), t + 1);
        }
        // Planted: one key past the reach of a flat policy without mandatory
        // keys leaves exactly one out.
        let p = Policy {
            topk: 16,
            ..Policy::default()
        };
        let s = r.sel(p, 16).expect("select");
        assert_eq!(s.keys.len(), 16);
    }

    /// Upstream: `sparse_index_test.zig:84  test "sparse index: blocks with
    /// every block kept, or one key a block, are the flat search"`.
    #[test]
    fn blocks_with_every_block_kept_or_one_key_a_block_are_the_flat_search() {
        let r = Rig::init(4, 150);
        let keys = Keys {
            k: &r.keys,
            dim: DIM,
        };
        for t in [3usize, 40, 149] {
            let a = r.sel(flat(), t).expect("select");
            let p = Policy {
                block: 4,
                pool_blocks: 0,
                ..flat()
            };
            let b = r.sel(p, t).expect("select");
            assert_eq!(a.keys, b.keys);
            // The flat search rescoring a pool of every key agrees too.
            let c = select(
                flat(),
                Query::new(&r.q, HEADS),
                keys,
                t,
                Some(From { sel: &b, owner: 0 }),
            )
            .expect("select");
            assert_eq!(a.keys, c.keys);
        }
    }

    /// Upstream: `sparse_index_test.zig:103  test "sparse index: two stages:
    /// tokens come only from the kept blocks or the mandatory ranges"`.
    #[test]
    fn two_stages_tokens_come_only_from_the_kept_blocks_or_the_mandatory_ranges() {
        let r = Rig::init(5, 300);
        let t = 250;
        let policy = two();
        let s = r.sel(policy, t).expect("select");
        assert!(s.pool.len() <= policy.pool_blocks * policy.block);
        for &k in &s.keys {
            let in_pool = s.pool.contains(&k);
            assert!(in_pool || k < policy.sink as u32 || k as usize + policy.local > t);
        }
    }

    /// Upstream: `sparse_index_test.zig:116  test "sparse index: the
    /// selection for position t ignores keys after t (chunked prompts,
    /// rolled-back drafts)"`.
    #[test]
    fn the_selection_for_position_t_ignores_keys_after_t() {
        let r = Rig::init(6, 260);
        for p in [flat(), two()] {
            for t in [10usize, 99, 200] {
                let whole = r.sel(p, t).expect("select");
                let cut = select(
                    p,
                    Query::new(&r.q, HEADS),
                    Keys {
                        k: &r.keys[..(t + 1) * DIM],
                        dim: DIM,
                    },
                    t,
                    None,
                )
                .expect("select");
                assert_eq!(whole.keys, cut.keys);
                // Drafts appended, then rejected: new keys past t change
                // nothing for t.
                let mut more = r.keys.clone();
                for v in more[(t + 1) * DIM..].iter_mut() {
                    *v *= -3.0;
                }
                let drafted = select(
                    p,
                    Query::new(&r.q, HEADS),
                    Keys { k: &more, dim: DIM },
                    t,
                    None,
                )
                .expect("select");
                assert_eq!(whole.keys, drafted.keys);
            }
        }
    }

    /// Upstream: `sparse_index_test.zig:135  test "sparse index: reuse: final
    /// selection is the owner's positions; a pool rescored with another query
    /// can differ"`.
    #[test]
    fn reuse_final_selection_is_the_owners_positions_and_a_pool_rescored_can_differ() {
        let r = Rig::init(7, 400);
        let t = 380;
        let policy = two();
        let owner = r.sel(policy, t).expect("select");
        let keys = Keys {
            k: &r.keys,
            dim: DIM,
        };
        // Final reuse takes the owner's keys as they are; pool reuse rescores
        // the owner's candidates with its own query.
        let other = randoms(99, HEADS * DIM);
        let follower = select(
            policy,
            Query::new(&other, HEADS),
            keys,
            t,
            Some(From {
                sel: &owner,
                owner: 0,
            }),
        )
        .expect("select");
        check(policy, t, &follower.keys).expect("valid selection");
        for &k in &follower.keys {
            assert!(
                owner.pool.contains(&k)
                    || k < policy.sink as u32
                    || k as usize + policy.local > t
            );
        }
        assert_ne!(follower.keys, owner.keys); // a different query picks other tokens of the pool
        // The owner's own query over its own pool gives back its final
        // selection.
        let same = select(
            policy,
            Query::new(&r.q, HEADS),
            keys,
            t,
            Some(From {
                sel: &owner,
                owner: 0,
            }),
        )
        .expect("select");
        assert_eq!(owner.keys, same.keys);
    }

    /// Upstream: `sparse_index_test.zig:155  test "sparse index: a follower
    /// refuses a pool from another position or another owner (planted: both
    /// were accepted)"`.
    #[test]
    fn a_follower_refuses_a_pool_from_another_position_or_another_owner() {
        let r = Rig::init(8, 200);
        let policy = two();
        let k = Keys {
            k: &r.keys,
            dim: DIM,
        };
        let at19 = select(
            policy,
            Query {
                q: &r.q,
                heads: HEADS,
                weights: None,
                layer: 19,
                seq: 0,
            },
            k,
            150,
            None,
        )
        .expect("select");
        assert_eq!(at19.owner, 19);
        assert_eq!(at19.t, 150);
        let q = Query {
            q: &r.q,
            heads: HEADS,
            weights: None,
            layer: 24,
            seq: 0,
        };
        // Another t, then another owner.
        assert_eq!(
            select(
                policy,
                q,
                k,
                151,
                Some(From {
                    sel: &at19,
                    owner: 19,
                }),
            ),
            Err(Error::ForeignPool)
        );
        assert_eq!(
            select(
                policy,
                q,
                k,
                150,
                Some(From {
                    sel: &at19,
                    owner: 29,
                }),
            ),
            Err(Error::ForeignPool)
        );
        let ok = select(
            policy,
            q,
            k,
            150,
            Some(From {
                sel: &at19,
                owner: 19,
            }),
        )
        .expect("select");
        assert_eq!(ok.owner, 24);
        // Another sequence's pool at the same layer and position (planted: it
        // was accepted).
        let other = Query { seq: 2, ..q };
        assert_eq!(
            select(
                policy,
                other,
                k,
                150,
                Some(From {
                    sel: &at19,
                    owner: 19,
                }),
            ),
            Err(Error::ForeignPool)
        );
    }

    /// Upstream: `sparse_index_test.zig:175  test "sparse index: summary
    /// precision: NVFP4 keys then the mean differs from the mean then NVFP4;
    /// each is selectable"`.
    #[test]
    fn summary_precision_nvfp4_keys_then_the_mean_differs_from_the_mean_then_nvfp4() {
        // One block of two keys a group of 16 wide: 1.0 and 1.5 store
        // exactly; their mean 1.25 does not (E2M1 step 0.5).
        let mut keys = [0f64; 2 * 16];
        for i in 0..16 {
            keys[i] = if i == 0 { 6.0 } else { 1.0 }; // a group maximum of 6: scale 1, steps of 0.5 around 1
            keys[16 + i] = if i == 0 { 6.0 } else { 1.5 };
        }
        let f = Format::default();
        let mut out = [0f64; 16];
        let base = Policy {
            topk: 1,
            block: 2,
            key_heads: 1,
            ..Policy::default()
        };
        block_summary(base, Keys { k: &keys, dim: 16 }, 0, 1, &mut out).expect("summary");
        assert_eq!(out[1], 1.25); // as given
        let mut p = Policy {
            summary_nvfp4: Some(f), // mean, then stored: 1.25 rounds to 1.0 or 1.5
            ..base
        };
        block_summary(p, Keys { k: &keys, dim: 16 }, 0, 1, &mut out).expect("summary");
        assert!(out[1] != 1.25);
        p = Policy {
            keys_nvfp4: Some(f), // stored keys (exact here), then the mean: 1.25 stays
            ..base
        };
        block_summary(p, Keys { k: &keys, dim: 16 }, 0, 1, &mut out).expect("summary");
        assert_eq!(out[1], 1.25);
        // The summary's input: original keys vs stored keys, with keys that
        // do not store exactly (1.2 -> 1.0).
        for (i, value) in keys.iter_mut().enumerate().skip(16) {
            *value = if i == 16 { 6.0 } else { 1.2 };
        }
        let k = Keys { k: &keys, dim: 16 };
        p.summary_input = SummaryInput::Stored;
        block_summary(p, k, 0, 1, &mut out).expect("summary");
        let stored = out[1];
        p.summary_input = SummaryInput::Original;
        block_summary(p, k, 0, 1, &mut out).expect("summary");
        assert!((out[1] - 1.1).abs() <= 1e-12);
        assert!(stored != out[1]);
    }

    /// Upstream: `sparse_index_test.zig:206  test "sparse index: scores: ReLU
    /// drops negative heads, max takes the strongest, ties go to the lower
    /// position"`.
    #[test]
    fn scores_relu_drops_negative_heads_max_takes_the_strongest_ties_go_to_the_lower_position() {
        let q = [1.0, 0.0, -1.0, 0.0]; // two heads of dim 2
        let key = [2.0, 0.0];
        let one = Policy {
            topk: 1,
            ..Policy::default()
        };
        assert_eq!(score(one, Query::new(&q, 2), &key), 2.0);
        let identity = Policy {
            phi: Phi::Identity,
            ..one
        };
        assert_eq!(score(identity, Query::new(&q, 2), &key), 0.0);
        let max_identity = Policy {
            reduce: Reduce::Max,
            ..identity
        };
        assert_eq!(score(max_identity, Query::new(&q, 2), &key), 2.0);
        let w = [0.5, 3.0];
        let weighted = Query {
            q: &q,
            heads: 2,
            weights: Some(&w),
            layer: 0,
            seq: 0,
        };
        assert_eq!(score(one, weighted, &key), 1.0);
        // Equal keys everywhere: the lowest positions win.
        let keys = [1f64; 20];
        let s = select(
            Policy {
                topk: 3,
                ..Policy::default()
            },
            Query::new(&q, 1),
            Keys { k: &keys, dim: 2 },
            9,
            None,
        )
        .expect("select");
        assert_eq!(s.keys, [0, 1, 2]);
    }

    /// Upstream: `sparse_index_test.zig:221  test "sparse index: summaries:
    /// mean of unit keys and mean then compare differ on a block with one loud
    /// key"`.
    #[test]
    fn summaries_mean_of_unit_keys_and_mean_then_compare_differ_on_a_block_with_one_loud_key() {
        // Block 0: one key of norm 10 and three of norm 0.1 along another
        // axis; block 1: middling keys along that axis.
        let keys = [
            10.0, 0.0, 0.0, 0.1, 0.0, 0.1, 0.0, 0.1, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7,
            0.7, 0.7,
        ];
        let q = [0.0, 1.0];
        let base = Policy {
            topk: 4,
            block: 4,
            pool_blocks: 1,
            ..Policy::default()
        };
        let unit = Policy {
            norm_first: true,
            ..base
        };
        let k = Keys { k: &keys, dim: 2 };
        let a = select(base, Query::new(&q, 1), k, 7, None).expect("select");
        let b = select(unit, Query::new(&q, 1), k, 7, None).expect("select");
        assert_eq!(a.pool, [4, 5, 6, 7]); // plain mean: block 1 (0.075 against 0.7)
        assert_eq!(b.pool, [0, 1, 2, 3]); // unit keys: block 0 (1.06 against 1.0)
    }

    /// Upstream: `sparse_index_test.zig:236  test "sparse index: NaN
    /// propagates through relu, a max over heads and blocks, and unit
    /// summaries (as the kernels)"`.
    #[test]
    fn nan_propagates_through_relu_a_max_over_heads_and_blocks_and_unit_summaries() {
        let nan = f64::NAN;
        let q = [1.0, -1.0];
        let key = [nan];
        assert!(score(
            Policy {
                topk: 1,
                ..Policy::default()
            },
            Query::new(&q, 2),
            &key
        )
        .is_nan());
        assert!(score(
            Policy {
                topk: 1,
                reduce: Reduce::Max,
                ..Policy::default()
            },
            Query::new(&q, 2),
            &key
        )
        .is_nan());
        let keys = [1.0, 2.0, nan, 3.0];
        let mut out = [0f64; 2];
        for s in [Summary::Max, Summary::Mean] {
            for unit in [false, true] {
                summarise(
                    Policy {
                        topk: 1,
                        block: 2,
                        summary: s,
                        norm_first: unit,
                        ..Policy::default()
                    },
                    Keys { k: &keys, dim: 2 },
                    0,
                    1,
                    &mut out,
                );
                assert!(out[0].is_nan());
                assert_eq!(out[1].is_nan(), unit); // a plain summary keeps the other dim's 2 and 3
            }
        }
    }

    /// Upstream: `sparse_index_test.zig:251  test "sparse index: dense is a
    /// rule: ten keys under a budget of 16 all attended; without it the open
    /// block drops"`.
    #[test]
    fn dense_is_a_rule_ten_keys_under_a_budget_of_16_all_attended_without_it_the_open_block_drops() {
        // The review's counter-case: block 4 over 10 keys keeps blocks 0-1
        // only, so keys 8 and 9 would drop out.
        let keys = randoms(41, 10 * DIM);
        let q = randoms(42, HEADS * DIM);
        let p = Policy {
            topk: 16,
            block: 4,
            open_block: false,
            dense: true,
            ..Policy::default()
        };
        let k = Keys {
            k: &keys,
            dim: DIM,
        };
        let s = select(p, Query::new(&q, HEADS), k, 9, None).expect("select");
        assert_eq!(s.keys, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
        // Not a shortcut here: the same policy without the rule keeps blocks
        // 0-1 only (keys 8 and 9 out).
        let off = Policy { dense: false, ..p };
        let n = select(off, Query::new(&q, HEADS), k, 9, None).expect("select");
        assert_eq!(n.keys, [0, 1, 2, 3, 4, 5, 6, 7]);
        // One key past the budget: the stages decide again, and the open
        // block's keys are gone.
        let big = randoms(43, 20 * DIM);
        let t = select(
            p,
            Query::new(&q, HEADS),
            Keys { k: &big, dim: DIM },
            16,
            None,
        )
        .expect("select");
        assert!(!t.keys.contains(&16));
    }

    /// Upstream: `sparse_index_test.zig:275  test "sparse index: blocks at
    /// their boundaries: the open block counts only when the policy keeps
    /// it"`.
    #[test]
    fn blocks_at_their_boundaries_the_open_block_counts_only_when_the_policy_keeps_it() {
        let open = Policy {
            topk: 1,
            block: 4,
            ..Policy::default()
        };
        let closed = Policy {
            open_block: false,
            ..open
        };
        // Keys 0..t: 7 keys (one open block of 3), 8 (two full), 9 (two full,
        // one open of 1).
        assert_eq!(blocks(open, 6), 2);
        assert_eq!(blocks(closed, 6), 1);
        assert_eq!(blocks(open, 7), 2);
        assert_eq!(blocks(closed, 7), 2);
        assert_eq!(blocks(open, 8), 3);
        assert_eq!(blocks(closed, 8), 2);
        assert_eq!(blocks(closed, 2), 0);
    }

    /// Upstream: `sparse_index_test.zig:288  test "sparse index: one order for
    /// scores: NaN above +inf, -0 equal to +0 (ties to the lower position)"`.
    #[test]
    fn one_order_for_scores_nan_above_pos_inf_minus_zero_equal_to_plus_zero() {
        let nan = f64::NAN;
        let inf = f64::INFINITY;
        // One head, one dim, identity: each key's score is its value.
        let vals = [1.0, -0.0, inf, nan, 0.0, -nan, 2.0, -inf];
        let one = [1.0];
        let p = Policy {
            topk: 4,
            phi: Phi::Identity,
            ..Policy::default()
        };
        let s = select(
            p,
            Query::new(&one, 1),
            Keys { k: &vals, dim: 1 },
            vals.len() - 1,
            None,
        )
        .expect("select");
        assert_eq!(s.keys, [2, 3, 5, 6]); // both NaNs, +inf, then 2
        let z = [-0.0, 0.0, -1.0];
        let t = select(
            Policy {
                topk: 1,
                phi: Phi::Identity,
                ..Policy::default()
            },
            Query::new(&one, 1),
            Keys { k: &z, dim: 1 },
            2,
            None,
        )
        .expect("select");
        assert_eq!(t.keys, [0]); // -0 ties +0: the lower position
        assert!(above(nan, inf));
        assert!(!above(inf, nan));
        assert!(!above(0.0, -0.0));
        assert!(!above(-0.0, 0.0));
    }

    /// Upstream: `sparse_index_test.zig:305  test "sparse index: key heads and
    /// scale: query head h reads key head h / group, every score times
    /// scale"`.
    #[test]
    fn key_heads_and_scale_query_head_h_reads_key_head_h_over_group_every_score_times_scale() {
        // Two key heads of one dim; four query heads, two a key head.
        let key = [2.0, -3.0];
        let q = [1.0, 1.0, 1.0, 1.0];
        let p = Policy {
            topk: 1,
            phi: Phi::Identity,
            key_heads: 2,
            scale: 0.5,
            ..Policy::default()
        };
        assert_eq!(
            score(p, Query::new(&q, 4), &key),
            (2.0 + 2.0 - 3.0 - 3.0) * 0.5
        );
        let relu = Policy {
            phi: Phi::Relu,
            ..p
        };
        assert_eq!(score(relu, Query::new(&q, 4), &key), 2.0);
    }

    /// Upstream: `sparse_index_test.zig:316  test "sparse index: the pool
    /// shortcut equals every stage; the dense rule equals them only with open
    /// blocks scored"`.
    #[test]
    fn the_pool_shortcut_equals_every_stage_and_the_dense_rule_equals_them_only_with_open_blocks_scored()
    {
        let n = 70;
        let keys = randoms(51, n * DIM);
        let q = randoms(52, HEADS * DIM);
        let k = Keys {
            k: &keys,
            dim: DIM,
        };
        // Block 8: up to 9 blocks; pool 9 keeps them all (bypass), topk 12
        // (dense up to 12 keys, with 2 sinks 14).
        let policies = [
            Policy {
                topk: 12,
                block: 8,
                pool_blocks: 9,
                ..Policy::default()
            },
            Policy {
                topk: 12,
                block: 8,
                pool_blocks: 9,
                sink: 2,
                ..Policy::default()
            },
            Policy {
                topk: 12,
                block: 8,
                ..Policy::default()
            },
        ];
        for p in policies {
            // These configs score the open block: the rule changes nothing,
            // and the claim stops there.
            let d = Policy { dense: true, ..p };
            for t in 0..n {
                let a = select(d, Query::new(&q, HEADS), k, t, None).expect("select");
                let b = select_staged(p, Query::new(&q, HEADS), k, t, None).expect("select");
                assert_eq!(b.keys, a.keys);
                if t + 1 > budget(p, t) {
                    assert_eq!(b.pool, a.pool);
                }
            }
        }
        // Planted: a pool of 3 blocks keeps fewer than all, so the shortcut
        // must not apply there (staged differs from flat).
        let small = Policy {
            topk: 12,
            block: 8,
            pool_blocks: 3,
            ..Policy::default()
        };
        let all = Policy {
            topk: 12,
            ..Policy::default()
        };
        let mut differ = false;
        for t in 24..n {
            let a = select(small, Query::new(&q, HEADS), k, t, None).expect("select");
            let f = select(all, Query::new(&q, HEADS), k, t, None).expect("select");
            if a.keys != f.keys {
                differ = true;
            }
        }
        assert!(differ);
    }

    /// Upstream: `sparse_index_test.zig:348  test "sparse index: NVFP4-stored
    /// keys move picks across the top-k boundary; flips counts them"`.
    #[test]
    fn nvfp4_stored_keys_move_picks_across_the_top_k_boundary_flips_counts_them() {
        let n = 512;
        let w = 16; // NVFP4 groups of 16
        let keys = randoms(61, n * w);
        let mut flipped: usize = 0;
        let mut picks: usize = 0;
        for i in 0..8 {
            let q = randoms(70 + i, HEADS * w);
            let p = Policy {
                topk: 64,
                ..Policy::default()
            };
            let fp = Policy {
                keys_nvfp4: Some(Format::default()),
                ..p
            };
            let a = select(
                p,
                Query::new(&q, HEADS),
                Keys { k: &keys, dim: w },
                n - 1,
                None,
            )
            .expect("select");
            let b = select(
                fp,
                Query::new(&q, HEADS),
                Keys { k: &keys, dim: w },
                n - 1,
                None,
            )
            .expect("select");
            assert_eq!(a.keys.len(), b.keys.len());
            flipped += flips(&a.keys, &b.keys);
            picks += a.keys.len();
        }
        // Close scores near the boundary trade places, far ones never: some
        // flips, most picks kept.
        assert!(flipped > 0 && flipped * 4 < picks);
        assert_eq!(flips(&[1, 4, 9], &[1, 4, 9]), 0);
        assert_eq!(flips(&[1, 4, 9], &[1, 5, 8]), 2);
    }
}
