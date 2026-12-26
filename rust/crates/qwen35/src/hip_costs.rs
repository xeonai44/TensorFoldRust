//! The HIP lanes backend's own costs, timed at load on scratch streams: what
//! the depth rule weighs drafts against.
//!
//! Port of `zig/src/families/qwen3_5/backend/hip/engine/hip_costs.zig` (154
//! lines) plus the shared costs table it imports from `zig/src/hip_serve/
//! costs.zig` (139 lines): the pure host planning over a [`Timed`] backend.
//! The timed-engine rig and MTP chain measurement ride the HIP engine seam.

use tensorfold_lanes::{Cost, Sampling};

/// Forwards run before the timed ones (the first captures the shape's graph)
/// and the timed reps (upstream `hip_serve/costs.zig:10 warm/reps`).
pub const WARM: usize = 3;
pub const REPS: usize = 5;
/// Forwards of at least this many rows run once warm and once timed: one run
/// of that length already reads steady (upstream `costs.zig:13 long_rows`).
pub const LONG_ROWS: usize = 8;
/// Rows a stream's window holds in the shared timings (`costs.zig:21 window`).
pub const WINDOW: usize = 4;
/// The total rows timed in shared forwards, and the streams they spread over
/// at most (`costs.zig:23 shared_rows`, `most_streams`).
pub const SHARED_ROWS: [u32; 5] = [2, 4, 8, 12, 16];
pub const MOST_STREAMS: usize = 8;
/// Entries a shared table holds, one a total row count; a full table's last
/// entry is its bucket's last total (`costs.zig:27 most_rows`).
pub const MOST_ROWS: usize = 256;

/// A stream's window position in the timings (the caches are scratch)
/// (upstream `hip_costs.zig:19 at`).
const AT: usize = 16;

/// The warm and timed runs a forward of `rows` rows takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Runs {
    pub warm: usize,
    pub reps: usize,
}

/// Upstream: `hip_serve/costs.zig:16  pub fn runs`.
pub fn runs(rows: usize) -> Runs {
    if rows >= LONG_ROWS {
        Runs { warm: 1, reps: 1 }
    } else {
        Runs {
            warm: WARM,
            reps: REPS,
        }
    }
}

/// The shared table the lane core builds from the timed costs
/// (upstream `hip_serve/costs.zig:30 Costs`).
#[derive(Clone, Debug)]
pub struct Costs {
    pub window: [Cost; 16],
    pub windows: usize,
    pub shared: [Cost; MOST_ROWS],
    pub shareds: usize,
    pub step_ms: f64,
}

impl Default for Costs {
    fn default() -> Self {
        let zero = Cost { width: 0, ms: 0.0 };
        Costs {
            window: [zero; 16],
            windows: 0,
            shared: [zero; MOST_ROWS],
            shareds: 0,
            step_ms: 0.0,
        }
    }
}

/// A backend's scratch forward timing: `time(widths)` returns one forward's
/// mean ms over the given window widths (upstream's `anytype` rig).
pub trait Timed {
    type Error;
    fn time(&mut self, widths: &[usize]) -> Result<f64, Self::Error>;
}

/// A total row bucket's forward of `widest` rows (`hip_costs.zig:119 forwards`
/// over `serve.costs`).
pub fn forwards<R: Timed>(
    r: &mut R,
    streams: usize,
    batch_rows: usize,
    out: &mut Costs,
) -> Result<(), R::Error> {
    windows(r, batch_rows, out)?;
    buckets(r, streams, batch_rows, |total, limit| {
        crate::round_shape::bucket_of(total, limit)
    }, out)
}

/// `r.time(&[w])` (one forward's mean ms) of a lone window of each width to
/// `widest` rows, pooled across tile steps.
///
/// Upstream: `hip_serve/costs.zig:66  pub fn windows`.
pub fn windows<R: Timed>(
    r: &mut R,
    widest: usize,
    out: &mut Costs,
) -> Result<(), R::Error> {
    out.windows = 0;
    for w in 1..out.window.len() + 1 {
        if w > widest {
            break;
        }
        out.window[out.windows] = Cost {
            width: w as u32,
            ms: r.time(&[w])?,
        };
        out.windows += 1;
    }
    pool_window_rows(&mut out.window[..out.windows]);
    Ok(())
}

/// Pools rising added-row ms within each 4-row regime so a tile step never
/// prices an earlier draft under a later one.
///
/// Upstream: `hip_serve/costs.zig:79  pub fn poolWindowRows`.
pub fn pool_window_rows(ws: &mut [Cost]) {
    if ws.len() <= 2 {
        return;
    }
    debug_assert!(ws.len() <= 16);
    let mut sums = [0f64; 16];
    let mut counts = [0f64; 16];
    let mut m: usize = 0;
    let mut first: usize = 0;
    for r in 2..ws.len() + 1 {
        let a = ws[r - 2];
        let b = ws[r - 1];
        if (r - 1) % WINDOW == 0 {
            first = m + 1;
        }
        sums[m] = b.ms - a.ms;
        counts[m] = 1.0;
        m += 1;
        while m > first + 1 && sums[m - 2] * counts[m - 1] < sums[m - 1] * counts[m - 2] {
            sums[m - 2] += sums[m - 1];
            counts[m - 2] += counts[m - 1];
            m -= 1;
        }
    }
    let mut at: usize = 1;
    for (&s, &k) in sums[..m].iter().zip(counts[..m].iter()) {
        let base = ws[at - 1].ms;
        let n = k as usize;
        for j in 0..n {
            ws[at].ms = base + s / k * (j + 1) as f64;
            at += 1;
        }
    }
}

/// Each row bucket shared rounds pad to, to `batch_rows`, timed at its rows
/// over `streams` windows, prices its totals.
///
/// Upstream: `hip_serve/costs.zig:107  pub fn buckets`.
pub fn buckets<R: Timed>(
    r: &mut R,
    streams: usize,
    batch_rows: usize,
    bucket_of: impl Fn(usize, usize) -> usize,
    out: &mut Costs,
) -> Result<(), R::Error> {
    out.shareds = 0;
    let mut total: usize = 1;
    while total <= batch_rows && out.shareds < MOST_ROWS {
        let bucket = total.max(bucket_of(total, batch_rows));
        let n = streams.min(bucket).min(MOST_ROWS);
        let mut widths = vec![0usize; MOST_ROWS];
        // the bucket's rows split evenly over as many streams as rows: the
        // graph a round padded to it runs
        for (i, w) in widths[..n].iter_mut().enumerate() {
            *w = bucket / n + usize::from(i < bucket % n);
        }
        let ms = r.time(&widths[..n])?;
        while total <= bucket && out.shareds < MOST_ROWS {
            // the lane core prices totals between two entries of equal ms at
            // that ms
            if out.shareds == MOST_ROWS - 1 {
                total = bucket;
            }
            out.shared[out.shareds] = Cost {
                width: total as u32,
                ms,
            };
            out.shareds += 1;
            total += 1;
        }
    }
    Ok(())
}

/// A timed forward's tokens: one repeated for a lone window, one a row for
/// shared rows, which an MoE routes apart.
///
/// Upstream: `hip_costs.zig:20  pub fn fillTokens`.
pub fn fill_tokens(tokens: &mut [u32], windows: usize, vocab: usize) {
    let span = vocab.min(65536).saturating_sub(1);
    // two primes whose product passes every span: at most one divides it, so
    // the stride is coprime to the span
    let stride: usize = if span % 7919 == 0 { 7927 } else { 7919 };
    for (k, t) in tokens.iter_mut().enumerate() {
        *t = if windows > 1 {
            (1 + (k * stride) % span) as u32
        } else {
            1
        };
    }
}

/// One row's greedy draw as the timed round fills it (the fields
/// `hip_serve.draw.Request` carries that the timing reads).
///
/// Upstream: `hip_serve/draw.zig:13  pub const Request` (greedy subset).
#[derive(Clone, Copy, Debug)]
pub struct Request {
    pub sampling: Option<Sampling>,
    pub position: u64,
}

/// A timed round over windows of `widths`: each row's greedy draw and its
/// token, by the window count; returns its rows.
///
/// Upstream: `hip_costs.zig:28  pub fn fillRound`.
pub fn fill_round(
    tokens: &mut [u32],
    reqs: &mut [Request],
    widths: &[usize],
    vocab: usize,
) -> usize {
    let mut total: usize = 0;
    for &w in widths {
        for j in 0..w {
            reqs[total + j] = Request {
                sampling: None,
                position: (AT + j + 1) as u64,
            };
        }
        total += w;
    }
    fill_tokens(&mut tokens[..total], widths.len(), vocab);
    total
}
