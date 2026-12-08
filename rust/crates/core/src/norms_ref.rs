//! RMS norm rows in float64, the reference every backend's norm kernels
//! are checked against (CUDA: cuda/norms.zig).
//!
//! Port of `zig/src/core/norms_ref.zig` (179 lines).

use crate::bf16_round::bf16;

/// y = x / sqrt(mean(x^2) + eps) * w for one row (w None: no weight)
/// (upstream norms_ref.zig:6 rms).
pub fn rms(x: &[f64], w: Option<&[f64]>, eps: f64, y: &mut [f64]) {
    let mut ss: f64 = 0.0;
    for v in x {
        ss += v * v;
    }
    let inv = 1.0 / (ss / x.len() as f64 + eps).sqrt();
    for (i, (v, o)) in x.iter().zip(y.iter_mut()).enumerate() {
        *o = v * inv * w.map_or(1.0, |ww| ww[i]);
    }
}

/// The residual step for one row: res += rms(x) * w1 (w1 None: res += x),
/// then y = rms(res) * w2 (upstream norms_ref.zig:14 addRms).
pub fn add_rms(x: &[f64], res: &mut [f64], w1: Option<&[f64]>, w2: &[f64], eps: f64, y: &mut [f64]) {
    if let Some(w) = w1 {
        rms(x, Some(w), eps, y); // y as scratch: rms(x) * w1
        for (r, v) in res.iter_mut().zip(y.iter()) {
            *r += v;
        }
    } else {
        for (r, v) in res.iter_mut().zip(x.iter()) {
            *r += v;
        }
    }
    rms(res, Some(w2), eps, y);
}

/// One once-rounded output's tolerance: half an ulp of its kind at |want|
/// plus 2^-20 of |want| for fp32 arithmetic (upstream norms_ref.zig:25
/// tolerance).
pub fn tolerance(want: f64, kind: Kind) -> f64 {
    let half_ulp: f64 = match kind {
        Kind::F32 => 2f64.powi(-24),
        Kind::F16 => 2f64.powi(-11),
        Kind::Bf16 => 2f64.powi(-8),
    };
    want.abs() * (half_ulp + 2f64.powi(-20)) + 1e-30
}

/// The residual step's bounds: res_i 2^-20 of |res0_i| + |add_i| (add:
/// what it adds), y_i that error carried on (upstream norms_ref.zig:35
/// addRmsBounds).
#[allow(clippy::too_many_arguments)] // upstream's own signature
pub fn add_rms_bounds(
    res0: &[f64],
    add: &[f64],
    w2: &[f64],
    y: &[f64],
    res: &[f64],
    kind: Kind,
    res_tol: &mut [f64],
    y_tol: &mut [f64],
) {
    let mut ss: f64 = 0.0;
    for v in res {
        ss += v * v;
    }
    let inv = 1.0 / (ss / res.len() as f64).sqrt();
    for (((((r0, a), w), yy), rt), yt) in res0
        .iter()
        .zip(add)
        .zip(w2)
        .zip(y)
        .zip(res_tol.iter_mut())
        .zip(y_tol.iter_mut())
    {
        *rt = (r0.abs() + a.abs()) * 2f64.powi(-20) + 1e-30;
        *yt = tolerance(*yy, kind) + *rt * inv * w.abs();
    }
}

/// y's sums over each 64 values (upstream norms_ref.zig:46 groupSums).
pub fn group_sums(y: &[f64], xs: &mut [f64]) {
    for (j, o) in xs.iter_mut().enumerate() {
        let mut t: f64 = 0.0;
        for v in &y[64 * j..][..64] {
            t += v;
        }
        *o = t;
    }
}

/// A sum of 64 fp32 values' tolerance: 64 roundings of at most 2^-24 of
/// the running |sum| <= sum |y| (upstream norms_ref.zig:55
/// groupSumTolerance).
pub fn group_sum_tolerance(y: &[f64]) -> f64 {
    let mut t: f64 = 0.0;
    for v in y {
        t += v.abs();
    }
    t * 64.0 * 2f64.powi(-24) + 1e-30
}

/// silu(z) * rms(y) * w for one head (upstream norms_ref.zig:62 gatedRms).
pub fn gated_rms(y: &[f64], z: &[f64], w: &[f64], eps: f64, out: &mut [f64]) {
    rms(y, Some(w), eps, out);
    for (o, zz) in out.iter_mut().zip(z.iter()) {
        *o *= zz / (1.0 + (-zz).exp());
    }
}

/// A bf16 residual's tail (cuda/norms.zig's addRmsTail) at its rounding
/// points; `round`: MLX's bf16(w * bf16(v * inv)) (upstream
/// norms_ref.zig:68 Tail).
#[derive(Clone, Copy, Debug, Default)]
pub struct Tail<'a> {
    pub round: bool,
    pub residual: Option<&'a [f64]>,
    /// The residual's upper ends where it is a range (an fp32 combine
    /// rounded to bf16); None: `residual` is exact.
    pub residual_hi: Option<&'a [f64]>,
    pub branch: Option<&'a [f64]>,
    pub scalar: Option<f64>,
    pub eps: f64,
    /// The relative spread of an fp32 inverse RMS and the products by it:
    /// the outputs are ranges over it (0: points).
    pub spread: f64,
}

impl<'a> Tail<'a> {
    /// The field defaults, eps 1e-6.
    pub fn new() -> Tail<'a> {
        Tail {
            round: false,
            residual: None,
            residual_hi: None,
            branch: None,
            scalar: None,
            eps: 1e-6,
            spread: 0.0,
        }
    }
}

/// Squares in float64, the tail's exact sums; a test may supply its own
/// accumulator (upstream norms_ref.zig:81 Exact).
pub trait Squares {
    fn squares(&self, v: &[f64]) -> f64;
}

pub struct Exact;

impl Squares for Exact {
    fn squares(&self, v: &[f64]) -> f64 {
        let mut s: f64 = 0.0;
        for x in v {
            s += x * x;
        }
        s
    }
}

/// norm(v) w at one value: w bf16(v inv) rounded (`round`), else v inv w
/// rounded once (upstream norms_ref.zig:90 normed).
fn normed(v: f64, inv: f64, w: f64, round: bool) -> f64 {
    bf16(if round { w * bf16(v * inv) } else { v * inv * w })
}

/// a and b in order; NaN in either gives NaN for both (upstream
/// norms_ref.zig:95 order).
fn order(a: f64, b: f64) -> [f64; 2] {
    if a.is_nan() || b.is_nan() {
        return [f64::NAN; 2];
    }
    [a.min(b), a.max(b)]
}

/// One row's h = bf16(bf16(r + norm(x) wb) sc) and y = norm(h) w, each a
/// range over inverse RMS values within spread (upstream norms_ref.zig:101
/// tail).
#[allow(clippy::too_many_arguments)] // upstream's own signature
pub fn tail<S: Squares>(
    t: Tail<'_>,
    x: &[f64],
    w: &[f64],
    sums: S,
    h_lo: &mut [f64],
    h_hi: &mut [f64],
    y_lo: &mut [f64],
    y_hi: &mut [f64],
) {
    let n = x.len() as f64;
    let inv1 = if t.branch.is_some() {
        1.0 / (sums.squares(x) / n + t.eps).sqrt()
    } else {
        0.0
    };
    for (i, ((v, lo), hi)) in x.iter().zip(h_lo.iter_mut()).zip(h_hi.iter_mut()).enumerate() {
        // monotone in the inverse and in the residual: their corners bound it
        let mut ends = [0f64; 4];
        for (j, end) in ends.iter_mut().enumerate() {
            let f = if j % 2 == 0 { 1.0 - t.spread } else { 1.0 + t.spread };
            let mut s = match t.branch {
                Some(wb) => normed(*v, inv1 * f, wb[i], t.round),
                None => *v,
            };
            if let Some(r) = t.residual {
                s += if j >= 2 {
                    t.residual_hi.map_or(r[i], |rh| rh[i])
                } else {
                    r[i]
                };
            }
            *end = match t.scalar {
                Some(sc) => bf16(bf16(s) * sc),
                None => bf16(s),
            };
        }
        let a = order(ends[0], ends[1]);
        let b = order(ends[2], ends[3]);
        (*lo, *hi) = if a[0].is_nan() {
            (a[0], a[1])
        } else if b[0].is_nan() {
            (b[0], b[1])
        } else {
            (a[0].min(b[0]), a[1].max(b[1]))
        };
    }
    // the squares' least and largest terms, as scratch
    for (((lo, hi), small), big) in h_lo
        .iter()
        .zip(h_hi.iter())
        .zip(y_lo.iter_mut())
        .zip(y_hi.iter_mut())
    {
        let a = order(lo.abs(), hi.abs());
        *small = if *lo <= 0.0 && *hi >= 0.0 { 0.0 } else { a[0] };
        *big = a[1];
    }
    let inv_lo = (1.0 - t.spread) / (sums.squares(y_hi) / n + t.eps).sqrt();
    let inv_hi = (1.0 + t.spread) / (sums.squares(y_lo) / n + t.eps).sqrt();
    for ((((lo, hi), ww), ylo), yhi) in h_lo
        .iter()
        .zip(h_hi.iter())
        .zip(w.iter())
        .zip(y_lo.iter_mut())
        .zip(y_hi.iter_mut())
    {
        let mut most = [f64::INFINITY, f64::NEG_INFINITY];
        for p in [lo * inv_lo, lo * inv_hi, hi * inv_lo, hi * inv_hi] {
            let o = normed(p, 1.0, *ww, t.round); // monotone in p: the corners bound it
            if o.is_nan() {
                most = [f64::NAN; 2];
            } else {
                most = [most[0].min(o), most[1].max(o)];
            }
        }
        *ylo = most[0];
        *yhi = most[1];
    }
}

/// The element kinds the kernels read and write, numbered as they are
/// (hip/ops/common.hpp: 0 fp32, 1 fp16, 2 bf16) (upstream
/// norms_ref.zig:134 Kind).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Kind {
    F32 = 0,
    F16 = 1,
    Bf16 = 2,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tail over two-row output slices (the split the borrow checker
    /// needs where upstream passes separate pointers).
    fn run<const R: usize>(t: Tail<'_>, x: &[f64], w: &[f64], rows: &mut [[f64; R]], ys: &mut [[f64; R]]) {
        let (rows0, rows1) = rows.split_at_mut(1);
        let (ys0, ys1) = ys.split_at_mut(1);
        // the short rows ride the front of each 64-buffer
        let n = x.len();
        tail(
            t,
            x,
            w,
            Exact,
            &mut rows0[0][..n],
            &mut rows1[0][..n],
            &mut ys0[0][..n],
            &mut ys1[0][..n],
        );
    }

    #[test]
    fn a_rows_norm_and_the_residual_step_against_hand_values() {
        // upstream norms_ref.zig:136's test
        let mut y = [0f64; 4];
        rms(&[1.0, -1.0, 1.0, -1.0], Some(&[2.0; 4]), 0.0, &mut y);
        assert_eq!(y, [2.0, -2.0, 2.0, -2.0]);
        rms(&[3.0, 4.0], None, 0.0, &mut y[0..2]);
        assert!((y[0] - 3.0 / 12.5f64.sqrt()).abs() <= 1e-15 * (3.0 / 12.5f64.sqrt()).abs());
        let mut res = [1.0; 4];
        add_rms(&[1.0, -1.0, 1.0, -1.0], &mut res, None, &[1.0; 4], 0.0, &mut y);
        assert_eq!(res, [2.0, 0.0, 2.0, 0.0]);
        assert!((y[0] - 2f64.sqrt()).abs() <= 1e-15 * 2f64.sqrt());
        let mut res = [0.0; 4];
        // res = rms(x) * 3 = +-3
        add_rms(&[2.0, -2.0, 2.0, -2.0], &mut res, Some(&[3.0; 4]), &[1.0; 4], 0.0, &mut y);
        assert_eq!(res, [3.0, -3.0, 3.0, -3.0]);
        assert!(tolerance(1.0, Kind::Bf16) > tolerance(1.0, Kind::F32));
    }

    #[test]
    fn a_tails_rounding_points_none_set_passes_x_the_scalar_rounds_the_sum_first() {
        // upstream norms_ref.zig:152's test (the random third replayed with
        // the port's deterministic generator, the module note)
        let x = [1f64, -1.0, 1.0, -1.0];
        let w = [1f64; 4];
        let mut h = [[0f64; 4]; 2];
        let mut y = [[0f64; 4]; 2];
        let mut t = Tail::new();
        t.round = true;
        t.eps = 0.0;
        run(t, &x, &w, &mut h, &mut y);
        assert_eq!(h[0], x);
        assert_eq!(y[0], x);
        let r = [1f64; 4];
        let tiny = [2f64.powi(-8); 4];
        let mut t = Tail::new();
        t.round = false;
        t.residual = Some(&r);
        t.scalar = Some(1.0 + 2f64.powi(-7));
        t.eps = 0.0;
        run(t, &tiny, &w, &mut h, &mut y);
        // bf16(1 + 2^-8) = 1 (a tie to even), then 1 + 2^-7
        assert_eq!(h[0][0], 1.0 + 2f64.powi(-7));
        let mut state = 3u64;
        let mut next = || {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut v = [0f64; 64];
        let mut wb = [0f64; 64];
        for i in 0..64 {
            v[i] = bf16(next() * 4.0 - 2.0);
            wb[i] = bf16(0.5 + next());
        }
        let mut rows = [[0f64; 64]; 4];
        let mut ys = [[0f64; 64]; 2];
        let mut t = Tail::new();
        t.round = true;
        t.branch = Some(&wb);
        run(t, &v, &wb, &mut rows[..2], &mut ys);
        let mut t = Tail::new();
        t.round = false;
        t.branch = Some(&wb);
        run(t, &v, &wb, &mut rows[2..], &mut ys);
        assert_eq!(rows[0], rows[1]); // spread 0: points
        assert_ne!(rows[0], rows[2]);
        let mut t = Tail::new();
        t.round = true;
        t.branch = Some(&wb);
        t.spread = 2f64.powi(-12);
        run(t, &v, &wb, &mut rows[..2], &mut ys);
        for i in 0..64 {
            assert!(rows[0][i] <= rows[1][i] && ys[0][i] <= ys[1][i]);
        }
    }
}
