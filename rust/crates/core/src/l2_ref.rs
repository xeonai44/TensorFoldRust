//! nGPT rows in float64 (Dory's L2 norms and slerp residual), as ranges
//! over an fp32 run at bf16 rounding points.
//!
//! Port of `zig/src/core/l2_ref.zig` (262 lines) and its three inline
//! walks. Upstream's `sums: anytype` accumulator becomes the
//! [`Accumulator`] trait (`Exact` is the default float64 sum of squares; a
//! test may pass another accumulator).

use crate::bf16_round::bf16 as round_bf16;

/// A value's least and largest ends; NaN ends for a NaN (upstream
/// `l2_ref.zig:6 Iv`).
pub type Iv = [f64; 2];

/// An fp32 run's stray: an inverse norm's relative spread, and each fp32
/// product or sum's (0, 0: float64's points) (upstream `l2_ref.zig:9
/// Stray`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Stray {
    pub spread: f64,
    pub u: f64,
}

/// Sums of squares for [`inv_l2`] and its callers; a test may pass its own
/// (another accumulator, gate 4) (upstream `l2_ref.zig:12 Exact`).
pub trait Accumulator {
    fn squares(&self, v: &[f64]) -> f64;
}

/// Sums of squares in float64; a test may pass its own `squares` (another
/// accumulator, gate 4) (upstream `l2_ref.zig:13 Exact`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Exact;

impl Accumulator for Exact {
    fn squares(&self, v: &[f64]) -> f64 {
        let mut s: f64 = 0.0;
        for x in v {
            s += x * x;
        }
        s
    }
}

pub fn point(v: f64) -> Iv {
    [v, v]
}

/// a and b in order; NaN in either gives NaN for both (upstream
/// `l2_ref.zig:23 order`).
pub fn order(a: f64, b: f64) -> Iv {
    if a.is_nan() || b.is_nan() {
        return [f64::NAN; 2];
    }
    if a == 0.0 && b == 0.0 {
        let ab: u64 = a.to_bits();
        let bb: u64 = b.to_bits();
        // -0 sorts before +0, including rounded intervals
        return [f64::from_bits(ab | bb), f64::from_bits(ab & bb)];
    }
    [a.min(b), a.max(b)]
}

/// The ends rounded to bf16 (rounding is monotone) (upstream
/// `l2_ref.zig:34 bf16`).
pub fn bf16(r: Iv) -> Iv {
    order(round_bf16(r[0]), round_bf16(r[1]))
}

pub fn bf16_if(round: bool, r: Iv) -> Iv {
    if round { bf16(r) } else { r }
}

/// The ends of x * y over both intervals, widened by u of the largest
/// magnitude (one fp32 product) (upstream `l2_ref.zig:40 mul`).
pub fn mul(x: Iv, y: Iv, u: f64) -> Iv {
    let mut r = [f64::INFINITY, f64::NEG_INFINITY];
    for a in x {
        for b in y {
            let p = a * b;
            if p.is_nan() {
                return [f64::NAN; 2];
            }
            r = [r[0].min(p), r[1].max(p)];
        }
    }
    widen(r, u)
}

/// r widened by u of its largest magnitude and, with u, fp32's least
/// subnormal step; infinite ends stay as they are (upstream `l2_ref.zig:52
/// widen`).
pub fn widen(r: Iv, u: f64) -> Iv {
    let m = r[0].abs().max(r[1].abs()) * u + if u > 0.0 { 2f64.powi(-149) } else { 0.0 };
    [
        if r[0].is_finite() { r[0] - m } else { r[0] },
        if r[1].is_finite() { r[1] + m } else { r[1] },
    ]
}

/// 1 / sqrt(sum(v^2) + eps) over every v in its interval, and the root's
/// and quotient's spread `sp` (upstream `l2_ref.zig:60 invL2`).
pub fn inv_l2<A: Accumulator + ?Sized>(
    v: &[Iv],
    eps: f64,
    sums: &A,
    sp: f64,
    small: &mut [f64],
    big: &mut [f64],
) -> Iv {
    for ((x, s), b) in v.iter().zip(small.iter_mut()).zip(big.iter_mut()) {
        let [lo, hi] = order(x[0].abs(), x[1].abs());
        *s = if x[0] <= 0.0 && x[1] >= 0.0 { 0.0 } else { lo };
        *b = hi;
    }
    [
        (1.0 - sp) / (sums.squares(big) + eps).sqrt(),
        (1.0 + sp) / (sums.squares(small) + eps).sqrt(),
    ]
}

/// Every row value times the inverse norm over v, in place; bf16 with
/// `round` (upstream `l2_ref.zig:70 normalize`).
#[allow(clippy::too_many_arguments)] // upstream's own signature
pub fn normalize<A: Accumulator + ?Sized>(
    v: &mut [Iv],
    eps: f64,
    sums: &A,
    st: Stray,
    round: bool,
    small: &mut [f64],
    big: &mut [f64],
) {
    let inv = inv_l2(v, eps, sums, st.spread, small, big);
    for x in v.iter_mut() {
        *x = bf16_if(round, mul(*x, inv, st.u));
    }
}

/// tf_l2_rows: y = bf16(l2(s)), s = x, or x + r (fp32) rounded to bf16 with
/// `sum`; y as ranges (upstream `l2_ref.zig:77 l2Rows`).
#[allow(clippy::too_many_arguments)] // upstream's own signature
pub fn l2_rows<A: Accumulator + ?Sized>(
    x: &[f64],
    r: Option<&[f64]>,
    sum: bool,
    eps: f64,
    sums: &A,
    st: Stray,
    y: &mut [Iv],
    small: &mut [f64],
    big: &mut [f64],
) {
    for (i, (o, v)) in y.iter_mut().zip(x).enumerate() {
        let s: f64 = if let Some(rr) = r {
            // the fp32 add rounds the exact sum once
            (v + rr[i]) as f32 as f64
        } else {
            *v
        };
        *o = point(if sum && r.is_some() { round_bf16(s) } else { s });
    }
    normalize(y, eps, sums, st, true, small, big);
}

/// The slerp's rounding points: the normalized residual a, the normalized
/// branch b (upstream `l2_ref.zig:88 Points`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Points {
    pub a: bool,
    pub b: bool,
}

impl Default for Points {
    fn default() -> Self {
        Points { a: true, b: true }
    }
}

/// tf_slerp_rows: h = bf16(l2(a + lr (b - a))), a = l2(res), b = l2(out)
/// (bf16 at points), lr = |fp32(alpha scale)| (upstream `l2_ref.zig:92
/// slerp`).
#[allow(clippy::too_many_arguments)] // upstream's own signature
pub fn slerp<A: Accumulator + ?Sized>(
    res: &[f64],
    out: &[f64],
    alpha: &[f64],
    scale: f32,
    p: Points,
    eps: f64,
    sums: &A,
    st: Stray,
    h: &mut [Iv],
    scratch: &mut [Iv],
    small: &mut [f64],
    big: &mut [f64],
) {
    for (((x, y), r), o) in h.iter_mut().zip(scratch.iter_mut()).zip(res).zip(out) {
        *x = point(*r);
        *y = point(*o);
    }
    normalize(h, eps, sums, st, p.a, small, big);
    normalize(scratch, eps, sums, st, p.b, small, big);
    for ((x, y), al) in h.iter_mut().zip(scratch.iter()).zip(alpha) {
        let lr = ((*al * f64::from(scale)) as f32).abs() as f64;
        let mut z = [f64::INFINITY, f64::NEG_INFINITY];
        let mut nan = false;
        let y = *y;
        for av in *x {
            for bv in y {
                // linear in a and b: the corners bound it
                let m = lr * (bv - av);
                let zc = av + m;
                nan = nan || zc.is_nan();
                // b - a, lr d, a + m
                let e = if zc.is_finite() {
                    (zc.abs() + 2.0 * m.abs()) * st.u * 1.01
                } else {
                    0.0
                };
                z = [z[0].min(zc - e), z[1].max(zc + e)];
            }
        }
        *x = if nan { [f64::NAN; 2] } else { z };
    }
    normalize(h, eps, sums, st, true, small, big);
}

/// tf_qk_rows_l2's rounding points: the rotated head, q's normalized head
/// before its scale (upstream `l2_ref.zig:124 QkPoints`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QkPoints {
    pub rope: bool,
    pub norm: bool,
}

impl Default for QkPoints {
    fn default() -> Self {
        QkPoints {
            rope: true,
            norm: true,
        }
    }
}

/// tf_qk_rows_l2's head as ranges: RoPE (cos, sin within `trig`), bf16; its
/// L2 norm n; q bf16(qs n), k bf16(n) (upstream `l2_ref.zig:127 qkHead`).
#[allow(clippy::too_many_arguments)] // upstream's own signature
pub fn qk_head<A: Accumulator + ?Sized>(
    x: &[f64],
    cos: &[f64],
    sin: &[f64],
    rot: usize,
    qs: Option<&[f64]>,
    p: QkPoints,
    eps: f64,
    sums: &A,
    st: Stray,
    trig: f64,
    y: &mut [Iv],
    small: &mut [f64],
    big: &mut [f64],
) {
    let half = rot / 2;
    for (i, (o, v)) in y.iter_mut().zip(x).enumerate() {
        if i >= rot {
            *o = point(*v);
            continue;
        }
        let xp = if i < half { -x[i + half] } else { x[i - half] };
        let cs = order(cos[i] - trig * cos[i].abs(), cos[i] + trig * cos[i].abs());
        let sn = order(sin[i] - trig * sin[i].abs(), sin[i] + trig * sin[i].abs());
        let a = mul(point(*v), cs, st.u);
        let b = mul(point(xp), sn, st.u);
        *o = bf16_if(
            p.rope,
            widen(order(a[0] + b[0], a[1] + b[1]), st.u),
        );
    }
    let inv = inv_l2(y, eps, sums, st.spread, small, big);
    for (i, o) in y.iter_mut().enumerate() {
        let n = mul(*o, inv, st.u);
        *o = if let Some(q) = qs {
            bf16(mul(bf16_if(p.norm, n), point(q[i]), st.u))
        } else {
            bf16(n)
        };
    }
}

/// exp in fp32's range: past its largest finite value, infinity (expf
/// overflows there) (upstream `l2_ref.zig:155 exp32`).
fn exp32(x: f64) -> f64 {
    let e = x.exp();
    if e > f64::from(f32::MAX) {
        f64::INFINITY
    } else {
        e
    }
}

/// exp's ends over x's interval, each within `e` relative (expf's ulps);
/// monotone (upstream `l2_ref.zig:161 expIv`).
fn exp_iv(x: Iv, e: f64) -> Iv {
    [exp32(x[0]) * (1.0 - e), exp32(x[1]) * (1.0 + e)]
}

/// 1 / (1 + exp(-x)) over x's interval in fp32 steps (expf within `e`, the
/// sum and quotient by u): increasing in x (upstream `l2_ref.zig:166
/// sigmoid`).
pub fn sigmoid(x: Iv, e: f64, u: f64) -> Iv {
    let ex = exp_iv([-x[1], -x[0]], e);
    [
        1.0 / ((1.0 + ex[1]) * (1.0 + u)) * (1.0 - u),
        1.0 / ((1.0 + ex[0]) * (1.0 - u)) * (1.0 + u),
    ]
}

/// x / (1 + exp(-x)) at one value (a point x), its fp32 steps within e and
/// u (upstream `l2_ref.zig:173 silu`).
pub fn silu(x: f64, e: f64, u: f64) -> Iv {
    let ex = exp32(-x);
    let lo = x / ((1.0 + ex * (1.0 + e)) * (1.0 + u));
    let hi = x / ((1.0 + ex * (1.0 - e)) * (1.0 - u));
    mul(order(lo, hi), point(1.0), u)
}

/// tf_gate_l2_rows' rounding point: the gated row before its norm
/// (upstream `l2_ref.zig:181 GatePoints`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GatePoints {
    pub gated: bool,
}

impl Default for GatePoints {
    fn default() -> Self {
        GatePoints { gated: true }
    }
}

/// tf_gate_l2_rows: out = bf16(l2(t)), t = o sigmoid(g sg) (bf16 at
/// `gated`), over the row's values; expf within e (upstream `l2_ref.zig:184
/// gateL2`).
#[allow(clippy::too_many_arguments)] // upstream's own signature
pub fn gate_l2<A: Accumulator + ?Sized>(
    o: &[f64],
    g: &[f64],
    sg: &[f64],
    p: GatePoints,
    eps: f64,
    sums: &A,
    st: Stray,
    e: f64,
    y: &mut [Iv],
    small: &mut [f64],
    big: &mut [f64],
) {
    for ((out, (ov, gv)), sv) in y.iter_mut().zip(o.iter().zip(g)).zip(sg) {
        let t = mul(point(*gv), point(*sv), st.u);
        if t[0].is_nan() {
            *out = [f64::NAN; 2];
            continue;
        }
        *out = bf16_if(
            p.gated,
            mul(point(*ov), sigmoid(t, e, st.u), st.u),
        );
    }
    normalize(y, eps, sums, st, true, small, big);
}

/// tf_swiglu_l2_rows' rounding points: the scaled gate and up, their
/// product (upstream `l2_ref.zig:199 SwigluPoints`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SwigluPoints {
    pub gs: bool,
    pub us: bool,
    pub prod: bool,
}

impl Default for SwigluPoints {
    fn default() -> Self {
        SwigluPoints {
            gs: true,
            us: true,
            prod: true,
        }
    }
}

/// tf_swiglu_l2_rows: out = bf16(l2(m)), m = silu(gs) us, gs = g sug, us =
/// u suu (bf16 at the points); expf within e (upstream `l2_ref.zig:202
/// swigluL2`).
#[allow(clippy::too_many_arguments)] // upstream's own signature
pub fn swiglu_l2<A: Accumulator + ?Sized>(
    g: &[f64],
    u: &[f64],
    sug: &[f64],
    suu: &[f64],
    p: SwigluPoints,
    eps: f64,
    sums: &A,
    st: Stray,
    e: f64,
    y: &mut [Iv],
    small: &mut [f64],
    big: &mut [f64],
) {
    for (out, (((gv, uv), sgv), suv)) in y
        .iter_mut()
        .zip(g.iter().zip(u).zip(sug).zip(suu))
    {
        let gs = bf16_if(p.gs, mul(point(*gv), point(*sgv), st.u));
        let us = bf16_if(p.us, mul(point(*uv), point(*suv), st.u));
        if gs[0].is_nan() || us[0].is_nan() {
            *out = [f64::NAN; 2];
            continue;
        }
        // silu is not monotone below -1.28: its ends over gs's interval from
        // both ends and the minimum between
        let mut s = silu(gs[0], e, st.u);
        let s2 = silu(gs[1], e, st.u);
        s = [s[0].min(s2[0]), s[1].max(s2[1])];
        if gs[0] < -1.2784645 && gs[1] > -1.2784645 {
            s[0] = s[0].min(-0.2784645 * (1.0 + 4.0 * st.u));
        }
        *out = bf16_if(p.prod, mul(s, us, st.u));
    }
    normalize(y, eps, sums, st, true, small, big);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn points_l2_rows_are_x_abs_x_in_bf16_the_sum_rounds_first_the_slerps_ends_meet_at_a_and_b() {
        // upstream l2_ref.zig:228
        let x = [3.0, 4.0, 0.0, 0.0];
        let mut y = [point(0.0); 4];
        let mut s = [0.0; 4];
        let mut g = [0.0; 4];
        l2_rows(
            &x,
            None,
            true,
            0.0,
            &Exact,
            Stray::default(),
            &mut y,
            &mut s,
            &mut g,
        );
        assert_eq!(y[0][0], round_bf16(0.6));
        assert_eq!(y[1][1], round_bf16(0.8));
        let r = [2f64.powi(-9), 0.0, 0.0, 0.0];
        let one = [1.0, 0.0, 0.0, 0.0];
        l2_rows(
            &one,
            Some(&r),
            true,
            0.0,
            &Exact,
            Stray::default(),
            &mut y,
            &mut s,
            &mut g,
        );
        // bf16(1 + 2^-9) = 1 before the norm
        assert_eq!(y[0][0], 1.0);
        let mut h = [point(0.0); 4];
        let mut t = [point(0.0); 4];
        let alpha = [0.0; 4];
        slerp(
            &x,
            &[0.0, 0.0, 1.0, 0.0],
            &alpha,
            1.0,
            Points::default(),
            0.0,
            &Exact,
            Stray::default(),
            &mut h,
            &mut t,
            &mut s,
            &mut g,
        );
        // lr 0: the residual itself
        assert_eq!(h[0][0], round_bf16(0.6));
        let ones = [-1.0, 1.0, 1.0, 1.0]; // |alpha scale| = 1: the branch
        slerp(
            &x,
            &[0.0, 0.0, 1.0, 0.0],
            &ones,
            1.0,
            Points::default(),
            0.0,
            &Exact,
            Stray::default(),
            &mut h,
            &mut t,
            &mut s,
            &mut g,
        );
        assert_eq!(h[2][0], 1.0);
        assert_eq!(h[0][1], 0.0);
    }

    #[test]
    fn an_fp32_runs_ranges_hold_the_points_and_stay_far_inside_a_bf16_step() {
        // upstream l2_ref.zig:250
        let mut rng = crate::test_rng::Rng::new(11);
        let mut res = [0.0; 256];
        let mut out = [0.0; 256];
        let mut alpha = [0.0; 256];
        for ((a, b), c) in res.iter_mut().zip(out.iter_mut()).zip(alpha.iter_mut()) {
            *a = round_bf16(2.0 * rng.float() - 1.0);
            *b = round_bf16(4.0 * (2.0 * rng.float() - 1.0));
            *c = round_bf16(0.3 * (2.0 * rng.float() - 1.0));
        }
        let mut hp = [point(0.0); 256];
        let mut hr = [point(0.0); 256];
        let mut t = [point(0.0); 256];
        let mut s = [0.0; 256];
        let mut g = [0.0; 256];
        slerp(
            &res,
            &out,
            &alpha,
            2.8248587f32,
            Points::default(),
            1e-6,
            &Exact,
            Stray::default(),
            &mut hp,
            &mut t,
            &mut s,
            &mut g,
        );
        slerp(
            &res,
            &out,
            &alpha,
            2.8248587f32,
            Points::default(),
            1e-6,
            &Exact,
            Stray {
                spread: 2f64.powi(-20),
                u: 2f64.powi(-24),
            },
            &mut hr,
            &mut t,
            &mut s,
            &mut g,
        );
        let mut ranged: usize = 0;
        for (p, r) in hp.iter().zip(hr.iter()) {
            assert!(r[0] <= p[0] && p[0] <= r[1]);
            if r[0] != r[1] {
                ranged += 1;
            }
        }
        assert!(ranged < 32);
    }

    #[test]
    fn zero_intervals_keep_endpoint_signs_including_both_orders_of_mixed_zeros() {
        // upstream l2_ref.zig:315
        let neg: u64 = 0x8000_0000_0000_0000;
        let cases = [
            [0u64, neg, neg, 0],
            [neg, 0, neg, 0],
            [neg, neg, neg, neg],
            [0, 0, 0, 0],
        ];
        for v in cases {
            let r = order(f64::from_bits(v[0]), f64::from_bits(v[1]));
            assert_eq!(r[0].to_bits(), v[2]);
            assert_eq!(r[1].to_bits(), v[3]);
        }
        let ranged = bf16(widen(point(0.0), 2f64.powi(-24)));
        assert_eq!(ranged[0].to_bits(), neg);
        assert_eq!(ranged[1].to_bits(), 0);
    }
}
