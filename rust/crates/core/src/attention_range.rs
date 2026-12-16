//! A head's attention in float64 at Metal's rounding points (the output's),
//! and the range window_rows.cu's fp32 allows.
//!
//! Port of `zig/src/core/attention_range.zig` (263 lines).

use crate::bf16_round;

/// One fp32 rounding at 24 bits.
///
/// Upstream: `attention_range.zig:5  const u` (`0x1p-24`).
const U: f64 = 1.0 / 16_777_216.0;

/// 2^-`e` exactly; Rust has no hex float literals, and these are all exact
/// powers of two.
const fn pow2_neg(e: u32) -> f64 {
    f64::from_bits(((1023 - e) as u64) << 52)
}

/// The relative rounding a chain of `n` fp32 operations adds.
///
/// Upstream: `attention_range.zig:7  fn gamma`.
fn gamma(n: f64) -> f64 {
    n * U / (1.0 - n * U)
}

/// A form's fp32 arithmetic, as the range needs it; each count is in
/// roundings of 2^-24.
///
/// Upstream: `attention_range.zig:12  pub const Form`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Form {
    /// A score's spread over sum |q k|: lanes' fma chains and a xor tree, or
    /// mma steps and slice sums.
    pub score: f64,
    /// `__expf` (2 + 1.173 |x| ulps), else `expf` (2 ulps).
    pub fast_exp: bool,
    /// The merge's exp(m_c - M) of each chunk's weights (decode), on top of
    /// the weights' own.
    pub chunk_exp: bool,
    /// P's error into P x V, relative: bf16 2^-8, two bf16 halves 2^-16,
    /// fp32 0.
    pub p_rel: f64,
    /// An fp32 P cut toward zero as it enters P x V, relative and one-sided
    /// (the M5's tensor units).
    pub p_cut: f64,
    /// The chains of o's terms p v and of l's terms p, as roundings of their
    /// terms' magnitude.
    pub num: f64,
    pub den: f64,
    /// Roundings on a score past its dot (Metal's fp32 SCALE * log2e: 4),
    /// and in the final division (fast: 3).
    pub score_round: f64,
    pub div: f64,
    /// A weight's exp as (a + b |x|) ulps of 2^-23, in place of
    /// `fast_exp`'s.
    pub exp_ulps: Option<[f64; 2]>,
    /// The scores' max keeps a NaN (Metal's softmax), where `max` drops it.
    pub nan_max: bool,
}

/// An mma k16 step's error in 2^-24 of |acc| + sum |a b|: 17 terms cut at
/// the largest's ulp, then rounded down.
///
/// Upstream: `attention_range.zig:36  pub const mma_step`.
pub const MMA_STEP: f64 = 36.0;

/// What the M5's tensor units keep of an fp32 operand: 10 mantissa bits, cut
/// toward zero.
///
/// Upstream: `attention_range.zig:39  pub const operand_cut`.
pub const OPERAND_CUT: f64 = 1.0 / 1024.0;

/// window_rows.cu's decode at head dim `d` over `n` keys: lanes' chains of
/// d / 32 then a 5-level tree, 256-key chunks.
///
/// Upstream: `attention_range.zig:42  pub fn decode`.
pub fn decode(d: usize, n: usize) -> Form {
    let chunks = (n / 256 + 2) as f64;
    Form {
        score: (d / 32 + 5) as f64,
        fast_exp: false,
        chunk_exp: true,
        p_rel: 0.0,
        p_cut: 0.0,
        num: 264.0 + chunks + 1.0,
        den: 13.0 + chunks + 1.0,
        score_round: 1.0,
        div: 1.0,
        exp_ulps: None,
        nan_max: false,
    }
}

/// Prompt rows over `n` keys: 8 mma steps a 128-dim slice, slices in order,
/// an fma a 32-key tile; P32: 4 P x V steps.
///
/// Upstream: `attention_range.zig:48  pub fn prompt`.
pub fn prompt(d: usize, n: usize, p32: bool) -> Form {
    let tiles = (n / 32 + 2) as f64;
    let steps = if p32 { 4.0 } else { 2.0 };
    Form {
        score: 8.0 * MMA_STEP + (d / 128) as f64,
        fast_exp: true,
        chunk_exp: false,
        p_rel: if p32 { pow2_neg(16) } else { pow2_neg(8) },
        p_cut: 0.0,
        num: MMA_STEP * steps + tiles + 2.0,
        den: tiles + 6.0,
        score_round: 1.0,
        div: 1.0,
        exp_ulps: None,
        nan_max: false,
    }
}

/// A head over `n` keys (k, v [n][d]): `point` float64's output, `half` how
/// far fp32 may land (w, tau: n scratch).
///
/// Upstream: `attention_range.zig:55  pub fn head`.
#[allow(clippy::too_many_arguments)]
pub fn head(
    q: &[f64],
    k: &[f64],
    v: &[f64],
    n: usize,
    d: usize,
    scale: f64,
    f: Form,
    w: &mut [f64],
    tau: &mut [f64],
    point: &mut [f64],
    half: &mut [f64],
) {
    head_sink(q, k, v, n, d, scale, f, None, w, tau, point, half);
}

/// [`head`] with a sink: a score of its own whose weight joins l and whose
/// value is 0 (none: no sink).
///
/// Upstream: `attention_range.zig:60  pub fn headSink`.
#[allow(clippy::too_many_arguments)]
pub fn head_sink(
    q: &[f64],
    k: &[f64],
    v: &[f64],
    n: usize,
    d: usize,
    scale: f64,
    f: Form,
    sink: Option<f64>,
    w: &mut [f64],
    tau: &mut [f64],
    point: &mut [f64],
    half: &mut [f64],
) {
    let mut m: f64 = f64::NEG_INFINITY;
    let mut dmax: f64 = 0.0;
    for j in 0..n {
        let mut s: f64 = 0.0;
        let mut a: f64 = 0.0;
        for e in 0..d {
            let p = q[e] * k[j * d + e];
            s += p;
            a += p.abs();
        }
        w[j] = s * scale;
        tau[j] = f.score * U * a * scale.abs() + f.score_round * U * w[j].abs();
        m = if f.nan_max && (w[j].is_nan() || m.is_nan()) {
            f64::NAN
        } else {
            m.max(w[j])
        };
        if tau[j].is_finite() {
            dmax = dmax.max(tau[j]);
        }
    }
    if let Some(sv) = sink {
        m = m.max(sv);
    }
    let mut l: f64 = 0.0;
    let mut tmax: f64 = 0.0;
    let mut vmax: f64 = 0.0;
    for j in 0..n {
        // |the computed s_j - max| at most
        let x = (m - w[j]) + 2.0 * dmax;
        w[j] = (w[j] - m).exp();
        l += w[j];
        tau[j] = exp_error(f, tau[j], x).exp_m1();
        if tau[j].is_finite() {
            tmax = tmax.max(tau[j]);
        }
    }
    // the sink's weight: no dot, only its exp, and a value of 0
    let mut ws: f64 = 0.0;
    let mut ts: f64 = 0.0;
    if let Some(sv) = sink {
        ws = (sv - m).exp();
        l += ws;
        ts = exp_error(f, 0.0, (m - sv) + 2.0 * dmax).exp_m1();
        if ts.is_finite() {
            tmax = tmax.max(ts);
        }
    }
    for x in &v[0..n * d] {
        if x.is_finite() {
            vmax = vmax.max(x.abs());
        }
    }
    // scores too far apart for the spread's first order: any finite value
    let big = tmax >= 0.5;
    let kappa = (1.0 + tmax) / (1.0 - tmax);
    let tiny = (n + 8) as f64 * pow2_neg(120) * (1.0 + vmax);
    for e in 0..d {
        let mut o: f64 = 0.0;
        for j in 0..n {
            o += w[j] * v[j * d + e];
        }
        o /= l;
        point[e] = o;
        if !o.is_finite() || big {
            half[e] = if big { f64::INFINITY } else { 0.0 };
            continue;
        }
        let mut r: f64 = 0.0;
        let mut dv: f64 = 0.0;
        for j in 0..n {
            // weight 0 (score -inf): an infinite value made point NaN above;
            // skip its unbounded tau
            if w[j] == 0.0 {
                continue;
            }
            let x = v[j * d + e];
            r += w[j] * x.abs();
            dv += w[j] * tau[j] * (x - o).abs();
        }
        if ws != 0.0 {
            dv += ws * ts * o.abs();
        }
        r /= l;
        dv /= l;
        let e1 = dv / (1.0 - tmax);
        let en = (gamma(f.num) + f.p_rel) * r * kappa;
        let base = o.abs() + e1 + en;
        half[e] = (e1 + en + (gamma(f.den) + f.div * U) * base) * (1.0 + pow2_neg(20)) + tiny;
    }
}

/// A weight's error before expm1: its score's spread `t` plus its exp's at
/// |s - max| <= x.
///
/// Upstream: `attention_range.zig:129  fn expError`.
fn exp_error(f: Form, t: f64, x: f64) -> f64 {
    let mut e = t
        + U * x
        + match f.exp_ulps {
            Some(c) => (c[0] + c[1] * x) * pow2_neg(23),
            None => {
                if f.fast_exp {
                    (3.0 + 1.2 * x) * pow2_neg(23)
                } else {
                    pow2_neg(22)
                }
            }
        };
    if f.chunk_exp {
        e += pow2_neg(22) + U * x;
    }
    e
}

/// P's cut after [`head`] (`w`, `tau` as it left them): each p only shrinks,
/// so positive values move o down, negative up.
///
/// Upstream: `attention_range.zig:136  pub fn cutSides`.
#[allow(clippy::too_many_arguments)]
pub fn cut_sides(
    f: Form,
    w: &[f64],
    tau: &[f64],
    v: &[f64],
    n: usize,
    d: usize,
    down: &mut [f64],
    up: &mut [f64],
) {
    let mut l: f64 = 0.0;
    let mut tmax: f64 = 0.0;
    for j in 0..n {
        l += w[j];
        if tau[j].is_finite() {
            tmax = tmax.max(tau[j]);
        }
    }
    let kappa = (1.0 + tmax) / (1.0 - tmax);
    for e in 0..d {
        let mut pos: f64 = 0.0;
        let mut neg: f64 = 0.0;
        for j in 0..n {
            let x = v[j * d + e];
            if x > 0.0 {
                pos += w[j] * x;
            } else {
                neg -= w[j] * x;
            }
        }
        let finite = pos.is_finite() && neg.is_finite() && tmax < 0.5;
        down[e] = if finite {
            f.p_cut * pos / l * kappa * (1.0 + pow2_neg(20))
        } else {
            0.0
        };
        up[e] = if finite {
            f.p_cut * neg / l * kappa * (1.0 + pow2_neg(20))
        } else {
            0.0
        };
    }
}

/// A bf16 output's ends, point - half - down to point + half + up, each
/// rounded to nearest as the output is.
///
/// Upstream: `attention_range.zig:158  pub fn ends`.
pub fn ends(point: f64, half: f64, down: f64, up: f64) -> [f64; 2] {
    [
        bf16_round::bf16(point - half - down),
        bf16_round::bf16(point + half + up),
    ]
}

/// A bf16 output's allowance: the range's half width and the cut's wider
/// side, plus the output's rounding.
///
/// Upstream: `attention_range.zig:163  pub fn allowBf16`.
pub fn allow_bf16(point: f64, half: f64, down: f64, up: f64) -> f64 {
    if !point.is_finite() {
        return 0.0;
    }
    if !half.is_finite() {
        // scores too far apart for the first order: any value
        return f64::MAX;
    }
    let h = half + down.max(up);
    h + pow2_neg(8) * (point.abs() + h) + pow2_neg(133)
}

/// A bf16 output's signed interval: its range's rounded ends, open where
/// float64 or the range is not finite.
///
/// Upstream: `attention_range.zig:171  pub fn intervalBf16`.
pub fn interval_bf16(point: f64, half: f64, down: f64, up: f64) -> [f64; 2] {
    if !point.is_finite() || !half.is_finite() {
        return [-f64::MAX, f64::MAX];
    }
    ends(point, half, down, up)
}

/// What a check saw: outputs whose range holds one bf16 value, several, and
/// outputs non-finite in float64.
///
/// Upstream: `attention_range.zig:177  pub const Stats`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub decided: usize,
    pub ranged: usize,
    pub nonfinite: usize,
}

/// bf16 bits in value order, -0 just below +0 (NaN bits fall outside every
/// finite range).
///
/// Upstream: `attention_range.zig:180  fn key`.
fn key(b: u16) -> i32 {
    if b & 0x8000 != 0 {
        -i32::from(b & 0x7fff) - 1
    } else {
        b as i32
    }
}

/// Upstream: `attention_range.zig:184  fn bitsOf`.
fn bits_of(v: f64) -> u16 {
    bf16_round::bits(bf16_round::bf16(v) as f32)
}

/// bf16 bits `got` in point +- half's ends rounded to bf16, in value order
/// (-0 < +0); NaN for NaN; infinities by bits.
///
/// Upstream: `attention_range.zig:189  pub fn within`.
pub fn within(point: f64, half: f64, got: u16, stats: &mut Stats) -> bool {
    let nan = got & 0x7f80 == 0x7f80 && got & 0x7f != 0;
    if point.is_nan() {
        stats.nonfinite += 1;
        return nan;
    }
    if point.is_infinite() {
        stats.nonfinite += 1;
        return got == bits_of(point);
    }
    let lo = bits_of(point - half);
    let hi = bits_of(point + half);
    if lo == hi {
        stats.decided += 1;
    } else {
        stats.ranged += 1;
    }
    !nan && key(lo) <= key(got) && key(got) <= key(hi)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `attention_range.zig:205  test "one key gives its value; a
    /// range's ends, -0 below +0, NaN only for NaN, infinities by their
    /// bits"`.
    #[test]
    fn one_key_gives_its_value_and_edges_keep_their_order() {
        let mut w = [0f64; 2];
        let mut t = [0f64; 2];
        let mut pt = [0f64; 2];
        let mut hf = [0f64; 2];
        head(
            &[1.0, 0.0],
            &[1.0, 0.0, 1.0, 0.0],
            &[2.0, 4.0, 6.0, 8.0],
            1,
            2,
            1.0,
            decode(256, 1),
            &mut w,
            &mut t,
            &mut pt,
            &mut hf,
        );
        assert_eq!(pt, [2.0, 4.0]);
        let mut st = Stats::default();
        assert!(within(2.0, hf[0], 0x4000, &mut st)); // 2.0
        assert!(!within(2.0, hf[0], 0x4001, &mut st));
        assert!(!within(2.0, hf[0], 0x0000, &mut st));
        assert_eq!(st.decided, 3);
        // a range across zero holds both zeros; one below zero holds -0 and
        // not +0
        assert!(within(0.0, pow2_neg(140), 0x8000, &mut st));
        assert!(within(0.0, pow2_neg(140), 0x0000, &mut st));
        assert!(within(-pow2_neg(140), pow2_neg(142), 0x8000, &mut st));
        assert!(!within(-pow2_neg(140), pow2_neg(142), 0x0000, &mut st));
        // NaN only for NaN (either sign), infinities by their bits
        assert!(within(f64::NAN, 0.0, 0xffc1, &mut st));
        assert!(!within(f64::NAN, 0.0, 0x7f80, &mut st));
        assert!(!within(1e300, 1e300, 0x7fc0, &mut st));
        assert!(within(f64::NEG_INFINITY, 0.0, 0xff80, &mut st));
        assert!(!within(f64::NEG_INFINITY, 0.0, 0x7f80, &mut st));
        // a range whose upper end rounds to +Inf holds +Inf, and the largest
        // finite, but not zero
        assert!(within(3.3e38, 1e37, 0x7f80, &mut st));
        assert!(within(3.3e38, 1e37, 0x7f7f, &mut st));
        assert!(!within(3.3e38, 1e37, 0x0000, &mut st));
    }

    /// Upstream: `attention_range.zig:234  test "a weight's spread moves an
    /// output by about its share of |v - o|"`.
    #[test]
    fn a_weights_spread_moves_an_output_by_about_its_share() {
        let mut w = [0f64; 2];
        let mut t = [0f64; 2];
        let mut pt = [0f64; 1];
        let mut hf = [0f64; 1];
        // two keys of equal score: o is the mean; the range grows with the
        // scores' magnitude
        head(
            &[1.0],
            &[3.0, 3.0],
            &[0.0, 1.0],
            2,
            1,
            1.0,
            prompt(256, 2, true),
            &mut w,
            &mut t,
            &mut pt,
            &mut hf,
        );
        assert_eq!(pt[0], 0.5);
        let small = hf[0];
        head(
            &[1.0],
            &[30.0, 30.0],
            &[0.0, 1.0],
            2,
            1,
            1.0,
            prompt(256, 2, true),
            &mut w,
            &mut t,
            &mut pt,
            &mut hf,
        );
        assert!(hf[0] > small && hf[0] < pow2_neg(9));
    }

    /// Upstream: `attention_range.zig:247  test "the cut widens a range on
    /// one side: down by positive values' share, up by negative values'"`.
    #[test]
    fn the_cut_widens_a_range_on_one_side() {
        let mut w = [0f64; 2];
        let mut t = [0f64; 2];
        let mut pt = [0f64; 2];
        let mut hf = [0f64; 2];
        let mut down = [0f64; 2];
        let mut up = [0f64; 2];
        let mut f = prompt(256, 2, false);
        f.p_rel = 0.0;
        f.p_cut = OPERAND_CUT;
        // equal scores, values 2 and 6 in one column, -2 and -6 in the
        // other: o = 4 and -4
        head(
            &[1.0, 0.0],
            &[1.0, 0.0, 1.0, 0.0],
            &[2.0, -2.0, 6.0, -6.0],
            2,
            2,
            1.0,
            f,
            &mut w,
            &mut t,
            &mut pt,
            &mut hf,
        );
        cut_sides(f, &w, &t, &[2.0, -2.0, 6.0, -6.0], 2, 2, &mut down, &mut up);
        assert_eq!(pt, [4.0, -4.0]);
        assert!(down[0] >= 4.0 * OPERAND_CUT && down[0] < 4.01 * OPERAND_CUT && up[0] == 0.0);
        assert!(up[1] >= 4.0 * OPERAND_CUT && up[1] < 4.01 * OPERAND_CUT && down[1] == 0.0);
    }
}
