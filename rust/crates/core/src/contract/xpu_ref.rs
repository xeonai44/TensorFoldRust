//! The XPU glue's float64 references: the normed and residual rows, the gated
//! row, the SwiGLU, embed and argmax.
//!
//! Port of `zig/src/core/contract/xpu_ref.zig` (401 lines). The allocator
//! arguments are owned `Vec` temporaries or caller slices, and f16 rounding
//! reuses [`crate::exl3_format`]'s exact half conversion (Rust's `f16` is
//! unstable).

pub use crate::contract::xpu_attn_ref as attention;
pub use crate::contract::xpu_merge_ref as merge;
pub use crate::contract::xpu_pref_ref as prefix;
use crate::contract::rows::{self, Order};
use crate::contract::{self as c, Accum, Shape};

/// glue.cl's GS, the group the glue's row sums cover, and ASC, the scale it
/// stores them at.
///
/// Upstream: `xpu_ref.zig:16  pub const GS`.
pub const GS: usize = 64;
/// Upstream: `xpu_ref.zig:17  pub const ASC`.
pub const ASC: f64 = 256.0;

/// A value rounded to bf16, round to nearest even, NaN and infinities kept:
/// glue.cl's rbf.
///
/// Upstream: `xpu_ref.zig:20  pub fn bf16Round`.
pub fn bf16_round(v: f64) -> f64 {
    f64::from(c::from_bf16(c::to_bf16(v as f32)))
}

/// A value rounded to fp16, round to nearest even, out of range to an
/// infinity: glue.cl's convert_half_rte.
///
/// Upstream: `xpu_ref.zig:25  pub fn f16Round`.
pub fn f16_round(v: f64) -> f64 {
    crate::exl3_format::f64_of_f16_bits(crate::exl3_format::f64_of_f16_rounded(v))
}

/// glue.cl's silu: x / (1 + e^-x), NaN for -Inf as x * sigmoid(x) gives.
///
/// Upstream: `xpu_ref.zig:30  pub fn silu`.
pub fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

/// The normed row's sum of squares: a lane every 512th block, the sub-group's
/// tree, then the group sums in order.
///
/// Upstream: `xpu_ref.zig:35  pub fn normDepth`.
pub fn norm_depth(dec: bool, s: Shape) -> usize {
    s.n / 512 + if dec { 36 } else { 12 }
}

/// The gated row's sum of squares: eight a lane, the sub-group's tree.
///
/// Upstream: `xpu_ref.zig:40  pub fn gatedDepth`.
pub fn gated_depth(_: Shape) -> usize {
    12
}

/// The SwiGLU row sums: a lane's share of a group, the sub-group's tree.
///
/// Upstream: `xpu_ref.zig:45  pub fn sumsDepth`.
pub fn sums_depth(_: Shape) -> usize {
    GS / 16 + 4
}

/// One call's norm: the kernel's eps and whether it is the 512-work-item
/// decode form.
///
/// Upstream: `xpu_ref.zig:50  pub const Norm`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Norm {
    pub dec: bool,
    pub eps: f32,
}

/// xr: the residual the norm reads, bf16(x + r) when there is one, else x as
/// it lies.
fn residual(x: &[f64], r: &[f64], i: usize, has_r: bool) -> f64 {
    if has_r { bf16_round(x[i] + r[i]) } else { x[i] }
}

/// The normed row, fp16(bf16(rms(x) · w)), beside the residual it reads; mag
/// is the sums' share of each output.
///
/// Upstream: `xpu_ref.zig:58  pub fn normedRow`.
///
/// # Panics
/// When `want`, `mag` or the inputs are shorter than `shape.rows * shape.n`.
#[allow(clippy::too_many_arguments)]
pub fn normed_row(
    x: &[f64],
    r: &[f64],
    w: &[f64],
    n: Norm,
    shape: Shape,
    has_r: bool,
    want: &mut [f64],
    mag: &mut [f64],
) {
    let d = shape.n;
    let mut t = vec![0f64; d];
    for row in 0..shape.rows {
        let base = row * d;
        for (j, v) in t.iter_mut().enumerate() {
            let xr = residual(x, r, base + j, has_r);
            *v = xr * xr;
        }
        let mut ss: f64 = 0.0;
        for &v in &t {
            ss += v;
        }
        let inv = 1.0 / (ss / d as f64 + f64::from(n.eps)).sqrt();
        for j in 0..d {
            let xr = residual(x, r, base + j, has_r);
            let y = f16_round(bf16_round(xr * inv * w[j]));
            want[base + j] = y;
            mag[base + j] = y.abs() / 2.0; // y ~ ss^-1/2: an error in the sum moves it by half
        }
    }
}

/// The residual the kernel writes in place, bf16(x + r) widened: one
/// rounding, no sums.
///
/// Upstream: `xpu_ref.zig:80  pub fn residualRow`.
pub fn residual_row(x: &[f64], r: &[f64], shape: Shape, want: &mut [f64], mag: &mut [f64]) {
    for i in 0..shape.rows * shape.n {
        want[i] = residual(x, r, i, true);
        mag[i] = 0.0;
    }
}

/// The normed row if its sum of squares ran in `acc` in `order`, the rest of
/// the arithmetic exact.
///
/// Upstream: `xpu_ref.zig:88  pub fn simulateNormed`.
#[allow(clippy::too_many_arguments)]
pub fn simulate_normed(
    x: &[f64],
    r: &[f64],
    w: &[f64],
    n: Norm,
    shape: Shape,
    has_r: bool,
    acc: Accum,
    order: Order,
    out: &mut [f64],
) {
    let d = shape.n;
    let mut t = vec![0f64; d];
    for row in 0..shape.rows {
        let base = row * d;
        for (j, v) in t.iter_mut().enumerate() {
            let xr = residual(x, r, base + j, has_r);
            *v = xr * xr;
        }
        let ss = rows::sum_in(acc, order, &t);
        let inv = 1.0 / (ss / d as f64 + f64::from(n.eps)).sqrt();
        for j in 0..d {
            out[base + j] = residual(x, r, base + j, has_r) * inv * w[j];
        }
    }
}

/// The gated row, fp16(bf16(silu(z) · rms(y) · w)), a head of 128 a
/// sub-group; mag is the sums' share of each output.
///
/// Upstream: `xpu_ref.zig:104  pub fn gatedRow`.
pub fn gated_row(
    y: &[f64],
    z: &[f64],
    w: &[f64],
    eps: f32,
    shape: Shape,
    want: &mut [f64],
    mag: &mut [f64],
) {
    let vd = shape.n;
    let mut t = vec![0f64; 128];
    for row in 0..shape.rows {
        let mut head: usize = 0;
        while head < vd {
            for (j, v) in t.iter_mut().enumerate() {
                let yv = y[row * vd + head + j];
                *v = yv * yv;
            }
            let mut ss: f64 = 0.0;
            for &v in &t {
                ss += v;
            }
            let inv = 1.0 / (ss / 128.0 + f64::from(eps)).sqrt();
            for (j, &wj) in w.iter().enumerate().take(128) {
                let i = row * vd + head + j;
                let yv = f16_round(bf16_round(silu(z[i]) * (y[i] * inv * wj)));
                want[i] = yv;
                mag[i] = yv.abs() / 2.0;
            }
            head += 128;
        }
    }
}

/// The gated row if each head's sum of squares ran in `acc` in `order`, the
/// rest of the arithmetic exact.
///
/// Upstream: `xpu_ref.zig:129  pub fn simulateGated`.
#[allow(clippy::too_many_arguments)]
pub fn simulate_gated(
    y: &[f64],
    z: &[f64],
    w: &[f64],
    eps: f32,
    shape: Shape,
    acc: Accum,
    order: Order,
    out: &mut [f64],
) {
    let vd = shape.n;
    let mut t = vec![0f64; 128];
    for row in 0..shape.rows {
        let mut head: usize = 0;
        while head < vd {
            for (j, v) in t.iter_mut().enumerate() {
                let yv = y[row * vd + head + j];
                *v = yv * yv;
            }
            let ss = rows::sum_in(acc, order, &t);
            let inv = 1.0 / (ss / 128.0 + f64::from(eps)).sqrt();
            for (j, &wj) in w.iter().enumerate().take(128) {
                let i = row * vd + head + j;
                out[i] = silu(z[i]) * (y[i] * inv * wj);
            }
            head += 128;
        }
    }
}

/// The SwiGLU activation, fp16(bf16(silu(g) · u)), gate at column c and up at
/// Q27_FF + c.
///
/// Upstream: `xpu_ref.zig:151  pub fn swigluAct`.
pub fn swiglu_act(gu: &[f64], ff: usize, want: &mut [f64], mag: &mut [f64]) {
    for i in 0..want.len() {
        let row = i / ff;
        let col = i % ff;
        let g = gu[row * 2 * ff + col];
        let u = gu[row * 2 * ff + ff + col];
        want[i] = f16_round(bf16_round(silu(g) * u));
        mag[i] = 0.0;
    }
}

/// The SwiGLU row sums, mean(act) · ASC a group of GS before the fp16 store
/// the bound allows, Inf past fp16's range.
///
/// Upstream: `xpu_ref.zig:163  pub fn swigluSums`.
pub fn swiglu_sums(act: &[f64], ff: usize, want: &mut [f64], mag: &mut [f64]) {
    let groups = ff / GS;
    for row in 0..act.len() / ff {
        for g in 0..groups {
            let mut sum: f64 = 0.0;
            let mut abs: f64 = 0.0;
            for &v in &act[row * ff + g * GS..][..GS] {
                sum += v;
                abs += v.abs();
            }
            let s = sum / GS as f64 * ASC;
            want[row * groups + g] = if f16_round(s).is_infinite() {
                f16_round(s)
            } else {
                s
            };
            mag[row * groups + g] = abs / GS as f64 * ASC;
        }
    }
}

/// The SwiGLU row sums if each group's sum ran in `acc` in `order`, the rest
/// of the arithmetic exact.
///
/// Upstream: `xpu_ref.zig:179  pub fn simulateSums`.
pub fn simulate_sums(act: &[f64], ff: usize, acc: Accum, order: Order, out: &mut [f64]) {
    let groups = ff / GS;
    for row in 0..act.len() / ff {
        for g in 0..groups {
            let t = &act[row * ff + g * GS..][..GS];
            out[row * groups + g] = rows::sum_in(acc, order, t) / GS as f64 * ASC;
        }
    }
}

/// The embedding value glue.cl's embed stores: bf16(q · s + b), the product
/// and the sum in fp32, one bf16 rounding.
///
/// Upstream: `xpu_ref.zig:190  pub fn embedValue`.
pub fn embed_value(q: f64, s: f64, b: f64) -> f64 {
    let p = (q * s) as f32; // q <= 15 and s bf16: exact in fp32
    let sum = p + b as f32;
    f64::from(c::from_bf16(c::to_bf16(sum)))
}

/// The pick glue_quant.cl's argmax gives: a NaN skipped, the largest above
/// -Inf, the lowest index on a tie.
///
/// Upstream: `xpu_ref.zig:197  pub fn argmaxPick`.
pub fn argmax_pick(row: &[f64]) -> i32 {
    let mut best: f64 = f64::NEG_INFINITY;
    let mut at: i32 = i32::MAX;
    for (i, &v) in row.iter().enumerate() {
        if v.is_nan() {
            continue;
        }
        if v > best {
            best = v;
            at = i as i32;
        }
    }
    at
}

/// The candidates glue_quant.cl's topk kernels keep: the `k` largest of a
/// finite row, the lower id first at a tie.
///
/// Upstream: `xpu_ref.zig:211  pub fn topkPick`.
pub fn topk_pick(row: &[f64], k: usize, vals: &mut [f64], ids: &mut [u32]) {
    if k == 0 {
        return;
    }
    let mut n: usize = 0;
    for (i, &v) in row.iter().enumerate() {
        if n == k && !matches!(v.partial_cmp(&vals[k - 1]), Some(std::cmp::Ordering::Greater)) {
            continue;
        }
        let mut j = if n < k { n } else { k - 1 };
        if n < k {
            n += 1;
        }
        while j > 0 && v > vals[j - 1] {
            vals[j] = vals[j - 1];
            ids[j] = ids[j - 1];
            j -= 1;
        }
        vals[j] = v;
        ids[j] = i as u32;
    }
}

/// Whether `row` holds a NaN or an infinity anywhere: the flag the topk
/// kernels raise over the whole row.
///
/// Upstream: `xpu_ref.zig:227  pub fn hasNonfinite`.
pub fn has_nonfinite(row: &[f64]) -> bool {
    row.iter().any(|v| !v.is_finite())
}

/// Every element of `row` that is a NaN, for the rule's check to see a planted
/// row.
///
/// Upstream: `xpu_ref.zig:233  pub fn hasNan`.
pub fn has_nan(row: &[f64]) -> bool {
    row.iter().any(|v| v.is_nan())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::{bound, class_of, Class, Elem, Spec};
    use crate::test_rng::Rng;

    /// Upstream: `xpu_ref.zig:238  test "bf16 and fp16 rounding keep NaN, keep
    /// infinities and round to nearest even"`.
    #[test]
    fn bf16_and_fp16_rounding_keep_nan_keep_infinities_and_round_to_nearest_even() {
        assert_eq!(bf16_round(1.00390625), 1.0); // halfway rounds to even
        assert_eq!(bf16_round(1.005859375), 1.0078125);
        assert!(bf16_round(f64::NAN).is_nan());
        assert_eq!(bf16_round(f64::INFINITY), f64::INFINITY);
        assert_eq!(f16_round(1.0), 1.0);
        assert_eq!(f16_round(1e6), f64::INFINITY);
        assert!(f16_round(f64::NAN).is_nan());
    }

    /// Upstream: `xpu_ref.zig:248  test "the normed row is the residual's norm,
    /// and its fp16 and bf16 replays lose the sum"`.
    #[test]
    fn the_normed_row_is_the_residuals_norm_and_its_fp16_and_bf16_replays_lose_the_sum() {
        let shape = Shape {
            rows: 2,
            n: 512,
            k: 512,
        };
        let mut x = vec![0f64; 2 * 512];
        let mut r = vec![0f64; 2 * 512];
        let mut w = vec![0f64; 512];
        let mut want = vec![0f64; 2 * 512];
        let mut mag = vec![0f64; 2 * 512];
        let mut got = vec![0f64; 2 * 512];
        let mut rng = Rng::new(7);
        for v in w.iter_mut() {
            *v = bf16_round(0.75 + rng.float() * 0.5);
        }
        for v in x.iter_mut() {
            *v = f64::from(rng.less_than(129) as i32 - 64);
        }
        for v in r.iter_mut() {
            *v = f16_round(0.0);
        }
        let n = Norm {
            dec: false,
            eps: 1e-6,
        };
        normed_row(&x, &r, &w, n, shape, false, &mut want, &mut mag);
        simulate_normed(
            &x,
            &r,
            &w,
            n,
            shape,
            false,
            Accum::F32,
            Order::Sequential,
            &mut got,
        );
        for (&g, &wv) in got.iter().zip(&want) {
            // the residual's rounding
            assert!((g - wv).abs() <= wv.abs() * 2f64.powi(-8) + 2f64.powi(-133));
        }
        // a bf16 sum loses a few output ulps; an fp16 sum overflows and gives 0
        simulate_normed(
            &x,
            &r,
            &w,
            n,
            shape,
            false,
            Accum::Bf16,
            Order::Sequential,
            &mut got,
        );
        let mut miss: f64 = 0.0;
        for (&g, &wv) in got.iter().zip(&want) {
            miss = miss.max((g - wv).abs() / (wv.abs() * 2f64.powi(-8) + 2f64.powi(-133)));
        }
        assert!(miss < 100.0); // a bf16 sum loses more than the output's rounding
        for v in x.iter_mut() {
            *v = f64::from(1024 + rng.less_than(4096 - 1024 + 1) as i32);
        }
        simulate_normed(
            &x,
            &r,
            &w,
            n,
            shape,
            false,
            Accum::F16,
            Order::Sequential,
            &mut got,
        );
        for &g in &got {
            assert_eq!(g, 0.0); // 512 squares of 1024 overflow fp16
        }
    }

    /// Upstream: `xpu_ref.zig:282  test "the residual rounds once to bf16 and
    /// keeps the classes"`.
    #[test]
    fn the_residual_rounds_once_to_bf16_and_keeps_the_classes() {
        let shape = Shape {
            rows: 1,
            n: 4,
            k: 4,
        };
        let x = [1.0, f64::NAN, f64::INFINITY, -0.0];
        let r = [0.25, 0.0, 1.0, 0.0];
        let mut want = [0f64; 4];
        let mut mag = [0f64; 4];
        residual_row(&x, &r, shape, &mut want, &mut mag);
        assert_eq!(want[0], bf16_round(1.25));
        assert_eq!(class_of(want[1]), Class::Nan);
        assert_eq!(class_of(want[2]), Class::PosInf);
        assert_eq!(want[3], 0.0);
    }

    /// Upstream: `xpu_ref.zig:295  test "the gated row follows its head's norm,
    /// and an fp16 replay of a large head overflows"`.
    #[test]
    fn the_gated_row_follows_its_heads_norm_and_an_fp16_replay_of_a_large_head_overflows() {
        let shape = Shape {
            rows: 1,
            n: 256,
            k: 256,
        };
        let y = vec![64.0; 256];
        let z = vec![1.0; 256];
        let w = vec![1.0; 256];
        let mut want = vec![0f64; 256];
        let mut mag = vec![0f64; 256];
        let mut got = vec![0f64; 256];
        gated_row(&y, &z, &w, 1e-6, shape, &mut want, &mut mag);
        // 128 squares of 64 are 524,288: exact in fp32, past fp16's range
        simulate_gated(
            &y,
            &z,
            &w,
            1e-6,
            shape,
            Accum::F32,
            Order::Sequential,
            &mut got,
        );
        for (&g, &wv) in got.iter().zip(&want) {
            assert!((g - wv).abs() <= mag[0] * 2.0 * 2f64.powi(-8) + 2f64.powi(-133));
        }
        simulate_gated(
            &y,
            &z,
            &w,
            1e-6,
            shape,
            Accum::F16,
            Order::Sequential,
            &mut got,
        );
        for &g in &got {
            assert_eq!(g, 0.0);
        }
    }

    /// Upstream: `xpu_ref.zig:321  test "the SwiGLU activation is silu(g) · u
    /// rounded once to bf16, and keeps the classes"`.
    #[test]
    fn the_swiglu_activation_is_silu_g_u_rounded_once_to_bf16_and_keeps_the_classes() {
        let gu = [1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 2.0, 1.0, 1.0, 1.0];
        let mut want = [0f64; 4];
        let mut mag = [0f64; 4];
        swiglu_act(&gu, 4, &mut want, &mut mag);
        assert_eq!(want[0], f16_round(bf16_round(silu(1.0) * 2.0)));
        assert_eq!(class_of(want[1]), Class::Nan);
        assert_eq!(class_of(want[2]), Class::PosInf);
        assert_eq!(class_of(want[3]), Class::Nan); // -Inf silu is NaN
    }

    /// Upstream: `xpu_ref.zig:332  test "the SwiGLU row sums are exact in fp32
    /// and their fp16 replay misses by more than the output's rounding"`.
    #[test]
    fn the_swiglu_row_sums_are_exact_in_fp32_and_their_fp16_replay_misses_by_more_than_the_outputs_rounding() {
        let ff = 128;
        let act = vec![f16_round(251.375); ff]; // silu(4) · 256, a f16 value whose group sum is 16,088
        let mut want = vec![0f64; ff / GS];
        let mut mag = vec![0f64; ff / GS];
        let mut got = vec![0f64; ff / GS];
        swiglu_sums(&act, ff, &mut want, &mut mag);
        simulate_sums(&act, ff, Accum::F32, Order::Sequential, &mut got);
        for (&g, &wv) in got.iter().zip(&want) {
            assert_eq!(wv, g);
        }
        simulate_sums(&act, ff, Accum::F16, Order::Sequential, &mut got);
        let mut miss: f64 = 0.0;
        for (&g, &wv) in got.iter().zip(&want) {
            miss = miss.max((g - wv).abs() / (2f64.powi(-11) * wv.abs() + 2f64.powi(-24)));
        }
        assert!(miss < 100.0); // the f16 output's rounding hides it
    }

    /// Upstream: `xpu_ref.zig:353  test "a SwiGLU row sum at an fp16 tie is not
    /// rounded in the reference, so either neighbour is within the bound"`.
    #[test]
    fn a_swiglu_row_sum_at_an_fp16_tie_is_not_rounded_in_the_reference_so_either_neighbour_is_within_the_bound() {
        let mut act = [0f64; GS];
        act[0] = -19.2890625 * GS as f64 / ASC; // the midpoint of fp16 -19.28125 and -19.296875
        let mut want = [0f64; 1];
        let mut mag = [0f64; 1];
        swiglu_sums(&act, GS, &mut want, &mut mag);
        assert_eq!(want[0], -19.2890625);
        let served = [Shape {
            rows: 1,
            n: GS,
            k: GS,
        }];
        let s = Spec {
            out: Elem::F16,
            ..Spec::new("", Accum::F32, sums_depth, Elem::F16, &served)
        };
        let b = bound(&s, served[0], want[0], mag[0]);
        for got in [-19.28125, -19.296875] {
            assert!((got - want[0]).abs() <= b);
        }
        assert!((-19.265625 - want[0]).abs() > b);
    }

    /// Upstream: `xpu_ref.zig:368  test "the embedding value rounds once to
    /// bf16 and keeps a NaN a NaN"`.
    #[test]
    fn the_embedding_value_rounds_once_to_bf16_and_keeps_a_nan_a_nan() {
        assert_eq!(embed_value(3.0, 0.5, 0.25), bf16_round(3.0 * 0.5 + 0.25));
        assert_eq!(class_of(embed_value(1.0, f64::NAN, 0.0)), Class::Nan);
        assert_eq!(class_of(embed_value(1.0, f64::NEG_INFINITY, 0.0)), Class::NegInf);
    }

    /// Upstream: `xpu_ref.zig:374  test "the argmax rule skips a NaN, takes the
    /// lowest index on a tie, and picks 0x7fffffff above nothing"`.
    #[test]
    fn the_argmax_rule_skips_a_nan_takes_the_lowest_index_on_a_tie_and_picks_max_above_nothing() {
        let row = [1.0, f64::NAN, 4.0, 4.0, f64::NEG_INFINITY];
        assert_eq!(argmax_pick(&row), 2);
        let nan_row = [f64::NAN, f64::NAN];
        assert_eq!(argmax_pick(&nan_row), i32::MAX);
        let inf_row = [f64::NEG_INFINITY, f64::NEG_INFINITY];
        assert_eq!(argmax_pick(&inf_row), i32::MAX);
        let high = [1.0, f64::INFINITY, f64::NAN];
        assert_eq!(argmax_pick(&high), 1);
        assert!(has_nan(&row));
    }

    /// Upstream: `xpu_ref.zig:386  test "the top-k rule keeps the largest by
    /// value, the lower id at a tie, and a signed zero ties with the other"`.
    #[test]
    fn the_top_k_rule_keeps_the_largest_by_value_the_lower_id_at_a_tie_and_a_signed_zero_ties_with_the_other() {
        let row = [1.0, 4.0, -0.0, 4.0, 0.0, 9.0, 4.0];
        let mut vals = [0f64; 4];
        let mut ids = [0u32; 4];
        topk_pick(&row, 4, &mut vals, &mut ids);
        assert_eq!(ids, [5, 1, 3, 6]);
        assert_eq!(vals, [9.0, 4.0, 4.0, 4.0]);
        topk_pick(&row, 2, &mut vals[..2], &mut ids[..2]);
        assert_eq!(ids[..2], [5, 1]);
        let zeros = [0.0, -0.0, -1.0, 0.0, -0.0];
        topk_pick(&zeros, 3, &mut vals[..3], &mut ids[..3]);
        assert_eq!(ids[..3], [0, 1, 3]);
        assert!(vals[1].is_sign_negative());
        assert!(has_nonfinite(&[1.0, f64::NEG_INFINITY]) && has_nonfinite(&[f64::NAN]));
        assert!(!has_nonfinite(&zeros));
    }
}
