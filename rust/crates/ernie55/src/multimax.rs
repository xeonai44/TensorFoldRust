//! ERNIE 5.5's MultiMax on the fp32 logits:
//! `x + t0 relu(r0-x) + t1 relu(x-r1) + t2 relu(r2-x)^2 + t3 relu(x-r3)^2`.
//!
//! Port of `zig/src/families/ernie5_5/multimax.zig` (57 lines).

/// The head's learned ranges and weights (`multimax_ranges`, `multimax_ts`),
/// stored bf16 `[4]` and widened exactly.
///
/// Upstream: `multimax.zig:5  pub const Coeffs`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Coeffs {
    pub ranges: [f32; 4],
    pub ts: [f32; 4],
}

impl Coeffs {
    /// From the stored bf16 words.
    ///
    /// Upstream: `multimax.zig:9  pub fn fromBf16`.
    pub fn from_bf16(ranges: [u16; 4], ts: [u16; 4]) -> Coeffs {
        Coeffs {
            ranges: ranges.map(widen),
            ts: ts.map(widen),
        }
    }
}

fn widen(h: u16) -> f32 {
    f32::from_bits(u32::from(h) << 16)
}

/// torch.relu as the vendor's kernel writes it (`v <= 0 ? 0 : v`): NaN stays
/// NaN, -0 becomes +0.
///
/// Upstream: `multimax.zig:22  pub fn relu`.
pub trait Relu {
    fn relu(self) -> Self;
}

impl Relu for f32 {
    fn relu(self) -> f32 {
        if self <= 0.0 { 0.0 } else { self }
    }
}

impl Relu for f64 {
    fn relu(self) -> f64 {
        if self <= 0.0 { 0.0 } else { self }
    }
}

/// The kernel's relu.
pub fn relu<T: Relu>(v: T) -> T {
    v.relu()
}

/// One logit in fp32, each step rounded once in the vendor's order and none
/// fused: the kernel's bits.
///
/// Upstream: `multimax.zig:27  pub fn apply`.
pub fn apply(x: f32, k: Coeffs) -> f32 {
    let a = relu(k.ranges[0] - x);
    let b = relu(x - k.ranges[1]);
    let c = relu(k.ranges[2] - x);
    let d = relu(x - k.ranges[3]);
    let mut y = x + k.ts[0] * a;
    y += k.ts[1] * b;
    y += k.ts[2] * (c * c);
    y + k.ts[3] * (d * d)
}

/// The formula in float64 (the contract's reference) and the sum of its five
/// terms' magnitudes (its bound's scale).
///
/// Upstream: `multimax.zig:40  pub const Reference`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Reference {
    pub value: f64,
    pub mag: f64,
}

/// The f64 reference of [`apply`].
///
/// Upstream: `multimax.zig:42  pub fn reference`.
pub fn reference(x: f32, k: Coeffs) -> Reference {
    let mut out = Reference {
        value: 0.0,
        mag: 0.0,
    };
    for t in terms(x, k) {
        out.value += t;
        out.mag += t.abs();
    }
    out
}

/// The five terms in float64, for gate 4's replay of the sum in another
/// accumulator.
///
/// Upstream: `multimax.zig:52  pub fn terms`.
pub fn terms(x32: f32, k: Coeffs) -> [f64; 5] {
    let x = f64::from(x32);
    let c = relu(f64::from(k.ranges[2]) - x);
    let d = relu(x - f64::from(k.ranges[3]));
    [
        x,
        f64::from(k.ts[0]) * relu(f64::from(k.ranges[0]) - x),
        f64::from(k.ts[1]) * relu(x - f64::from(k.ranges[1])),
        f64::from(k.ts[2]) * (c * c),
        f64::from(k.ts[3]) * (d * d),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_core::contract::zig_random::Random;

    /// Upstream `multimax_test.zig:5 k`.
    const K: Coeffs = Coeffs {
        ranges: [-12.5, 15.25, -20.0, 25.0],
        ts: [0.375, -0.5, 0.01953125, -0.0078125],
    };

    /// Upstream `multimax_test.zig:7 fn fused`: an FMA per term.
    fn fused(x: f32, c: Coeffs) -> f32 {
        let a = relu(c.ranges[0] - x);
        let b = relu(x - c.ranges[1]);
        let lo = relu(c.ranges[2] - x);
        let hi = relu(x - c.ranges[3]);
        let mut y = c.ts[0].mul_add(a, x);
        y = c.ts[1].mul_add(b, y);
        y = c.ts[2].mul_add(lo * lo, y);
        c.ts[3].mul_add(hi * hi, y)
    }

    /// Upstream: `multimax_test.zig:18  test "each step rounds once in the
    /// vendor's order: an fma per term gives another fp32 here"`.
    #[test]
    fn each_step_rounds_once_in_the_vendors_order_an_fma_per_term_gives_another_fp32() {
        let x = f32::from_bits(0xc23dfa66);
        assert_eq!(apply(x, K).to_bits(), 0xc19cdb08);
        assert_ne!(fused(x, K).to_bits(), 0xc19cdb08);
    }

    /// Upstream: `multimax_test.zig:24  test "relu keeps NaN and turns -0 into
    /// +0, as torch.relu"`.
    #[test]
    fn relu_keeps_nan_and_turns_negative_zero_into_positive_zero_as_torch_relu() {
        assert!(relu(f32::NAN).is_nan());
        assert_eq!(relu(-0.0f32).to_bits(), 0);
        assert_eq!(relu(-3.0f32), 0.0);
        assert_eq!(relu(2.5f32), 2.5);
    }

    /// Upstream: `multimax_test.zig:31  test "non-finite logits take float64's
    /// classes"`.
    #[test]
    fn non_finite_logits_take_float64s_classes() {
        for x in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let got = apply(x, K);
            let want = reference(x, K).value;
            assert_eq!(want.is_nan(), got.is_nan());
            if !want.is_nan() {
                assert_eq!(want, f64::from(got));
            }
        }
        // +Inf meets t1 < 0: Inf + -Inf
        assert!(apply(f32::INFINITY, K).is_nan());
    }

    /// Upstream: `multimax_test.zig:42  test "bf16 coefficients widen to fp32
    /// exactly"`.
    #[test]
    fn bf16_coefficients_widen_to_fp32_exactly() {
        let c = Coeffs::from_bf16(
            [0xc148, 0x4174, 0xc1a0, 0x41c8],
            [0x3ec0, 0xbf00, 0x3ca0, 0xbc00],
        );
        assert_eq!(c.ranges, K.ranges);
        assert_eq!(c.ts, K.ts);
    }

    /// Upstream: `multimax_test.zig:48  test "the fp32 steps stay within
    /// float64's value by gamma(8) of the terms' magnitude"`.
    ///
    /// Adaptation: Zig's `Random.float(f32)` draws f32 directly; the core
    /// restatement exposes `float() -> f64`, so the uniform draw is cast to
    /// f32 here. The bound is a property over the range, not a pinned stream.
    #[test]
    fn the_fp32_steps_stay_within_float64s_value_by_gamma_8_of_the_terms_magnitude() {
        let mut prng = Random::new(0x6d6d);
        let unit = 1.0f64 / 16_777_216.0; // 0x1p-24
        let g8 = 8.0 * unit / (1.0 - 8.0 * unit);
        for _ in 0..100_000 {
            let x = ((prng.float() * 2.0 - 1.0) * 48.0) as f32;
            let r = reference(x, K);
            assert!((f64::from(apply(x, K)) - r.value).abs() <= g8 * r.mag);
        }
    }

    /// Port-added: the earlier widening/relu/kernel/reference spot checks.
    /// Upstream's five walks in `multimax_test.zig` are mirrored above.
    #[test]
    fn the_multimax_steps_and_reference() {
        let one = 0x3f80u16; // bf16 1.0
        let k = Coeffs::from_bf16([one; 4], [one, 0, 0, 0]);
        assert_eq!(k.ranges, [1.0; 4]);
        assert_eq!(k.ts, [1.0, 0.0, 0.0, 0.0]);
        // relu: -0 becomes +0, NaN stays NaN
        assert_eq!(relu(-0.0f32).to_bits(), 0);
        assert!(relu(f32::NAN).is_nan());
        assert_eq!(relu(-1.0f32), 0.0);
        assert_eq!(relu(2.0f64), 2.0);
        // x + relu(1 - x): 0.5 -> 1, 2 -> 2
        assert_eq!(apply(0.5, k), 1.0);
        assert_eq!(apply(2.0, k), 2.0);
        // with every ts zero the output is the input
        let zero = Coeffs::from_bf16([one; 4], [0; 4]);
        assert_eq!(apply(0.25, zero), 0.25);
        let r = reference(0.5, k);
        assert_eq!(r.value, 1.0);
        assert_eq!(r.mag, 1.0);
        assert_eq!(terms(0.5, k).len(), 5);
    }
}
