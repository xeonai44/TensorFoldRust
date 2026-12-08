//! Activation rows in float64, the reference every backend's activation
//! kernels are checked against.
//!
//! Port of `zig/src/core/act_ref.zig` (226 lines): the activations and
//! their range forms at the kernels' rounding points, plus the float64
//! `erf` the exact GELU rides.

use crate::bf16_round::bf16;

pub fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// silu(gate) * up (upstream act_ref.zig:10 swiglu).
pub fn swiglu(gate: f64, up: f64) -> f64 {
    gate * sigmoid(gate) * up
}

/// SiTU (ERNIE 5.5, Kimi K3): beta tanh(gate / beta) sigmoid(gate) times
/// lin tanh(up / lin) (upstream act_ref.zig:15 situ).
pub fn situ(gate: f64, up: f64, beta: f64, lin: f64) -> f64 {
    beta * (gate / beta).tanh() * sigmoid(gate) * (lin * (up / lin).tanh())
}

/// situ's partial derivatives in gate and in up (upstream act_ref.zig:20
/// situSlopes).
pub fn situ_slopes(gate: f64, up: f64, beta: f64, lin: f64) -> [f64; 2] {
    let t = (gate / beta).tanh();
    let s = sigmoid(gate);
    let tu = (up / lin).tanh();
    let da = (1.0 - t * t) * s + beta * t * s * (1.0 - s);
    [da * lin * tu, beta * t * s * (1.0 - tu * tu)]
}

/// DFlash2's dynamic conv at one value: x k0 + prev k1 with the taps as
/// rounded (upstream act_ref.zig:29 dconv).
pub fn dconv(x: f64, prev: f64, k0: f64, k1: f64) -> f64 {
    x * k0 + prev * k1
}

/// A 4-bit affine table's value: q * scale + bias (upstream act_ref.zig:34
/// affine4; the `u4` is the low nibble of the u8).
pub fn affine4(q: u8, scale: f64, bias: f64) -> f64 {
    (q & 0xF) as f64 * scale + bias
}

/// mlx_lm's gelu_approx constants, sqrt(2 / pi) and 0.044715, as the fp32
/// values the kernels round to bf16.
pub const GELU_C0: f32 = 0.797_884_6;
pub const GELU_C1: f32 = 0.044715;

/// MLX's geglu at its bf16 rounding points (upstream act_ref.zig:43
/// geglu), tanh's value times (1 + t).
pub fn geglu(x: f64, up: f64, t: f64) -> f64 {
    let cube = bf16(x * x * x); // exact before its rounding for a bf16 x
    let inner = bf16(x + bf16(bf16(GELU_C1 as f64) * cube));
    let th = bf16((bf16(bf16(GELU_C0 as f64) * inner)).tanh() * (1.0 + t));
    bf16(bf16(bf16(0.5 * x) * bf16(1.0 + th)) * up)
}

/// tf_draft_swiglu's bf16 steps (upstream act_ref.zig:51 swigluRound),
/// exp's value times (1 + te), the reciprocal's (1 + td).
pub fn swiglu_round(g: f64, up: f64, te: f64, td: f64) -> f64 {
    let e = bf16(g.abs().exp() * (1.0 + te));
    let inv = bf16(1.0 / bf16(1.0 + e) * (1.0 + td));
    let sig = if g < 0.0 { inv } else { bf16(1.0 - inv) };
    bf16(bf16(g * sig) * up)
}

/// MLX's soft cap at its points (upstream act_ref.zig:59 softcap): the
/// fp32 value first, as the kernel.
pub fn softcap(x: f64, cap: f64, t: f64) -> f64 {
    let q = bf16((x / cap) as f32 as f64);
    let th = bf16(q.tanh() * (1.0 + t));
    bf16((th * cap) as f32 as f64)
}

/// softcap's float64 ends with tanhf within `spread` either way (monotone
/// in t).
pub fn softcap_range(x: f64, cap: f64, spread: f64) -> [f64; 2] {
    let a = softcap(x, cap, -spread);
    let b = softcap(x, cap, spread);
    if a.is_nan() || b.is_nan() {
        return [f64::NAN; 2];
    }
    [a.min(b), a.max(b)]
}

/// One of the two at its float64 ends: every fp32 libm value (tanh, exp)
/// and division within `spread` either way (upstream act_ref.zig:74
/// mlxRange).
pub fn mlx_range(geglu_: bool, x: f64, up: f64, spread: f64) -> [f64; 2] {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for a in [-spread, spread] {
        for b in [-spread, spread] {
            let v = if geglu_ {
                geglu(x, up, a)
            } else {
                swiglu_round(x, up, a, b)
            };
            if v.is_nan() {
                return [f64::NAN; 2];
            }
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    [lo, hi]
}

/// erf in float64 to about 1e-15: its Maclaurin series below 3, erfc's
/// continued fraction (60 terms) above, 1 past 6 (upstream act_ref.zig:87
/// erf).
pub fn erf(z: f64) -> f64 {
    if z.is_nan() {
        return z;
    }
    if z < 0.0 {
        return -erf(-z);
    }
    if z > 6.0 {
        return 1.0;
    }
    if z < 3.0 {
        let mut term = z; // z^(2n+1) (-1)^n / n!
        let mut sum: f64 = z;
        let mut n: f64 = 1.0;
        while n < 200.0 {
            term *= -z * z / n;
            let t = term / (2.0 * n + 1.0);
            sum += t;
            if t.abs() < 1e-18 * sum.abs() {
                break;
            }
            n += 1.0;
        }
        return sum * 2.0 / std::f64::consts::PI.sqrt();
    }
    let mut f = z;
    let mut k: f64 = 60.0;
    while k >= 1.0 {
        f = z + (k / 2.0) / f;
        k -= 1.0;
    }
    1.0 - (-z * z).exp() / (std::f64::consts::PI.sqrt() * f)
}

/// The fp32 error of 1 + erff(x f32(1 / sqrt 2)) as an absolute bound:
/// erff's 2 ulps, the argument's and the add's.
pub const GELU_ERF_ABS: f64 = 2.384185791015625e-7;

/// Spark2.5's MLP value at its rounding points (upstream act_ref.zig:113
/// geluErf).
pub fn gelu_erf(x: f64, up: f64, ia: f64, r: f64) -> f64 {
    let v = 0.5 * x * (1.0 + erf(x / std::f64::consts::SQRT_2) + ia) * (1.0 + r);
    bf16(bf16(v) * up)
}

/// geluErf's float64 ends: 1 + erf within the abs bound, the product within
/// half an fp32 ulp (monotone in each) (upstream act_ref.zig:119
/// geluErfRange).
pub fn gelu_erf_range(x: f64, up: f64) -> [f64; 2] {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for ia in [-GELU_ERF_ABS, GELU_ERF_ABS] {
        for r in [-2f64.powi(-24), 2f64.powi(-24)] {
            let v = gelu_erf(x, up, ia, r);
            if v.is_nan() {
                return [f64::NAN; 2];
            }
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    [lo, hi]
}

/// Spark2.5's head gate at its rounding points (upstream act_ref.zig:132
/// headGate).
pub fn head_gate(o: f64, g: f64, t: f64) -> f64 {
    bf16(o * bf16(sigmoid(g) * (1.0 + t)))
}

/// headGate's float64 ends with expf and the division within `spread`
/// either way (monotone in t).
pub fn head_gate_range(o: f64, g: f64, spread: f64) -> [f64; 2] {
    let a = head_gate(o, g, -spread);
    let b = head_gate(o, g, spread);
    if a.is_nan() || b.is_nan() {
        return [f64::NAN; 2];
    }
    [a.min(b), a.max(b)]
}

/// A bf16 output of fp32 arithmetic through expf: half a bf16 ulp plus
/// 2^-18 of |want| (upstream act_ref.zig:145 tolerance).
pub fn tolerance(want: f64) -> f64 {
    want.abs() * (2f64.powi(-8) + 2f64.powi(-18)) + 1e-30
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The port's deterministic uniform in [0, 1) (the module note: not
    /// Zig's exact stream; the tests assert bounds, not values).
    struct Rng(u64);

    impl Rng {
        fn new(seed: u64) -> Rng {
            Rng(seed)
        }
        fn float(&mut self) -> f64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            (((z ^ (z >> 31)) >> 11) as f64) / (1u64 << 53) as f64
        }
    }

    fn approx(a: f64, b: f64, rel: f64) -> bool {
        (a - b).abs() <= rel * b.abs().max(1.0)
    }

    #[test]
    fn activations_against_hand_values() {
        // upstream act_ref.zig:149's test
        assert_eq!(sigmoid(0.0), 0.5);
        assert_eq!(affine4(7, 0.5, -1.0), 7.0 * 0.5 - 1.0);
        assert!(approx(swiglu(2.0, 3.0), 2.0 * sigmoid(2.0) * 3.0, 1e-15));
        assert!(tolerance(1.0) > tolerance(0.5));
    }

    #[test]
    fn mlxs_steps_rounding_points_against_hand_values_the_ranges_ordered_and_both_near_the_once_rounded_forms() {
        // upstream act_ref.zig:156's test
        assert_eq!(geglu(0.0, 3.0, 0.0), 0.0);
        assert_eq!(swiglu_round(0.0, 1.0, 0.0, 0.0), 0.0);
        // g < 0: 1 / (1 + e)
        assert_eq!(
            swiglu_round(-2.0, 1.0, 0.0, 0.0),
            bf16(-2.0 * bf16(1.0 / bf16(1.0 + bf16(2f64.exp()))))
        );
        assert_eq!(
            swiglu_round(2.0, 1.0, 0.0, 0.0),
            bf16(2.0 * bf16(1.0 - bf16(1.0 / bf16(1.0 + bf16(2f64.exp())))))
        );
        let mut rng = Rng::new(9);
        for _ in 0..2000 {
            let x = bf16(rng.float() * 8.0 - 4.0);
            let up = bf16(rng.float() * 4.0 - 2.0);
            for g in [true, false] {
                let r = mlx_range(g, x, up, 2f64.powi(-21));
                assert!(r[0] <= r[1]);
                let once = if g {
                    0.5 * x * (1.0 + (0.7978845608028654 * (x + 0.044715 * x * x * x)).tanh()) * up
                } else {
                    swiglu(x, up)
                };
                // a step of 1 + tanh: 2^-9 of x up
                assert!((r[0] - once).abs() <= 2f64.powi(-5) * (x * up).abs() + 2f64.powi(-10));
            }
        }
    }

    #[test]
    fn erf_against_tabulated_values_odd_continuous_where_the_series_hands_over_to_the_continued_fraction() {
        // upstream act_ref.zig:174's test
        let table: [(f64, f64); 5] = [
            (0.5, 0.5204998778130465),
            (1.0, 0.8427007929497149),
            (2.0, 0.9953222650189527),
            (3.0, 0.9999779095030014),
            (4.0, 0.9999999845827421),
        ];
        for (z, want) in table {
            assert!((erf(z) - want).abs() <= 1e-14, "erf({z}) = {}", erf(z));
            assert_eq!(-erf(z), erf(-z));
        }
        assert!((1.0 - erf(3.0) - 2.209049699858544e-05).abs() <= 1e-15);
        assert!((erf(2.999999) - erf(3.000001)).abs() <= 1e-9);
        assert_eq!(erf(0.0), 0.0);
        assert!(erf(f64::NAN).is_nan());
    }

    #[test]
    fn the_exact_gelu_and_head_gate_hand_values_ordered_ends_within_a_step_of_the_once_rounded_forms() {
        // upstream act_ref.zig:186's test
        assert_eq!(gelu_erf(0.0, 3.0, 0.0, 0.0), 0.0);
        assert_eq!(head_gate(4.0, 0.0, 0.0), 2.0); // sigmoid(0) = 0.5
        assert!(gelu_erf(f64::NEG_INFINITY, 1.0, 0.0, 0.0).is_nan()); // -inf (1 + erf) = -inf 0, as fp32
        let mut rng = Rng::new(5);
        for _ in 0..400 {
            let x = bf16(rng.float() * 16.0 - 8.0);
            let up = bf16(rng.float() * 4.0 - 2.0);
            let r = gelu_erf_range(x, up);
            assert!(r[0] <= r[1]);
            let once = 0.5 * x * (1.0 + erf(x / std::f64::consts::SQRT_2)) * up;
            assert!(
                r[0] - 2f64.powi(-7) * once.abs() - 2f64.powi(-20) <= once
                    && once <= r[1] + 2f64.powi(-7) * once.abs() + 2f64.powi(-20)
            );
            let h = head_gate_range(up, x, 2f64.powi(-21));
            assert!(h[0] <= h[1]);
            assert!((h[0] - up * sigmoid(x)).abs() <= 2f64.powi(-7) * up.abs() + 1e-30);
        }
    }

    #[test]
    fn the_soft_cap_rounding_points_against_hand_values_ends_ordered_within_a_step() {
        // upstream act_ref.zig:204's test
        assert_eq!(softcap(0.0, 30.0, 0.0), 0.0);
        assert_eq!(softcap(1e6, 30.0, 0.0), 30.0); // tanh rounds to 1
        assert_eq!(-softcap(7.25, 30.0, 0.0), softcap(-7.25, 30.0, 0.0));
        let mut rng = Rng::new(3);
        for _ in 0..400 {
            let x = bf16(rng.float() * 120.0 - 60.0);
            let r = softcap_range(x, 30.0, 2f64.powi(-21));
            assert!(r[0] <= r[1]);
            assert!((r[0] - 30.0 * (x / 30.0).tanh()).abs() <= 2f64.powi(-6) * 30.0);
        }
    }

    #[test]
    fn situ_is_vllms_situ_and_mul_its_slopes_too() {
        // upstream act_ref.zig:217's test
        for g in [-30f64, -4.0, -1.0, -0.25, 0.0, 0.5, 2.0, 7.0, 40.0] {
            for u in [-60f64, -3.0, 0.75, 25.0, 90.0] {
                let vllm = 0.5 * 4.0 * (g / 4.0).tanh() * (1.0 + (g / 2.0).tanh()) * (25.0 * (u / 25.0).tanh());
                assert!((vllm - situ(g, u, 4.0, 25.0)).abs() <= 1e-13 * (1.0 + vllm.abs()));
                let d = situ_slopes(g, u, 4.0, 25.0);
                let h = 1e-6;
                assert!(((situ(g + h, u, 4.0, 25.0) - situ(g - h, u, 4.0, 25.0)) / (2.0 * h) - d[0]).abs() <= 1e-6);
                assert!(((situ(g, u + h, 4.0, 25.0) - situ(g, u - h, 4.0, 25.0)) / (2.0 * h) - d[1]).abs() <= 1e-6);
            }
        }
    }
}
