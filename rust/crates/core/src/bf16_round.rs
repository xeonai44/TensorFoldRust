//! bf16 rounding of float64 values, for float64 references of kernels
//! that round to bf16 between their steps.
//!
//! Port of `zig/src/core/bf16_round.zig` (47 lines): one rounding, never
//! through fp32; the fp32 helpers beside it.

/// v to the nearest bf16, ties to even, in one rounding (not through
/// fp32); NaN and infinities pass, overflow is Inf (upstream bf16_round.zig:4
/// bf16).
pub fn bf16(v: f64) -> f64 {
    if !v.is_finite() || v == 0.0 {
        return v;
    }
    // |v| in [2^(e-1), 2^e); below 2^-126 the subnormal step
    let (_, exp) = frexp(v);
    let e = exp.max(-125);
    let step = ldexp(1.0, e - 8);
    let q = v / step; // a power of two apart: exact
    let mut t = q.floor();
    let d = q - t;
    if d > 0.5 || (d == 0.5 && t % 2.0 != 0.0) {
        t += 1.0;
    }
    // an underflow to zero keeps v's sign, as bits() does
    let out = (t * step).copysign(v);
    if out.abs() >= 2f64.powi(128) {
        f64::INFINITY.copysign(v)
    } else {
        out
    }
}

/// The mantissa in [0.5, 1) and the exponent, as C's frexp (upstream's
/// `std.math.frexp`).
fn frexp(v: f64) -> (f64, i32) {
    if v == 0.0 || !v.is_finite() {
        return (v, 0);
    }
    let a = v.abs();
    let bits = a.to_bits();
    let raw_exp = ((bits >> 52) & 0x7FF) as i32;
    if raw_exp == 0 {
        // a subnormal: scale up into the normal range, the exponent offset
        let (m, e) = frexp(a * 2f64.powi(54));
        return (m.copysign(v), e - 54);
    }
    let m = f64::from_bits((bits & !(0x7FFu64 << 52)) | (1022u64 << 52));
    (m.copysign(v), raw_exp - 1022)
}

/// x * 2^n (upstream's `std.math.ldexp`).
fn ldexp(x: f64, n: i32) -> f64 {
    // the exponent's own bits: exact for the range here, scaling in two
    // halves when it would leave the exponent field
    let mut out = x;
    let mut k = n;
    while k > 1023 {
        out *= 2f64.powi(1023);
        k -= 1023;
    }
    while k < -1022 {
        out *= 2f64.powi(-1022);
        k += 1022;
    }
    out * 2f64.powi(k)
}

/// fp32 to bf16 bits, ties to even, as `__float2bfloat16_rn` rounds (NaN
/// stays NaN) (upstream bf16_round.zig:19 bits).
pub fn bits(v: f32) -> u16 {
    let u = v.to_bits();
    if v.is_nan() {
        return ((u >> 16) | 0x40) as u16;
    }
    ((u.wrapping_add(0x7fff).wrapping_add((u >> 16) & 1)) >> 16) as u16
}

/// The fp32 value of bf16 bits.
pub fn value(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

/// fp32 rounded to bf16 and back: a kernel's
/// `__bfloat162float(__float2bfloat16_rn(v))`.
pub fn round32(v: f32) -> f32 {
    value(bits(v))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ties_to_even_the_subnormal_step_and_overflow() {
        // upstream bf16_round.zig:37's test (the random tail scaled for a
        // debug build: the same property over 10k words)
        assert_eq!(bf16(1.0 + 2f64.powi(-8)), 1.0); // a tie, to the even 1
        assert_eq!(bf16(1.0 + 3.0 * 2f64.powi(-8)), 1.0 + 2f64.powi(-6)); // a tie, to the even
        assert_eq!(
            bf16(1.0 + 2f64.powi(-8) + 2f64.powi(-40)),
            1.0 + 2f64.powi(-7)
        ); // just past the tie
        assert_eq!(bf16(2f64.powi(-133) * 1.4), 2f64.powi(-133));
        assert_eq!(bf16(2f64.powi(-135)), 0.0);
        assert!(bf16(2f64.powi(128) * 0.9999).is_infinite());
        // the largest, under half a step past it
        assert_eq!(bf16(-255.0 * 2f64.powi(120) - 2f64.powi(111)), -255.0 * 2f64.powi(120));
        assert!(bf16(f64::NAN).is_nan());
        let mut state = 5u64;
        for _ in 0..10_000 {
            // SplitMix64 (the module note: not Zig's exact stream, the
            // property identical)
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            let u = (z ^ (z >> 31)) as u32;
            let v = f32::from_bits(u);
            if !v.is_finite() {
                continue;
            }
            assert_eq!(bits(v), bits_of(bf16(v as f64)), "{v}");
        }
    }

    /// bf16(v)'s bits, for tests that must tell -0 from +0.
    fn bits_of(v: f64) -> u16 {
        bits(v as f32)
    }

    #[test]
    fn raw_bits_at_the_edges_signed_zeros_subnormal_ties_the_normal_boundary_overflow() {
        // upstream bf16_round.zig:62's test
        let cases: [(f64, u16); 15] = [
            (-2f64.powi(-135), 0x8000), // underflow to zero keeps the sign
            (2f64.powi(-135), 0x0000),
            (-0.0, 0x8000),
            (-2f64.powi(-134), 0x8000), // half the least subnormal: a tie, to the even zero
            (-2f64.powi(-134) - 2f64.powi(-160), 0x8001), // just past the tie
            (2f64.powi(-133), 0x0001),  // the least subnormal
            (-3.0 * 2f64.powi(-134), 0x8002), // a subnormal tie, to the even 2
            (2f64.powi(-126) - 2f64.powi(-134), 0x0080), // the largest subnormal's tie, up to the least normal
            (-(1.0 + 2f64.powi(-8)), 0xbf80), // a tie, to the even -1
            (-(1.0 + 3.0 * 2f64.powi(-8)), 0xbf82),
            (255.0 * 2f64.powi(120), 0x7f7f), // the largest finite
            (-(255.0 * 2f64.powi(120) + 2f64.powi(119)), 0xff80), // its tie with 2^128: to the even -Inf
            (-(255.0 * 2f64.powi(120) + 2f64.powi(119) - 2f64.powi(90)), 0xff7f),
            (2f64.powi(300), 0x7f80),
            (-f64::INFINITY, 0xff80),
        ];
        for (v, want) in cases {
            assert_eq!(bits_of(bf16(v)), want, "{v}");
        }
        assert!(value(bits_of(bf16(-f64::NAN))).is_nan());
        assert_eq!(bits(-2f32.powi(-135)), 0x8000); // fp32's path agrees
    }

    #[test]
    fn the_fp32_round_trips_through_its_bf16_bits() {
        assert_eq!(round32(1.0), 1.0);
        assert_eq!(bits(1.0), 0x3F80);
        assert_eq!(value(0x3F80), 1.0);
        assert_eq!(round32(1.0 + 2f32.powf(-8.0)), 1.0); // the tie, to even
        assert_eq!(bits(f32::NAN) & 0x7FC0, 0x7FC0);
    }
}
