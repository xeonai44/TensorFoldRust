//! bf16 rounding of float64 values, for float64 references of kernels that
//! round to bf16 between their steps.
//!
//! Port of `zig/src/core/bf16_round.zig` (47 lines). The family crate has no
//! dependency on `tensorfold-core`, so its own copy of the rounding helpers
//! lives here, with the same bits-to-even rules.

/// v to the nearest bf16, ties to even, in one rounding (not through fp32);
/// NaN and infinities pass, overflow is Inf.
///
/// Upstream: `bf16_round.zig:4  pub fn bf16`.
pub fn bf16(v: f64) -> f64 {
    if !v.is_finite() || v == 0.0 {
        return v;
    }
    let (_, exp) = frexp(v);
    let e = exp.max(-125);
    let step = ldexp(1.0, e - 8);
    let q = v / step;
    let mut t = q.floor();
    let d = q - t;
    if d > 0.5 || (d == 0.5 && t % 2.0 != 0.0) {
        t += 1.0;
    }
    let out = (t * step).copysign(v);
    if out.abs() >= 2f64.powi(128) {
        f64::INFINITY.copysign(v)
    } else {
        out
    }
}

fn frexp(v: f64) -> (f64, i32) {
    if v == 0.0 || !v.is_finite() {
        return (v, 0);
    }
    let a = v.abs();
    let bits = a.to_bits();
    let raw_exp = ((bits >> 52) & 0x7FF) as i32;
    if raw_exp == 0 {
        let (m, e) = frexp(a * 2f64.powi(54));
        return (m.copysign(v), e - 54);
    }
    let m = f64::from_bits((bits & !(0x7FFu64 << 52)) | (1022u64 << 52));
    (m.copysign(v), raw_exp - 1022)
}

fn ldexp(x: f64, n: i32) -> f64 {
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
/// stays NaN).
///
/// Upstream: `bf16_round.zig:19  pub fn bits`.
pub fn bits(v: f32) -> u16 {
    let u = v.to_bits();
    if v.is_nan() {
        return ((u >> 16) | 0x40) as u16;
    }
    ((u.wrapping_add(0x7fff).wrapping_add((u >> 16) & 1)) >> 16) as u16
}

/// The fp32 value of bf16 bits.
///
/// Upstream: `bf16_round.zig:26  pub fn value`.
pub fn value(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

/// fp32 rounded to bf16 and back: a kernel's
/// `__bfloat162float(__float2bfloat16_rn(v))`.
///
/// Upstream: `bf16_round.zig:31  pub fn round32`.
pub fn round32(v: f32) -> f32 {
    value(bits(v))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ties_to_even_the_subnormal_step_and_overflow() {
        assert_eq!(bf16(1.0 + 2f64.powi(-8)), 1.0);
        assert_eq!(bf16(1.0 + 3.0 * 2f64.powi(-8)), 1.0 + 2f64.powi(-6));
        assert_eq!(
            bf16(1.0 + 2f64.powi(-8) + 2f64.powi(-40)),
            1.0 + 2f64.powi(-7)
        );
        assert_eq!(bf16(2f64.powi(-133) * 1.4), 2f64.powi(-133));
        assert_eq!(bf16(2f64.powi(-135)), 0.0);
        assert!(bf16(2f64.powi(128) * 0.9999).is_infinite());
        assert_eq!(
            bf16(-255.0 * 2f64.powi(120) - 2f64.powi(111)),
            -255.0 * 2f64.powi(120)
        );
        assert!(bf16(f64::NAN).is_nan());
    }

    #[test]
    fn raw_bits_at_the_edges_signed_zeros_subnormal_ties_overflow() {
        let cases: [(f64, u16); 15] = [
            (-2f64.powi(-135), 0x8000),
            (2f64.powi(-135), 0x0000),
            (-0.0, 0x8000),
            (-2f64.powi(-134), 0x8000),
            (-2f64.powi(-134) - 2f64.powi(-160), 0x8001),
            (2f64.powi(-133), 0x0001),
            (-3.0 * 2f64.powi(-134), 0x8002),
            (2f64.powi(-126) - 2f64.powi(-134), 0x0080),
            (-(1.0 + 2f64.powi(-8)), 0xbf80),
            (-(1.0 + 3.0 * 2f64.powi(-8)), 0xbf82),
            (255.0 * 2f64.powi(120), 0x7f7f),
            (-(255.0 * 2f64.powi(120) + 2f64.powi(119)), 0xff80),
            (-(255.0 * 2f64.powi(120) + 2f64.powi(119) - 2f64.powi(90)), 0xff7f),
            (2f64.powi(300), 0x7f80),
            (-f64::INFINITY, 0xff80),
        ];
        for (v, want) in cases {
            assert_eq!(want, bits(bf16(v) as f32), "{v}");
        }
        assert!(value(bits(bf16(-f64::NAN) as f32)).is_nan());
        assert_eq!(bits(-2f32.powi(-135)), 0x8000);
    }
}
