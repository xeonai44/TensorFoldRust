//! Scalar f64 values carry absolute F32 rounding envelopes through
//! nonlinear nodes and exact BF16 storage cuts.
//!
//! Port of `zig/src/families/qwen4/rounding_bound.zig` (101 lines): each
//! [`Value`] is a float64 with an absolute error envelope, widened at every
//! nonlinear step by the operation's unit count, and cut exactly at bf16.

// upstream rounding_bound.zig:13's public re-export
pub use tensorfold_core::bf16_round::bf16 as bf64;
use tensorfold_core::contract::Accum;

/// The f32 rounding unit (upstream's `u`).
const U: f64 = 5.960464477539063e-8; // 2^-24

/// The accumulation's rounding of a value (upstream's `reduced`).
fn reduced(acc: Accum, x: f64) -> f64 {
    match acc {
        Accum::None => x,
        Accum::F32 => x as f32 as f64,
        // f16 is unstable on this toolchain: the half rounding through its
        // bits (the exact IEEE conversion)
        Accum::F16 => half_to_f64(f64_to_half_bits(x)),
        Accum::Bf16 => bf64(x),
    }
}

/// f64 to fp16 bits, one round to nearest even (the `@floatCast(f16)`).
fn f64_to_half_bits(v: f64) -> u16 {
    if v.is_nan() {
        return 0x7E00;
    }
    let sign = if v.is_sign_negative() { 0x8000u32 } else { 0 };
    let a = v.abs();
    if a >= 65520.0 {
        return (sign | 0x7C00) as u16;
    }
    if a < 6.1035156e-5 {
        let scaled = (a * (2f64).powi(24)).round();
        return (sign | (scaled as u32).min(0x03FF)) as u16;
    }
    let bits = a.to_bits();
    let exp = ((bits >> 52) & 0x7FF) as i32 - 1023;
    let frac: u32 = ((bits >> 29) & 0x007F_FFFF) as u32;
    let mut h_exp = ((exp + 15) as u32) << 10;
    let mut h_frac = frac >> 13;
    let rem = frac & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && h_frac & 1 == 1) {
        h_frac += 1;
        if h_frac > 0x3FF {
            h_frac = 0;
            h_exp += 1 << 10;
        }
    }
    (sign | h_exp | h_frac) as u16
}

/// The fp16 bit pattern's value.
fn half_to_f64(h: u16) -> f64 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = ((h >> 10) & 0x1F) as i32;
    let frac = (h & 0x03FF) as f64 / 1024.0;
    if exp == 0 {
        sign * frac * (2f64).powi(-14)
    } else if exp == 31 {
        if frac != 0.0 {
            f64::NAN
        } else {
            f64::INFINITY * sign
        }
    } else {
        sign * (frac + 1.0) * (2f64).powi(exp - 15)
    }
}

/// A scalar with its absolute error envelope (upstream
/// rounding_bound.zig:20 Value).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Value {
    pub v: f64,
    pub e: f64,
}

impl Value {
    /// An exactly-known value.
    pub fn exact<V: Into<f64>>(x: V) -> Value {
        Value {
            v: x.into(),
            e: 0.0,
        }
    }

    /// The value with the error before the rounding plus the rounding's
    /// own units (upstream's `envelope`).
    fn envelope(v: f64, error_before_round: f64, units: f64) -> Value {
        if !v.is_finite() {
            return Value { v, e: 0.0 };
        }
        Value {
            v,
            e: error_before_round + units * U * (v.abs() + error_before_round) + f64::from_bits(1),
        }
    }

    pub fn add(self, b: Value, acc: Accum) -> Value {
        let v = reduced(acc, reduced(acc, self.v) + reduced(acc, b.v));
        Value::envelope(v, self.e + b.e, 1.0)
    }


    pub fn exp(self) -> Value {
        let v = self.v.exp();
        Value::envelope(
            v,
            (v - (self.v - self.e).exp()).max((self.v + self.e).exp() - v),
            4.0,
        )
    }

    pub fn log1p(self) -> Value {
        let v = (1.0 + self.v).ln();
        let bottom = 1.0 + self.v - self.e;
        Value::envelope(
            v,
            if bottom > 0.0 {
                self.e / bottom
            } else {
                f64::INFINITY
            },
            8.0,
        )
    }

    pub fn rsqrt(self) -> Value {
        let v = 1.0 / self.v.sqrt();
        Value::envelope(
            v,
            (v - 1.0 / (self.v + self.e).sqrt()).max(1.0 / (self.v - self.e).sqrt() - v),
            4.0,
        )
    }

    /// The exact bf16 storage cut (upstream rounding_bound.zig:59 bf).
    pub fn bf(self) -> Value {
        let v = bf64(self.v);
        if !v.is_finite() {
            return Value { v, e: 0.0 };
        }
        Value {
            v,
            e: (bf64(self.v - self.e) - v)
                .abs()
                .max((bf64(self.v + self.e) - v).abs()),
        }
    }

    /// The sigmoid through the bounded exp (upstream rounding_bound.zig:62
    /// sig).
    pub fn sig(self) -> Value {
        Value::exact(1.0) / (Value::exact(1.0).add((-self).exp(), Accum::None))
    }

    pub fn silu(self) -> Value {
        self * self.sig()
    }
}

impl std::ops::Neg for Value {
    type Output = Value;
    fn neg(self) -> Value {
        Value {
            v: -self.v,
            e: self.e,
        }
    }
}

impl std::ops::Mul for Value {
    type Output = Value;
    fn mul(self, b: Value) -> Value {
        Value::envelope(
            self.v * b.v,
            self.v.abs() * b.e + b.v.abs() * self.e + self.e * b.e,
            1.0,
        )
    }
}

impl std::ops::Div for Value {
    type Output = Value;
    fn div(self, b: Value) -> Value {
        let v = self.v / b.v;
        let bottom = b.v.abs() - b.e;
        Value::envelope(
            v,
            if bottom > 0.0 {
                (self.e + v.abs() * b.e) / bottom
            } else {
                f64::INFINITY
            },
            1.0,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_binary64_bf16_ties_and_explicit_nonlinear_envelopes() {
        // upstream rounding_bound.zig:66's test
        assert_eq!(bf64(1.0 + 2f64.powi(-8)), 1.0);
        assert_eq!(
            bf64(1.0 + 2f64.powi(-8) + 2f64.powi(-40)),
            1.0 + 2f64.powi(-7)
        );
        assert_eq!(bf64(2f64.powi(-134)), 0.0);
        assert_eq!(bf64(2f64.powi(-134) + 2f64.powi(-150)), 2f64.powi(-133));
        let v = Value::exact(0.352294921875).bf().silu().bf();
        assert_eq!(v.v, 0.2060546875);
        assert_eq!(v.e, 0.0);
    }

    #[test]
    fn the_envelope_widens_through_the_nonlinear_nodes() {
        // the envelope only grows: an exact input's exp gains its units,
        // a division by a near-zero denominator widens to infinity
        let e = Value::exact(0.5).exp();
        assert!(e.e > 0.0);
        let d = Value::exact(1.0) / Value { v: 1.0, e: 1.0 };
        assert!(d.e.is_infinite());
        // the accumulation's rounding is the reduced value; the
        // envelope is calibrated at f32's unit (2^-24), so it covers the
        // f32-family roundings but not f16's coarser 2^-11 lattice
        for acc in [Accum::None, Accum::F32] {
            let a = Value::exact(0.1).add(Value::exact(0.2), acc);
            assert!(
                (a.v - 0.3).abs() <= a.e + 1e-12,
                "{acc:?}: {} vs {}",
                a.v,
                a.e
            );
        }
        assert_eq!(reduced(Accum::Bf16, 0.3), bf64(0.3));
        assert_eq!(reduced(Accum::F16, 0.3), half_to_f64(f64_to_half_bits(0.3)));
        // log1p and rsqrt widen too
        assert!(Value::exact(0.25).log1p().e > 0.0);
        assert!(Value::exact(4.0).rsqrt().e > 0.0);
        // the f16 reduction cycles through the half bits
        assert_eq!(reduced(Accum::F16, 1.0), 1.0);
        assert_eq!(reduced(Accum::F16, 65504.0), 65504.0);
        assert!(reduced(Accum::F16, 65520.0).is_infinite()); // the overflow boundary rounds to Inf
    }

    /// The product's error is each factor's scaled by the other plus their
    /// product; the quotient's is the numerator's over the denominator's lower
    /// bound; a negation keeps it.
    #[test]
    fn the_product_quotient_and_negation_envelopes() {
        let a = Value { v: 2.0, e: 0.5 };
        let b = Value { v: 3.0, e: 0.25 };
        // |2|*0.25 + |3|*0.5 + 0.5*0.25 = 0.5 + 1.5 + 0.125
        assert_eq!((a * b).v, 6.0);
        // the error term alone, before the rounding envelope adds its unit terms
        assert!((a * b).e >= 0.5 + 1.5 + 0.125);
        // (0.5 + 2.0*0.25) / (3 - 0.25)
        let d = a / b;
        assert!((d.v - 2.0 / 3.0).abs() < 1e-12);
        assert!(d.e >= (0.5 + (2.0f64 / 3.0).abs() * 0.25) / (3.0 - 0.25));
        // a denominator that may be zero has an infinite error
        assert!((a / Value { v: 0.1, e: 0.5 }).e.is_infinite());
        // a negation keeps the error
        let n = -a;
        assert_eq!((n.v, n.e), (-2.0, 0.5));
    }
}
