//! Independent FP64 scalar references for the quantized Metal operator gate,
//! never used for inference.
//!
//! Port of `zig/src/families/drama3/metal/quant_reference.zig` (63 lines).

/// The e4m3-like code widened to f64 (the reference's own decode).
pub fn fp8(code: u8) -> f64 {
    let negative = code >= 128;
    let bits = code % 128;
    let exponent = bits / 8;
    let fraction = bits % 8;
    if bits == 127 {
        return f64::NAN;
    }
    let mut value: f64 = f64::from(if exponent == 0 {
        fraction
    } else {
        8 + fraction
    });
    let mut shift: i32 = if exponent == 0 {
        -9
    } else {
        i32::from(exponent) - 10
    };
    while shift < 0 {
        value /= 2.0;
        shift += 1;
    }
    while shift > 0 {
        value *= 2.0;
        shift -= 1;
    }
    if negative { -value } else { value }
}

/// The fp4 code's value.
pub fn fp4(code: u8) -> f64 {
    let bits = code % 8;
    let value: f64 = match bits {
        0 => 0.0,
        1 => 0.5,
        2 => 1.0,
        3 => 1.5,
        4 => 2.0,
        5 => 3.0,
        6 => 4.0,
        _ => 6.0,
    };
    if code >= 8 { -value } else { value }
}

/// A stored bf16 word widened.
pub fn from_bf16(bits: u16) -> f64 {
    f64::from(f32::from_bits(u32::from(bits) << 16))
}

/// Nearest bf16 by neighboring representable values, independent of the
/// production integer rounding trick.
pub fn round_bf16(x: f64) -> f64 {
    let f = x as f32;
    let bits = f.to_bits();
    let low = (bits >> 16) as u16;
    let hi = low.wrapping_add(1);
    let a = from_bf16(low);
    let b = from_bf16(hi);
    let da = (f64::from(f) - a).abs();
    let db = (f64::from(f) - b).abs();
    if da < db || (da == db && low % 2 == 0) {
        a
    } else {
        b
    }
}

/// One output of a quantized projection: codes half a byte a value, an fp8
/// scale each 16, the input widened from bf16 and the global scale.
///
/// Upstream: `quant_reference.zig:50  pub fn projection` (its input is
/// `align(1)`; Rust slices are aligned).
pub fn projection(codes: &[u8], scales: &[u8], global: f32, n: usize, k: usize, x: &[u16]) -> f64 {
    let mut sum: f64 = 0.0;
    for i in 0..k {
        let byte = codes[n * (k / 2) + i / 2];
        let code = if i % 2 == 0 { byte % 16 } else { byte / 16 };
        sum += fp4(code) * fp8(scales[n * (k / 16) + i / 16]) * from_bf16(x[i]);
    }
    sum * f64::from(global)
}

/// The SwiGLU activation, each step at bf16.
pub fn swiglu(gate: f64, up: f64) -> f64 {
    let g = round_bf16(gate);
    round_bf16(g / (1.0 + (-g).exp()) * round_bf16(up))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk for the references; this one pins the decoders,
    /// the rounding and the projection.
    #[test]
    fn the_quant_references_are_exact() {
        assert_eq!(fp8(0), 0.0);
        assert_eq!(fp8(0x38), 1.0);
        assert_eq!(fp8(0xc0), -2.0);
        assert!(fp8(0x7f).is_nan());
        assert_eq!(fp4(0), 0.0);
        assert_eq!(fp4(1), 0.5);
        assert_eq!(fp4(7), 6.0);
        assert_eq!(fp4(9), -0.5);
        assert_eq!(fp4(15), -6.0);
        assert_eq!(from_bf16(0x3f80), 1.0);
        // a tie goes to even
        assert_eq!(round_bf16(1.0 + 1.0 / 256.0), 1.0);
        assert_eq!(round_bf16(1.0 + 3.0 / 256.0), 1.0 + 1.0 / 64.0);
        // sixteen values of 0.5 * 1.0 * 2.0, times a global 2
        let codes = [0x11u8; 8];
        let scales = [0x38u8; 1];
        let x = [0x4000u16; 16];
        assert_eq!(projection(&codes, &scales, 2.0, 0, 16, &x), 32.0);
        assert_eq!(swiglu(0.0, 0.0), 0.0);
    }
}
