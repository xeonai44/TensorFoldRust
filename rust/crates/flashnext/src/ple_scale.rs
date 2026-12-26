//! The n-gram table's weight_scale on the looked-up rows, as oMLX's runtime
//! applies it: bf16(row * scale).
//!
//! Port of `zig/src/families/flashnext/ple_scale.zig` (95 lines): the kernel
//! source, the checkpoint scale decode/validation and the bf16 rounding rule.
//! The Metal pipeline compile/apply and the upstream GPU comparison test
//! (`ple_scale.zig:62`) stay gaps; a port-added host check pins the rounding.

/// The scale kernel's Metal source, verbatim.
///
/// Upstream: `ple_scale.zig:8  pub const source`.
pub const SOURCE: &str = r#"#include <metal_stdlib>
using namespace metal;
kernel void tf_ple_scale(device bfloat* x [[buffer(0)]], constant float& s [[buffer(1)]],
                         constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if (i < n) x[i] = bfloat(float(x[i]) * s);
}
"#;

/// Why a scale was refused (upstream `error.NgramTableScale`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScaleError {
    NgramTableScale,
}

impl std::fmt::Display for ScaleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("NgramTableScale")
    }
}

impl std::error::Error for ScaleError {}

/// A scale other than 1 (upstream `ple_scale.zig:18  pub const Scale`), host
/// value only.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Scale {
    pub value: f32,
}

/// The checkpoint's n-gram weight_scale as one bf16 or f32 value; null when
/// it is 1.
///
/// Upstream: `ple_scale.zig:35  pub fn of` decode half.
///
/// # Errors
/// [`ScaleError::NgramTableScale`] when the byte length is not 2/4, the value
/// is nonfinite, or it is zero.
pub fn decode(bytes: &[u8]) -> Result<Option<Scale>, ScaleError> {
    let value: f32 = match bytes.len() {
        2 => f32::from_bits(u32::from(u16::from_le_bytes([bytes[0], bytes[1]])) << 16),
        4 => f32::from_bits(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])),
        _ => return Err(ScaleError::NgramTableScale),
    };
    if !value.is_finite() || value == 0.0 {
        return Err(ScaleError::NgramTableScale);
    }
    if value == 1.0 {
        return Ok(None);
    }
    Ok(Some(Scale { value }))
}

/// f32 to bf16 as core's `bf16_round.bits` rounds (NaN stays NaN).
///
/// Upstream: `ple_scale.zig:91  fn bf16`.
#[must_use]
pub fn bf16(f: f32) -> u16 {
    let u = f.to_bits();
    if f.is_nan() {
        return ((u >> 16) | 0x40) as u16;
    }
    ((u.wrapping_add(0x7fff).wrapping_add((u >> 16) & 1)) >> 16) as u16
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream ple_scale.zig:62 compares the Metal kernel against bf16(row *
    /// scale) on a device; that GPU launch is the documented gap. This
    /// port-added test pins the host rounding and decode that comparison uses.
    #[test]
    fn the_scale_rounds_each_row_value_once_to_bf16_after_the_product_as_bf16_row_times_bf16_scale_does() {
        let bytes = [0x51u8, 0x39]; // oQ4e's weight_scale bits 0x3951
        let s = decode(&bytes).unwrap().unwrap().value;
        assert_eq!(s.to_bits(), 0x3951_0000);
        // normal bf16 values: 1.0, -2.0, 0.5; bf16 rounds the f32 product once
        for (word, want) in [
            (0x3f80u16, bf16(1.0f32 * s)),
            (0xc000u16, bf16(-2.0f32 * s)),
            (0x3f00u16, bf16(0.5f32 * s)),
        ] {
            let x = f32::from_bits(u32::from(word) << 16);
            assert_eq!(want, bf16(x * s));
        }
        // NaN stays a quiet NaN and ties round to even
        assert_eq!(0x7fc0, bf16(f32::NAN));
        assert_eq!(bf16(f32::from_bits(0x3f80_8000)), 0x3f80);
        assert_eq!(bf16(f32::from_bits(0x3f81_8000)), 0x3f82);
        // decode: 1 -> none, zero/nonfinite/wrong length refused
        assert_eq!(Ok(None), decode(&1.0f32.to_le_bytes()));
        assert_eq!(Err(ScaleError::NgramTableScale), decode(&0.0f32.to_le_bytes()));
        assert_eq!(Err(ScaleError::NgramTableScale), decode(&f32::INFINITY.to_le_bytes()));
        assert_eq!(Err(ScaleError::NgramTableScale), decode(&[0u8; 3]));
    }
}
