//! EXL3 host pack math: torch's bfloat16 rounding.
//!
//! Port of the host helpers in `zig/src/families/muse_spark/pack.zig`
//! (`bf16Round`). Device arenas, trellis matrix reads, TP cuts and packed
//! linear uploads need a driver and are not part of this slice.

/// torch's float -> bfloat16 (round to nearest even; NaN kept quiet).
///
/// Upstream: `pack.zig:180  pub fn bf16Round`.
#[must_use]
pub fn bf16_round(x: f32) -> f32 {
    let u = x.to_bits();
    if x.is_nan() {
        return f32::from_bits((u | 0x0040_0000) & 0xFFFF_0000);
    }
    let r = u.wrapping_add(0x7FFF + ((u >> 16) & 1));
    f32::from_bits(r & 0xFFFF_0000)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `pack.zig:197  test "bf16 rounding is torch's: nearest even, NaN kept quiet"`.
    #[test]
    fn bf16_rounding_is_torchs_nearest_even_nan_kept_quiet() {
        assert_eq!(bf16_round(1.0), 1.0);
        assert_eq!(
            bf16_round(f32::from_bits(0x3F80_8000)).to_bits(),
            0x3F80_0000
        );
        assert_eq!(
            bf16_round(f32::from_bits(0x3F81_8000)).to_bits(),
            0x3F82_0000
        );
        assert!(bf16_round(f32::NAN).is_nan());
    }
}
