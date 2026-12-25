//! Ripple's EXL3 pack on CUDA: a rank's TP cuts and the lambda blend check.
//!
//! Port of the host cut/blend helpers of `zig/src/families/ricursive/tp2_weights.zig`
//! (`Cut`, `blendOf`). Device buffers, trellis matrix reads and uploads need a
//! CUDA driver and are not part of this slice.

use crate::config;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CutError {
    RicursiveCut,
    UnsupportedRicursivePrecision,
}

impl std::fmt::Display for CutError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for CutError {}

/// A rank's share: q/k/v/g, gate/up and the head by output columns; o and down
/// by input rows (their sums added once).
///
/// Upstream: `tp2_weights.zig:12  pub const Cut`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cut {
    pub rank: usize,
    pub world: usize,
}

impl Cut {
    /// `[lo, hi)` of `n` for this rank, whole 128-wide blocks.
    ///
    /// Upstream: `tp2_weights.zig:18  pub fn span`.
    ///
    /// # Errors
    /// [`CutError::RicursiveCut`] when the shape does not split.
    pub fn span(self, n: usize) -> Result<(usize, usize), CutError> {
        if self.world == 0 || self.rank >= self.world || n % (128 * self.world) != 0 {
            return Err(CutError::RicursiveCut);
        }
        let part = n / self.world;
        Ok((self.rank * part, (self.rank + 1) * part))
    }
}

/// The blend from `value_res_lambda` as a pack stores it (fp32): the release's
/// bf16 value, refused when it is not one.
///
/// Upstream: `tp2_weights.zig:145  fn blendOf`.
///
/// # Errors
/// [`CutError::UnsupportedRicursivePrecision`] when the low 16 bits are nonzero.
pub fn blend_of_lambda(lambda: [u8; 4]) -> Result<f32, CutError> {
    let bits = u32::from_le_bytes(lambda);
    if bits & 0xffff != 0 {
        return Err(CutError::UnsupportedRicursivePrecision);
    }
    Ok(config::blend_of((bits >> 16) as u16))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `tp2_weights.zig:185  test "ricursive cut: halves on 128-wide blocks, refused off them"`.
    #[test]
    fn ricursive_cut_halves_on_128_wide_blocks_refused_off_them() {
        let c = Cut { rank: 1, world: 2 };
        let s = c.span(10240).unwrap();
        assert_eq!(s, (5120, 10240));
        assert_eq!(c.span(100352).unwrap().0, 50176);
        assert_eq!(c.span(1000), Err(CutError::RicursiveCut));
        assert_eq!(
            Cut { rank: 2, world: 2 }.span(1024),
            Err(CutError::RicursiveCut)
        );
    }

    /// Upstream: `tp2_weights.zig:195  test "ricursive tp2 blend: the bf16 sigmoid of a bf16 lambda, any other lambda refused"`.
    #[test]
    fn ricursive_tp2_blend_the_bf16_sigmoid_of_a_bf16_lambda_any_other_lambda_refused() {
        let one = 0x3f800000u32.to_le_bytes();
        assert_eq!(blend_of_lambda(one), Ok(0.73046875));
        assert_eq!(blend_of_lambda(0u32.to_le_bytes()), Ok(0.5));
        let off = 0x3f800001u32.to_le_bytes();
        assert_eq!(
            blend_of_lambda(off),
            Err(CutError::UnsupportedRicursivePrecision)
        );
    }
}
