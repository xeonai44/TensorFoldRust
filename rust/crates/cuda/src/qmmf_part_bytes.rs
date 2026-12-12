//! Scratch bytes for a slice-reduction plan: fp32 partials shaped `[sk][m][n]`.
//!
//! Port of `zig/src/cuda/qmmf_part_bytes.zig` (5 lines).

/// Scratch bytes a slice-reduction plan needs: `sk * m * n` fp32 partials when
/// reducing, none otherwise.
///
/// Upstream: `qmmf_part_bytes.zig:2  pub fn required`.
pub fn required(m: usize, n: usize, sk: u32, reduce: bool) -> usize {
    if reduce { (sk as usize) * m * n * 4 } else { 0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk; the port pins the partial product and the
    /// no-reduce zero.
    #[test]
    fn scratch_is_the_f32_partial_product_only_when_reducing() {
        assert_eq!(required(3, 4, 2, true), 2 * 3 * 4 * 4);
        assert_eq!(required(3, 4, 2, false), 0);
        assert_eq!(required(0, 5, 7, true), 0);
        assert_eq!(required(1, 1, 1, true), 4);
    }
}
