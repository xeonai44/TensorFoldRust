//! ricursive_tp2.cu's kernels launch geometry.
//!
//! Port of the host `blocks` helper of `zig/src/families/ricursive/tp2_kernels.zig`.
//! Device launches are not part of this slice.

/// Upstream: `tp2_kernels.zig:5  fn blocks`.
#[must_use]
pub fn blocks(n: usize) -> u32 {
    n.div_ceil(256) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `tp2_kernels.zig:103  test "ricursive kernels: one 256-thread block per 256 values"`.
    #[test]
    fn ricursive_kernels_one_256_thread_block_per_256_values() {
        assert_eq!(blocks(1), 1);
        assert_eq!(blocks(40960), 160);
    }
}
