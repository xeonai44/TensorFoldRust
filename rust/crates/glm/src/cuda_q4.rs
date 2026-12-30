//! GLM-5.3-Flash's affine 4-bit matmul for the draft head (the Python family's
//! `qmm.matmul`, tile 2) and its tiling.
//!
//! Port of the host tiling half of `zig/src/families/glm/cuda_q4.zig` (109
//! lines): `Q4`, `npadOf`, `bytes`, `splitK` and the inline tiling walk. The
//! CUDA `Kernels`, `pack` and `matmul` launches stay device-bound gaps.

/// A tiled 4-bit matrix `[n][k]` (`shared.Q4`): packed words, `(k / 64, npad)`
/// bf16 scales and biases, `npad = n` up to 128s.
///
/// Upstream: `cuda_q4.zig:22  pub const Q4`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q4 {
    pub w: u64,
    pub s: u64,
    pub b: u64,
    pub n: usize,
    pub k: usize,
    pub npad: usize,
}

/// `n` rounded up to whole 128-row tiles (`cuda_q4.zig:46  pub fn npadOf`).
#[must_use]
pub fn npad_of(n: usize) -> usize {
    n.div_ceil(128) * 128
}

/// Device bytes of a Q4's words, scales and biases (`cuda_q4.zig:51  pub fn bytes`).
#[must_use]
pub fn bytes(n: usize, k: usize) -> [usize; 3] {
    let p = npad_of(n);
    [p * k / 2, k / 64 * p * 2, k / 64 * p * 2]
}

/// `qmm.split_k`: K slices fixed by the weight's shape, never by the row count
/// (`cuda_q4.zig:58  pub fn splitK`).
#[must_use]
pub fn split_k(n: usize, k: usize) -> usize {
    let tiles = n.div_ceil(64);
    let groups = k / 64;
    let mut sk = 1usize;
    while sk < 8 && tiles * sk < 192 && groups % (sk * 2) == 0 && groups / (sk * 2) >= 8 {
        sk *= 2;
    }
    sk
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda_q4.zig:108` test "the draft head's shape takes one K
    /// slice; npad rounds to 128s".
    #[test]
    fn draft_head_shape_takes_one_k_slice_and_npad_rounds_to_128s() {
        assert_eq!(1, split_k(77440, 4096));
        assert_eq!(77440, npad_of(77440));
        assert_eq!(51712, npad_of(51627));
    }

    /// Port-added: `bytes` follows the padded tiles for words, scales and
    /// biases.
    #[test]
    fn q4_bytes_follow_the_padded_tiles() {
        let n = 51627usize;
        let k = 4096usize;
        let p = npad_of(n);
        assert_eq!(p, 51712);
        assert_eq!([p * k / 2, k / 64 * p * 2, k / 64 * p * 2], bytes(n, k));
        assert_eq!(
            [77440 * 4096 / 2, 64 * 77440 * 2, 64 * 77440 * 2],
            bytes(77440, 4096)
        );
    }
}
