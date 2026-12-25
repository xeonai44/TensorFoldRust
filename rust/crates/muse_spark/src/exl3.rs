//! EXL3 pack helpers for a rank's load: the shared linear plan and strides.
//!
//! Port of the pure plan/stride helpers of `zig/src/families/muse_spark/exl3.zig`
//! (`plan`, `Linear.strides`, `Linear.weight`). The CUDA kernels, expert tables,
//! scratch sizes and launches need a driver and are not part of this slice.

use tensorfold_cuda::exl3::{self, Codebook, Strides};

/// (K splits, warps a program) for a K x N layer: the shared linear's plan, the
/// shape's alone.
///
/// Upstream: `exl3.zig:22  pub fn plan`.
#[must_use]
pub fn plan(k: usize, n: usize) -> [usize; 2] {
    let p = exl3::plan(k, n, 192, 8);
    [p.sk as usize, p.wk as usize]
}

/// One EXL3 linear layer in the strips layout (`[N/128, K/16, 8, 4 * K2]`
/// words), mul1 codebook, as the shared weight view reads it.
///
/// Upstream: `exl3.zig:31  pub const Linear` (layout fields).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Linear {
    pub k: usize,
    pub n: usize,
    pub k2: u32,
    pub split: [usize; 2],
}

impl Linear {
    /// Upstream: `exl3.zig:47  pub fn strides` (words between k tiles, words
    /// between 128-column blocks).
    #[must_use]
    pub fn strides(&self) -> [i64; 2] {
        let st: Strides = exl3::strides(self.k, self.n, self.k2 as usize, true);
        [st.k as i64, st.nb as i64]
    }

    /// The shared linear's shape check: `halves` = k2 and the mul1 variant for
    /// the planned warps exists.
    #[must_use]
    pub fn variant_ok(&self) -> bool {
        exl3::variant_index(self.k2, Codebook::Mul1, self.split[1] as u32).is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `exl3.zig:196  test "the shared plans at Muse Spark's shapes"` (linear plan vectors).
    #[test]
    fn the_shared_plans_at_muse_sparks_shapes() {
        let vectors: [[usize; 4]; 11] = [
            [8192, 8192, 1, 8],
            [8192, 4096, 8, 4],
            [8192, 512, 16, 4],
            [4096, 8192, 1, 8],
            [2048, 8192, 1, 8],
            [8192, 2048, 16, 4],
            [8192, 1024, 16, 4],
            [8192, 101120, 1, 8],
            [4096, 6144, 4, 4],
            [4096, 76288, 1, 8],
            [1024, 4096, 2, 4],
        ];
        for v in vectors {
            assert_eq!(plan(v[0], v[1]), [v[2], v[3]]);
        }
    }

    /// Port-added: strides follow the strips layout and the mul1 variant exists for k2=4.
    #[test]
    fn port_added_strides_and_variant_check() {
        let l = Linear {
            k: 8192,
            n: 8192,
            k2: 2,
            split: plan(8192, 8192),
        };
        let st = l.strides();
        // words = halves * 4 = 8: k between k tiles = 8*words = 64; nb = (K/16)*8*words = 512*64
        assert_eq!(st, [64, 512 * 64]);
        assert!(l.variant_ok());
    }
}
