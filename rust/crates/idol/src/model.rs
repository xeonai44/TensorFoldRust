//! Idol's denoiser on Metal: the host part of the scratch layout.
//!
//! Port of `zig/src/families/idol/model.zig` (244 lines). The Metal `Model`
//! (`load`, `deinit`, `condition`, `forward`, `blockAt`, the block/attention/
//! RePo passes and kernels) is device-only and left out of this host crate.

use crate::config as cfg;
use crate::host;

const H: usize = cfg::HIDDEN;
const F: usize = cfg::FFN;
const L: usize = cfg::JOINT_ROWS;
const R: usize = cfg::LATENT_ROWS;
const C: usize = cfg::COND_ROWS;

/// Upstream: `model.zig:16  pub const Timing`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Timing {
    pub wall: f64,
    pub gpu: f64,
    pub host: f64,
}

/// The scratch buffer's parts in bytes, in the order of Model's views.
///
/// Upstream: `model.zig:28  const parts`.
const PARTS: [usize; 21] = [
    L * H * 2,
    L * H * 2,
    L * 3 * H * 2,
    L * H * 2,
    L * H * 2,
    L * H * 2,
    L * H * 2,
    L * H * 2,
    L * F * 2,
    L * H * 4,
    L * 2 * cfg::REPO_HIDDEN * 4,
    L * cfg::HEADS * cfg::REPO_PAIRS * 4,
    L * cfg::HEADS * cfg::REPO_PAIRS * 4,
    R * cfg::LATENT_CHANNELS * 4,
    R * cfg::LATENT_CHANNELS * 4,
    cfg::MODULATED * host::VECTORS * H * 2,
    2 * H * 4,
    C * cfg::COND_CHANNELS * 4,
    C * cfg::COND2_CHANNELS * 4,
    H * 2,
    R * H * 2,
];

/// Upstream: `model.zig:34  pub fn scratchBytes`.
#[must_use]
pub fn scratch_bytes() -> usize {
    let mut total = 0usize;
    for n in PARTS {
        total += crate::align_256(n);
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors model.zig:241: scratch for the joint rows fits a GPU buffer, each
    /// part 256-aligned.
    #[test]
    fn scratch_for_the_joint_rows_fits_a_gpu_buffer_each_part_256_aligned() {
        assert!(scratch_bytes() < (1usize << 31));
        assert_eq!(12294, cfg::JOINT_ROWS);
    }
}
