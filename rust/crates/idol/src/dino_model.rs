//! Idol's DINOv3 ViT-H+/16 on Metal: the host part of the encoder's scratch
//! layout.
//!
//! Port of `zig/src/families/idol/dino_model.zig` (213 lines). The Metal
//! `Encoder` (device/queue/kernels/weights buffers and the `load`, `encode`,
//! `embedOnly`, `blockAt`, `finalAt`, `block` passes) is device-only and left
//! out of this host crate.

use crate::dino_config as cfg;

const W: usize = cfg::WIDTH;
const R: usize = cfg::ROWS;

/// One encode's seconds: wall clock, on the GPU, and the host's part before it.
///
/// Upstream: `dino_model.zig:14  pub const Timing`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Timing {
    pub wall: f64,
    pub gpu: f64,
    pub host: f64,
}

/// The scratch buffer's parts in bytes, in the order of Encoder's views.
///
/// Upstream: `dino_model.zig:17  const parts`.
const PARTS: [usize; 15] = [
    R * W * 2,
    R * W * 2,
    R * 3 * W * 2,
    R * W * 2,
    R * W * 2,
    R * W * 2,
    R * W * 2,
    R * W * 2,
    R * 2 * cfg::FFN * 2,
    R * cfg::FFN * 2,
    cfg::PATCHES * cfg::PATCH_K * 2,
    cfg::PATCHES * cfg::HEAD_DIM * 2,
    cfg::PATCHES * cfg::HEAD_DIM * 2,
    R * W * 2,
    R * W * 4,
];

/// Upstream: `dino_model.zig:22  pub fn scratchBytes`.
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

    /// Mirrors dino_model.zig:210: the encoder's scratch fits one GPU buffer,
    /// each part 256-aligned.
    #[test]
    fn the_encoders_scratch_fits_one_gpu_buffer_each_part_256_aligned() {
        assert!(scratch_bytes() < (1usize << 31));
        assert_eq!(4101, cfg::ROWS);
    }
}
