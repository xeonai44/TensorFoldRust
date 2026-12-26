//! Idol's two decoders on Metal: the host part of the scratch layout.
//!
//! Port of `zig/src/families/idol/decoder.zig` (300 lines). The Metal `Decoder`
//! (`load`, `deinit`, `setLatent`, `octreeLogits`, `octreeRows`, `gaussianRows`,
//! the block/attention/stem/head/cross/mlp passes and their kernels) is
//! device-only and left out of this host crate.

use crate::decoder_config as dc;

const H: usize = dc::HIDDEN as usize;
const F: usize = dc::FFN as usize;
const C: usize = dc::CONTEXT_ROWS;

/// Upstream: `decoder.zig:16  pub const Timing`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Timing {
    pub wall: f64,
    pub gpu: f64,
}

/// The scratch's parts for `cap` rows in bytes, in the order of Decoder's
/// views.
///
/// Upstream: `decoder.zig:19  fn parts`.
fn parts(cap: usize) -> [usize; 17] {
    let kv_rows = cap.max(C);
    [
        cap * H * 2,
        cap * H * 2,
        cap * 3 * H * 2,
        kv_rows * H * 2,
        kv_rows * H * 2,
        kv_rows * H * 2,
        cap * H * 2,
        cap * H * 2,
        cap * F * 2,
        cap * H * 4,
        cap * H * 4,
        cap * dc::RAW_WIDTH * 4,
        cap * 3 * 4,
        C * dc::CONTEXT_CHANNELS as usize * 2,
        C * 2 * H * 2,
        dc::MAX_LEVEL as usize * 6 * H * 2,
        2 * H * 4 + 256 * 4,
    ]
}

/// Scratch bytes for `cap` rows (anchors), each part 256-aligned.
///
/// Upstream: `decoder.zig:29  pub fn scratchBytes`.
#[must_use]
pub fn scratch_bytes(cap: usize) -> usize {
    let mut total = 0usize;
    for n in parts(cap) {
        total += crate::align_256(n);
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors decoder.zig:297: decoder scratch at a million Gaussians fits one
    /// GPU buffer.
    #[test]
    fn decoder_scratch_at_a_million_gaussians_fits_one_gpu_buffer() {
        assert!(scratch_bytes(dc::MAX_ANCHORS) < (1usize << 32));
        assert!(scratch_bytes(1) > C * 2 * H * 2);
    }
}
