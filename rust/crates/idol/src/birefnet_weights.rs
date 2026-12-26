//! BiRefNet's weights (speridlabs/idol's birefnet.safetensors, fp16) as fp32
//! GEMM operands in one Metal buffer: the host part of the geometry and the
//! relative-position-index check.
//!
//! Port of `zig/src/families/idol/birefnet_weights.zig` (314 lines). The Metal
//! `Checkpoint`, `Packer`, `Weights` buffer load and tensor packing are
//! device-only and left out of this host crate.

/// The released geometry: Swin-L (embed 192, depths 2 2 18 2, heads 6 12 24 48,
/// windows of 12), decoder widths.
pub const EMBED: usize = 192;
pub const DEPTHS: [usize; 4] = [2, 2, 18, 2];
pub const HEADS: [usize; 4] = [6, 12, 24, 48];
pub const WINDOW: usize = 12;
pub const WIDTHS: [usize; 4] = [192, 384, 768, 1536];
/// The decoder's channels after the backbone's two passes are concatenated
/// (mul_scl_ipt='cat').
pub const CHANNELS: [usize; 4] = [3072, 1536, 768, 384];
pub const INTER: usize = 64;
/// The squeeze's input: the four concatenated features, the three finer ones
/// resized to the coarsest grid.
pub const SQUEEZE_IN: usize = CHANNELS[0] + CHANNELS[1] + CHANNELS[2] + CHANNELS[3];
pub const ASPP_PLANES: usize = 256;
/// The tensors the file holds: 742, ZhengPeng7/BiRefNet's less its 12
/// training-only ones.
pub const TENSOR_COUNT: usize = 742;
pub const LN_EPS: f32 = 1e-5;
pub const BN_EPS: f64 = 1e-5;

/// The deformable branches' kernel sides: aspp1, then aspp_deforms 0, 1, 2.
pub const BRANCH_K: [usize; 4] = [1, 1, 3, 7];

/// The relative position index at (i, j) that br_window computes and
/// `relative_position_index` must hold: `(i/12 + 11 - j/12) * 23 +
/// (i%12 + 11 - j%12)`.
///
/// Upstream: `birefnet_weights.zig:206  const want` (inside `Packer.index`).
#[must_use]
pub fn relative_position_index(i: usize, j: usize) -> i64 {
    ((i / WINDOW + WINDOW - 1 - j / WINDOW) * 23 + (i % WINDOW + WINDOW - 1 - j % WINDOW)) as i64
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors birefnet_weights.zig:311: the decoder's widths follow the
    /// backbone's: 5,760 channels into the squeeze, 240 into the head.
    #[test]
    fn the_decoders_widths_follow_the_backbones() {
        assert_eq!(5760, SQUEEZE_IN);
        assert_eq!(240, CHANNELS[3] / 2 + CHANNELS[3] / 8);
        assert_eq!(192, EMBED);
        assert_eq!([2usize, 2, 18, 2], DEPTHS);
        assert_eq!([6usize, 12, 24, 48], HEADS);
        assert_eq!(12, WINDOW);
        assert_eq!([192usize, 384, 768, 1536], WIDTHS);
        assert_eq!(742, TENSOR_COUNT);
        assert_eq!([1usize, 1, 3, 7], BRANCH_K);
    }

    /// Port-added: `relative_position_index` matches upstream `Packer.index`'s
    /// formula over all 144 x 144 window slots.
    #[test]
    fn relative_position_index_matches_the_window_formula() {
        for i in 0..144 {
            for j in 0..144 {
                let want = ((i / WINDOW + WINDOW - 1 - j / WINDOW) * 23
                    + (i % WINDOW + WINDOW - 1 - j % WINDOW)) as i64;
                assert_eq!(want, relative_position_index(i, j));
            }
        }
        assert_eq!(11 * 23 + 11, relative_position_index(0, 0));
    }
}
