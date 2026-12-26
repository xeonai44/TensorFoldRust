//! BiRefNet's squeeze and decoder on Metal: the host part of the level
//! geometry.
//!
//! Port of `zig/src/families/idol/birefnet_decoder.zig` (102 lines). The Metal
//! passes `squeeze`, `block`, `aspp`, `patches`, `decode`, `level` and `head`
//! are device-only and left out of this host crate.

use crate::birefnet_weights as wts;

const C: [usize; 4] = wts::CHANNELS;

/// Each level's input channels (the previous level's output plus its image
/// patches' convolution) and grid side.
pub const LEVEL_IN: [usize; 4] = [
    C[0] + C[0] / 8,
    C[1] + C[0] / 8,
    C[2] + C[1] / 8,
    C[3] + C[2] / 8,
];
pub const LEVEL_SIDE: [usize; 4] = [32, 64, 128, 256];
/// Each level's output channels (decoder_block4 .. 1), and the image patches'
/// tile side at each level.
pub const LEVEL_OUT: [usize; 4] = [C[1], C[2], C[3], C[3] / 2];
/// Upstream: `birefnet_decoder.zig:16  const ipt_tile`.
pub const IPT_TILE: [usize; 4] = [32, 16, 8, 4];

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors birefnet_decoder.zig:99: the levels' widths are the decoder
    /// blocks' inputs. Port-added: also checks the fixed grid sides and tiles.
    #[test]
    fn the_levels_widths_are_the_decoder_blocks_inputs() {
        assert_eq!([3456usize, 1920, 960, 480], LEVEL_IN);
        assert_eq!(240, LEVEL_OUT[3] + C[3] / 8);
        assert_eq!([32usize, 64, 128, 256], LEVEL_SIDE);
        assert_eq!([1536usize, 768, 384, 192], LEVEL_OUT);
        assert_eq!([32usize, 16, 8, 4], IPT_TILE);
    }
}
