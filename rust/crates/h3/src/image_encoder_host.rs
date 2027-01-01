//! MiniMax-H3-Image's encoder host planning constants: GroupNorm chunk counts
//! per pixel count and the tile scratch's part count.
//!
//! Port of the host helper of `families/h3/image_encoder.zig` (`max_tile`
//! `:15`, `chunk` `:17`, `chunks` `:93`). The Metal kernels, pipeline setup,
//! weight packing, encoder scratch allocation and tile encoding stay device
//! gaps.

/// The largest tile side the scratch is planned for (the release's is 256)
/// (`image_encoder.zig:15  pub const max_tile`).
pub const MAX_TILE: usize = 512;
/// Pixels a GroupNorm part sums (`image_encoder.zig:17  pub const chunk`).
pub const CHUNK: usize = 256;

/// GroupNorm's parts for `pixels` (`image_encoder.zig:93  pub fn chunks`).
///
/// Labelled adaptation: `div_ceil` is the same ceiling division for every
/// representable upstream input and, unlike `pixels + CHUNK - 1`, cannot
/// overflow near `usize::MAX`.
#[must_use]
pub fn chunks(pixels: usize) -> usize {
    pixels.div_ceil(CHUNK)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: upstream has no inline walk for `chunks`; pins the chunk
    /// boundaries, a worst-case 512x512 tile and the overflow-safe edge.
    #[test]
    fn chunks_round_up_to_whole_256_pixel_groupnorm_parts() {
        assert_eq!(MAX_TILE, 512);
        assert_eq!(CHUNK, 256);
        assert_eq!(chunks(0), 0);
        assert_eq!(chunks(1), 1);
        assert_eq!(chunks(255), 1);
        assert_eq!(chunks(256), 1);
        assert_eq!(chunks(257), 2);
        assert_eq!(chunks(512), 2);
        assert_eq!(chunks(256 * 256), 256);
        assert_eq!(chunks(MAX_TILE * MAX_TILE), 1024);
        assert_eq!(chunks(usize::MAX), usize::MAX.div_ceil(CHUNK));
    }

    /// Port-added: the encoder's per-level scratch part count
    /// (`image_encoder.zig:245`) is `chunks(side * side) * wide` at the
    /// release tile size, over the downsampled sides and widest layer pairs.
    #[test]
    fn encoder_parts_use_the_chunk_count_over_the_level_sides_and_widest_width() {
        for side in [256usize, 128, 64, 32, 16] {
            for wide in [64usize, 128, 256, 512] {
                assert_eq!(
                    chunks(side * side) * wide,
                    (side * side).div_ceil(CHUNK) * wide
                );
            }
        }
    }
}
