//! The stream tile's launch layout: shared sides and where a round's row
//! blocks lie on the grid.
//!
//! Port of `zig/src/hip/launches/stream_layout.zig` (32 lines) and its walk at
//! `:25`.
//!
//! Labelled adaptation: upstream's `hl.Dim3` becomes the local [`Dim3`] host
//! value; the HIP launch itself stays a device gap.

/// `quant/mlx_tiles.hpp`'s `StreamSides`: up to four products that share x, K,
/// width and group in one launch.
/// Upstream: `stream_layout.zig:7  pub const StreamSides`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StreamSides {
    pub words: [u64; 4],
    pub scale: [u64; 4],
    pub bias: [u64; 4],
    pub out: [u64; 4],
    pub n: [i32; 4],
    pub first: [i32; 5],
    pub count: i32,
    pub out_half: i32,
    pub pair_cols: i32,
    pub limit: f32,
}

impl Default for StreamSides {
    fn default() -> StreamSides {
        StreamSides {
            words: [0; 4],
            scale: [0; 4],
            bias: [0; 4],
            out: [0; 4],
            n: [0; 4],
            first: [0; 5],
            count: 0,
            out_half: 0,
            pair_cols: 0,
            limit: 0.0,
        }
    }
}

/// A launch grid (`hl.Dim3`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dim3 {
    pub x: u32,
    pub y: u32,
    pub z: u32,
}

/// The stream tile's grid; `stream_tile` reads a one-row grid over more than
/// one row block as interleaved on x.
/// Upstream: `stream_layout.zig:20  pub fn grid`.
#[must_use]
pub fn grid(interleave: bool, blocks: u32, ny: u32, items: i32) -> Dim3 {
    if interleave && ny > 1 {
        Dim3 {
            x: blocks * ny,
            y: 1,
            z: items as u32,
        }
    } else {
        Dim3 {
            x: blocks,
            y: ny,
            z: items as u32,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `stream_layout.zig:25`: a round's row blocks interleave on x
    /// only when there are several and the launch asks.
    #[test]
    fn a_rounds_row_blocks_interleave_on_x_only_when_there_are_several_and_the_launch_asks() {
        let on = grid(true, 30, 4, 2);
        assert!(on.x == 120 && on.y == 1 && on.z == 2);
        let off = grid(false, 30, 4, 2);
        assert!(off.x == 30 && off.y == 4 && off.z == 2);
        let one = grid(true, 30, 1, 1);
        assert!(one.x == 30 && one.y == 1 && one.z == 1);
        assert_eq!(StreamSides::default().count, 0);
    }
}
