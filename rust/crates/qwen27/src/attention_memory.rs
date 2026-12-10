//! Allocation geometry shared by prompt admission and the actual attention
//! scratch owner.
//!
//! Port of `zig/src/families/qwen27/attention_memory.zig` (23 lines; upstream
//! takes the limits as an `anytype`, the port names its fields).

use crate::attention_plan::{self as planning, Geometry};

/// What a layout is planned from: the attention geometry and the round's
/// shape.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub geometry: Geometry,
    pub rows: usize,
    pub streams: usize,
    pub keys: usize,
    pub shared_prefix: bool,
}

/// The attention scratch's sizes (attention_memory.zig:3 Layout).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub tiles: u32,
    pub chunks: u32,
    pub tail_chunks: u32,
    pub chunk_rows: usize,
    pub sizes: [usize; 17],
}

impl Layout {
    /// The layout of `limits`: tiles, chunks, the tail, the chunk rows and
    /// the seventeen buffer sizes (attention_memory.zig:8 init).
    pub fn init(limits: &Limits) -> Layout {
        let hk: usize = limits.geometry.kv_heads as usize;
        let dim: usize = limits.geometry.dim as usize;
        let tiles = (limits.rows * limits.geometry.group() as usize).div_ceil(16) + limits.streams;
        let chunks = (limits.keys.div_ceil(512))
            .max((planning::FINE_UNTIL + 128).div_ceil(planning::FINE_CHUNK));
        let rp: usize = tiles * 16;
        let a: usize = if limits.shared_prefix {
            hk * chunks * rp
        } else {
            0
        };
        // a tail of up to 191 keys over 128-key chunks
        let tail_chunks = if limits.shared_prefix { 3 } else { chunks };
        let tree_rows = if limits.shared_prefix {
            limits.rows
        } else {
            limits.rows.min(planning::MAX_ROWS)
        };
        let chunk_rows = if limits.shared_prefix {
            tree_rows * 16
        } else {
            (tree_rows * 16).max(rp)
        };
        let b: usize = hk * tail_chunks * chunk_rows;
        // pick: the scan's flag, then two indirect grids
        let sizes = [
            tiles * 4,
            rp * 4,
            limits.rows * planning::NODE_WORDS * 4,
            limits.rows * planning::PATH_WIDTH * 4,
            limits.rows * 4,
            hk * rp * dim * 2,
            hk * tree_rows * 16 * dim * 2,
            a * dim * 4,
            a * 4,
            a * 4,
            b * dim * 4,
            b * 4,
            b * 4,
            limits.rows * hk * dim * 2,
            limits.rows * hk * dim * 2,
            48,
            limits.rows * 3 * 4,
        ];
        Layout {
            tiles: tiles as u32,
            chunks: chunks as u32,
            tail_chunks: tail_chunks as u32,
            chunk_rows,
            sizes,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_layout_sizes_a_shared_prefix_round_from_its_limits() {
        let limits = Limits {
            geometry: Geometry::default(),
            rows: 4,
            streams: 2,
            keys: 1000,
            shared_prefix: true,
        };
        let l = Layout::init(&limits);
        // (4 * 6 + 15) / 16 + 2
        assert_eq!(l.tiles, 4);
        // the fine chunk floor wins over 1000 keys' two chunks
        assert_eq!(
            l.chunks,
            (planning::FINE_UNTIL + 128).div_ceil(planning::FINE_CHUNK) as u32
        );
        assert_eq!(l.tail_chunks, 3);
        assert_eq!(l.chunk_rows, 4 * 16);
        assert_eq!(l.sizes[0], 4 * 4);
        assert_eq!(l.sizes[2], 4 * planning::NODE_WORDS * 4);
        assert_eq!(l.sizes[5], 4 * l.tiles as usize * 16 * 256 * 2);
        // without a shared prefix there is no prefix scratch and the tail takes the chunks
        let tree = Layout::init(&Limits {
            shared_prefix: false,
            ..limits
        });
        assert_eq!(tree.chunks, l.chunks);
        assert_eq!(tree.tail_chunks, tree.chunks);
        assert_eq!(tree.sizes[7], 0);
    }
}
