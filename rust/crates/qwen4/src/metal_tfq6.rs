//! Qwen4's TFP6 MoE bridge over the existing Metal command session and the
//! A8 projection kernels.
//!
//! Port of `zig/src/families/qwen4/metal_tfq6.zig` (258 lines) — the host
//! arithmetic: the launch ABI records and the scratch size. The bridge's
//! loads and launches ride the Metal device tranche.

use crate::moe_geometry::{EXPERTS, TOP};

/// The router's tile rows (upstream metal_tfq6.zig:16 tile_rows).
pub const TILE_ROWS: usize = 16;

/// One routed tile (upstream metal_tfq6.zig:17 Tile; the extern ABI is 16
/// bytes).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Tile {
    pub expert: u32,
    pub offset: u32,
    pub count: u32,
    pub reserved: u32,
}

const _: () = assert!(std::mem::size_of::<Tile>() == 16);

/// The route's bucket record (upstream metal_tfq6.zig:18 Bucket).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct Bucket {
    pub rows: u32,
    pub top_k: u32,
    pub experts: u32,
    pub tile_bm: u32,
}

impl Default for Bucket {
    fn default() -> Bucket {
        Bucket {
            rows: 0,
            top_k: 0,
            experts: 0,
            tile_bm: TILE_ROWS as u32,
        }
    }
}

/// The projection's launch parameters (upstream metal_tfq6.zig:19 Params).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct Params {
    pub rows: u32,
    pub top_k: u32,
    pub n: u32,
    pub k: u32,
    pub orig_n: u32,
    pub orig_k: u32,
    pub add_res: u32,
    pub eps: f32,
}

const _: () = assert!(std::mem::size_of::<Bucket>() == 16);
const _: () = assert!(std::mem::size_of::<Params>() == 32);

fn rounded_tiles(rows: usize) -> usize {
    rows.div_ceil(TILE_ROWS)
}

fn routed_tiles(rows: usize) -> usize {
    rounded_tiles(rows * TOP) + EXPERTS
}

/// The routed scratch's bytes: the tiles and the per-slot picks
/// (upstream metal_tfq6.zig:41 scratchBytes).
pub fn scratch_bytes(rows: usize) -> usize {
    routed_tiles(rows) * std::mem::size_of::<Tile>() + rows * TOP * std::mem::size_of::<u32>()
}

/// Whether the first MoE TFP6 shard is in `dir`
/// (upstream metal_tfq6.zig:45 hasFirst).
pub fn has_first(dir: &std::path::Path) -> bool {
    dir.join("moe_L00.tffp6").exists()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_scratch_is_the_routed_tiles_and_the_picks() {
        // upstream carries no test in the host half; the walk pins the
        // arithmetic: 16 rows round to one tile, times 8 picks, plus the
        // 256 experts, plus the picks' u32s
        assert_eq!(scratch_bytes(1), (1 + EXPERTS) * 16 + 8 * 4); // 8 picks in one tile
        assert_eq!(scratch_bytes(16), (8 + EXPERTS) * 16 + 128 * 4); // 128 picks in eight tiles
        assert_eq!(scratch_bytes(17), (9 + EXPERTS) * 16 + 136 * 4); // 136 picks in nine
        // the ABI records keep their sizes
        assert_eq!(std::mem::size_of::<Tile>(), 16);
        assert_eq!(std::mem::size_of::<Bucket>(), 16);
        assert_eq!(std::mem::size_of::<Params>(), 32);
    }

    /// The first-shard probe is the `moe_L00.tffp6` file's presence
    /// (upstream metal_tfq6.zig:45).
    #[test]
    fn the_first_shard_probe_sees_the_file() {
        let dir = std::env::temp_dir().join(format!(
            "tensorfold-tfq6-first-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        assert!(!has_first(&dir));
        std::fs::write(dir.join("moe_L00.tffp6"), [0u8; 4]).unwrap();
        assert!(has_first(&dir));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
