//! MLX affine host launcher geometry: product args, tile constants and the
//! registry's shape conversions, over the tuning tables.
//!
//! Port of the host-visible half of `zig/src/hip/launches/affine.zig` (582
//! lines): `Arg`/`Routing`/`GroupTable`, the K-parallel tile table, `Kernels`
//! geometry methods (`tierTakes`, `rowLanes`, `gemmAlign`, `tableFor`,
//! `shapeOf`, `prefillShape`) and `env`. The loaded HIP tiles and launches
//! stay with the recorded device walks.

use crate::caps::{Caps, Generation};
use crate::matrix_item;
use crate::matrix_rows;
use crate::registry::{self, Env, Shape};
use crate::tuning::{self, Table};
use tensorfold_core::quant::types::Tables;

/// Matrix cores for products: `off` keeps every product on dot2 tiles;
/// `auto` and `on` use them where a tile exists.
pub use crate::launches::affine::Matrix;
/// Which product tiles a run takes; every one defaults on but gfx12's matrix
/// tiles (`gfx12`, TF_HIP_GFX12_WMMA).
pub use crate::launches::affine::Choices;

/// quant/mlx.hpp's `GroupTable`, `Routing` and `Affine` as the kernels take
/// them by value.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GroupTable {
    pub p: u64,
    pub kind: i32,
}

/// Upstream: `launches/affine.zig:31  pub const Routing`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Routing {
    pub items: u64,
    pub members: u64,
    pub x_div: i32,
    pub first: i32,
    pub few: i32,
    pub item_rows: i32,
}

impl Default for Routing {
    fn default() -> Routing {
        Routing {
            items: 0,
            members: 0,
            x_div: 1,
            first: 0,
            few: 0,
            item_rows: 0,
        }
    }
}

/// Upstream: `launches/affine.zig:32  pub const Arg`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Arg {
    pub x: u64,
    pub words: u64,
    pub scale: GroupTable,
    pub bias: GroupTable,
    pub out: u64,
    pub m: i32,
    pub n: i32,
    pub k: i32,
    pub bits: i32,
    pub group: i32,
    pub fp16: i32,
    pub route: Routing,
    pub out16: u64,
}

/// Upstream: `launches/affine.zig:81  pub const stream_cbs` (columns a lane
/// carries in the stream tile).
pub const STREAM_CBS: [i32; 3] = [2, 4, 8];
/// Upstream: `launches/affine.zig:82  pub const stream_rows` (its row counts:
/// columns * rows <= 16).
pub const STREAM_ROWS: [u8; 3] = [1, 2, 4];
/// Upstream: `launches/affine.zig:83  pub const stream_waves` (kStreamWaves).
pub const STREAM_WAVES: i32 = 4;
/// Upstream: `launches/affine.zig:84  pub const streams_wanted` (kStreamWavesWanted).
pub const STREAMS_WANTED: u64 = 3000;
/// Upstream: `launches/affine.zig:85  pub const stream_code_words` (kStreamCodeWords).
pub const STREAM_CODE_WORDS: i32 = 32;

/// Upstream: `launches/affine.zig:59  pub const bit_widths`.
pub const BIT_WIDTHS: [i32; 6] = [2, 3, 4, 5, 6, 8];
/// Upstream: `launches/affine.zig:60  pub const row_counts`.
pub const ROW_COUNTS: [u8; 4] = [1, 2, 4, 8];
/// Upstream: `launches/affine.zig:61  pub const piece_counts`.
pub const PIECE_COUNTS: [u8; 3] = [1, 2, 4];
/// Upstream: `launches/affine.zig:63  pub const lane_rows`.
pub const LANE_ROWS: i32 = 8;
/// Upstream: `launches/affine.zig:64  pub const lane_group_max`.
pub const LANE_GROUP_MAX: i32 = 128;

/// The K-parallel tiles of a short prompt: cb columns a lane set, r rows a
/// pass over up to rb row blocks.
///
/// Upstream: `launches/affine.zig:75  pub const KpTile`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KpTile {
    pub cb: i32,
    pub r: i32,
    pub waves: i32,
    pub rb: i32,
    pub loop_: bool,
}

/// Upstream: `launches/affine.zig:76  pub const kp_tiles`.
pub const KP_TILES: [KpTile; 4] = [
    KpTile {
        cb: 8,
        r: 1,
        waves: 2,
        rb: 2,
        loop_: false,
    },
    KpTile {
        cb: 4,
        r: 4,
        waves: 2,
        rb: 4,
        loop_: true,
    },
    KpTile {
        cb: 4,
        r: 8,
        waves: 2,
        rb: 4,
        loop_: false,
    },
    KpTile {
        cb: 4,
        r: 2,
        waves: 2,
        rb: 4,
        loop_: true,
    },
];

/// Which 128-row GEMM tile a launch runs: matrix cores (padded or skewed
/// rows), the dot2 tile, or the reference tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockKind {
    Matrix,
    Skew,
    Gemm,
    Block,
}

/// Upstream: `launches/affine.zig:84  pub const Kernels` (the host geometry
/// methods only; the loaded function fields are device-side).
pub struct Kernels;

impl Kernels {
    /// Whether block shape `tier` can take `m` rows: a tile that does not loop
    /// over its rows holds `rb * r` of them.
    ///
    /// Upstream: `launches/affine.zig:86  pub fn tierTakes`.
    #[must_use]
    pub fn tier_takes(tier: usize, m: i32) -> bool {
        tier >= KP_TILES.len() || KP_TILES[tier].loop_ || m <= KP_TILES[tier].rb * KP_TILES[tier].r
    }

    /// Groups a lane covers: the groups rounded up to a power of two, at most
    /// 32; none under four groups.
    ///
    /// Upstream: `launches/affine.zig:200  pub fn rowLanes`.
    #[must_use]
    pub fn row_lanes(groups: i32) -> i32 {
        if groups < 4 {
            return 0;
        }
        let mut lpc: i32 = 4;
        while lpc < groups && lpc < 32 {
            lpc <<= 1;
        }
        lpc
    }

    /// The bytes the GEMM tile's piece loads need the words aligned to, by
    /// width.
    ///
    /// Upstream: `launches/affine.zig:218  pub fn gemmAlign`.
    #[must_use]
    pub fn gemm_align(bits: i32) -> u64 {
        match bits {
            4 | 8 => 16,
            2 | 6 => 8,
            _ => 4,
        }
    }

    /// The GPU and the run's switches as the registry reads them.
    ///
    /// Upstream: `launches/affine.zig:228  pub fn env`.
    #[must_use]
    pub fn env(wmma: bool, matrix: bool, matrix_item: bool, mode: Matrix, stream_on: bool, tile_gemm: bool) -> Env {
        Env {
            bf16: wmma,
            matrix,
            matrix_item,
            matrix_on: matrix && mode != Matrix::Off,
            stream_on,
            gemm_on: tile_gemm,
        }
    }

    /// The costs of the GPU's generation: RDNA2's, the gfx11 ones for RDNA3
    /// and RDNA3.5, RDNA4's own.
    ///
    /// Upstream: `launches/affine.zig:246  pub fn tableFor`.
    #[must_use]
    pub fn table_for(caps: Caps) -> &'static Table<'static> {
        match caps.generation {
            Generation::Rdna2 => &tuning::GFX1030,
            Generation::Rdna3 => &tuning::GFX1100,
            Generation::Rdna3_5 => &tuning::GFX1151,
            Generation::Rdna4 => &tuning::GFX1201,
        }
    }

    /// The product of `a` as a shape: `items` is a routed plan's item count.
    ///
    /// Upstream: `launches/affine.zig:259  pub fn shapeOf`.
    #[must_use]
    pub fn shape_of(a: Arg, items: i32) -> Shape {
        let kind = match a.scale.kind {
            1 => Tables::Bf16,
            2 => Tables::F16,
            _ => Tables::F32,
        };
        Shape {
            m: a.m.max(0) as u32,
            n: a.n.max(0) as u32,
            k: a.k.max(0) as u32,
            bits: u8::try_from(a.bits).unwrap_or(0),
            group: u16::try_from(a.group).unwrap_or(0),
            fp16: a.fp16 != 0,
            tables: kind,
            tables_alike: a.scale.kind == a.bias.kind,
            x_aligned: a.x % 16 == 0,
            words_aligned: a.words % Self::gemm_align(a.bits) == 0,
            items: if a.route.items != 0 {
                items.max(0) as u32
            } else {
                0
            },
            plan_pairs: 0,
            expert_rows: 0,
            parts: 1,
            round: false,
            pairs: false,
        }
    }

    /// The product a prompt launch asks the registry about; a routed plan's
    /// pairs, and its average rows per expert.
    ///
    /// Upstream: `launches/affine.zig:472  pub fn prefillShape`.
    #[must_use]
    pub fn prefill_shape(a: Arg, items: i32, pairs: i32, expert_rows: i32) -> Shape {
        let mut shape = Self::shape_of(a, items);
        shape.plan_pairs = pairs.max(0) as u32;
        shape.expert_rows = expert_rows.max(0) as u32;
        shape
    }

    /// `prefillGo`'s plain matrix12 fill-tier rule: a plain matrix12 product
    /// with too few 128-row blocks takes a shorter tier, same bits.
    ///
    /// Upstream: `launches/affine.zig:484  pub fn prefillGo`'s matrix12 branch.
    #[must_use]
    pub fn prefill_tier(arch: &str, e: &registry::Entry, a: Arg) -> Option<usize> {
        if a.route.items == 0 && e.id.ends_with(".matrix12") {
            matrix_rows::fill_tier(arch, a.m, a.n)
        } else {
            None
        }
    }

    /// The MLX entry's launcher stub: `rows12::go` takes its tier; the host
    /// slice records the tier only.
    pub fn matrix_item_rows(tier: usize) -> usize {
        matrix_item::rows(tier)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `launches/affine.zig:566  test "the lane groups of a row tile"`.
    #[test]
    fn the_lane_groups_of_a_row_tile() {
        assert_eq!(0, Kernels::row_lanes(3));
        assert_eq!(4, Kernels::row_lanes(4));
        assert_eq!(32, Kernels::row_lanes(64));
    }

    /// Port-added: the K-parallel tile row limits and GEMM alignment follow
    /// upstream's tables.
    #[test]
    fn port_added_tier_takes_and_gemm_alignment() {
        assert!(Kernels::tier_takes(0, 2));
        assert!(!Kernels::tier_takes(0, 3));
        assert!(Kernels::tier_takes(1, 100));
        assert!(!Kernels::tier_takes(2, 33));
        assert!(Kernels::tier_takes(3, 9));
        assert!(Kernels::tier_takes(4, 9999));
        assert_eq!(16, Kernels::gemm_align(4));
        assert_eq!(16, Kernels::gemm_align(8));
        assert_eq!(8, Kernels::gemm_align(2));
        assert_eq!(8, Kernels::gemm_align(6));
        assert_eq!(4, Kernels::gemm_align(3));
        assert_eq!(64, Kernels::matrix_item_rows(0));
    }
}
