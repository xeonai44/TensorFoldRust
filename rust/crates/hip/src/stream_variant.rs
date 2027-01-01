//! The stream tile's item-rows gate: enables dead-row skipping only where
//! `stream_pick` picks RDNA3.5's single-round 3/4-row tile.
//!
//! Port of `zig/src/hip/launches/stream_variant.zig` (60 lines) and its walk
//! at `:33`.
//!
//! Labelled adaptations: the optional `Function` override handles and the
//! loaded kernel table stay device/launch gaps; [`Tile`] keeps `at`,
//! `per_block` and `item_rows` only. `a.route.item_rows` is the same `i32`
//! flag upstream writes.

use crate::affine;
use crate::caps::{Caps, Generation};
use crate::stream_pick::{self, Variant};

/// A launch's columns a lane, block width, and whether dead item rows skip
/// the fold. Upstream: `stream_variant.zig:9  pub const Tile`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tile {
    pub at: usize,
    pub per_block: i32,
    pub item_rows: bool,
}

/// Enables the item-rows gate on RDNA3.5.
/// Upstream: `stream_variant.zig:13  pub const Table` (the `override`
/// function handles are omitted).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Table {
    pub enabled: bool,
}

impl Table {
    /// Enables the item-rows gate on this GPU's generation; none elsewhere.
    /// Upstream: `stream_variant.zig:19  pub fn load`.
    #[must_use]
    pub fn load(caps: Caps) -> Table {
        Table {
            enabled: caps.generation == Generation::Rdna3_5,
        }
    }

    /// `stream_pick.zig`'s tile for `a` over `n` columns and `items`, setting
    /// `a.route.item_rows` when picked. Upstream: `stream_variant.zig:24
    /// pub fn pick`.
    #[must_use]
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors upstream pick's arguments"
    )]
    pub fn pick(
        &self,
        caps: Caps,
        a: &mut affine::Arg,
        lpc_log2: u32,
        n: i32,
        items: i32,
        pair_cols: i32,
        relu2: bool,
    ) -> Tile {
        let base = stream_pick::pick(
            caps.generation,
            a.m,
            lpc_log2,
            a.bits,
            n,
            items,
            pair_cols > 0,
        );
        let plain = pair_cols == 0 && !relu2 && a.out16 == 0;
        let use_items = self.enabled
            && stream_pick::variant(caps.generation, a.m, a.k, a.bits, a.route.items != 0, plain)
                == Variant::Items;
        a.route.item_rows = if use_items { 1 } else { 0 };
        Tile {
            at: base.at,
            per_block: base.per_block,
            item_rows: use_items,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn arg() -> affine::Arg {
        affine::Arg {
            m: 4,
            n: 2560,
            k: 640,
            bits: 4,
            group: 32,
            out: 1,
            route: affine::Routing {
                items: 1,
                members: 1,
                ..Default::default()
            },
            ..Default::default()
        }
    }

    /// Mirrors `stream_variant.zig:33`: item_rows stays off on an empty table,
    /// >4 rows, K > single_round_k, or fused epilogues.
    #[test]
    fn item_rows_stays_off_on_an_empty_table_4_rows_k_single_round_k_or_fused_epilogues() {
        let caps = Caps::of("gfx1151").unwrap();
        let empty = Table::default();
        let mut a = arg();
        let base = stream_pick::pick(caps.generation, 4, 5, 4, 2560, 22, false);
        let tile0 = empty.pick(caps, &mut a, 5, 2560, 22, 0, false);
        assert!(
            !tile0.item_rows
                && a.route.item_rows == 0
                && tile0.at == base.at
                && tile0.per_block == base.per_block
        );

        let loaded = Table::load(caps);
        let tile1 = loaded.pick(caps, &mut a, 5, 2560, 22, 0, false);
        assert!(tile1.item_rows && a.route.item_rows == 1);

        let mut a5 = a;
        a5.m = 5;
        let tile5 = loaded.pick(caps, &mut a5, 5, 2560, 22, 0, false);
        assert!(!tile5.item_rows && a5.route.item_rows == 0);

        let mut ak = a;
        ak.k = 1856;
        let tilek = loaded.pick(caps, &mut ak, 5, 2560, 22, 0, false);
        assert!(!tilek.item_rows && ak.route.item_rows == 0);

        let mut ar = a;
        ar.out = 0;
        ar.out16 = 1;
        let tiler = loaded.pick(caps, &mut ar, 5, 2560, 22, 0, true);
        assert!(!tiler.item_rows && ar.route.item_rows == 0);
    }
}
