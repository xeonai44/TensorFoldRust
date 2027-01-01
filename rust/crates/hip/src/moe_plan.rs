//! The routed MoE plan's host tile arithmetic for MLX affine experts.
//!
//! Host-only port of `zig/src/hip/moe.zig:48`-`:115` and its five remaining
//! inline walks (`:244`, `:252`, `:264`, `:281`, `:302`, `:326`; the sixth
//! walk for `expert_rows` is already mirrored in `crate::moe`). `Ops` is
//! collapsed to the host `PlanOps` snapshot (window/prefill flags and the
//! loaded card's `Generation`); the embedded-kernel architecture string is
//! not carried by this host crate, so `CARD_PROMPT_FROM` uses the tuning
//! default `BLOCK_FROM`, while `card_prompt_from_arch` exposes the measured
//! `gfx1151` start for fixtures. Device tickets, buffers and launches stay
//! HIP runtime gaps.

use crate::caps::Generation;
use crate::tuning;

/// The decode tile's most rows. Upstream: `LANE_ROWS` (`moe.zig:49`).
pub const LANE_ROWS: usize = 8;
/// The GEMM tile's rows. Upstream: `BLOCK_ROWS` (`moe.zig:50`).
pub const BLOCK_ROWS: usize = 128;
/// Where the GEMM tile starts on a card without a measured start. Upstream:
/// `BLOCK_FROM` (`moe.zig:51`).
pub const BLOCK_FROM: usize = 64;
/// Items' pair cap. Upstream: `TILE` (`moe.zig:52`).
pub const TILE: usize = 16;

/// The host snapshot of the fields of `Ops` (`ops/ops.zig:29`) the plan
/// arithmetic reads: the lane-round window flag, the prompt-pass flag and the
/// loaded launcher's card generation (`affine.caps.generation`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlanOps {
    pub prefill: bool,
    pub window: bool,
    pub generation: Generation,
}

impl PlanOps {
    #[must_use]
    pub const fn new(prefill: bool, window: bool, generation: Generation) -> PlanOps {
        PlanOps {
            prefill,
            window,
            generation,
        }
    }
}

/// MoEBuffers' size for `rows` rows: the next power of two from 16.
///
/// Upstream: `bucket` (`moe.zig:55`).
#[must_use]
pub fn bucket(rows: usize) -> usize {
    let bits = if rows <= 1 {
        0
    } else {
        usize::BITS - (rows - 1).leading_zeros()
    };
    1usize << bits.max(4)
}

/// Plan rows for `rows` real rows: exact on explicit exact plans or RDNA3.5
/// lane verify rounds, else `bucket(rows)`.
///
/// Upstream: `planRows` (`moe.zig:61`).
#[must_use]
pub fn plan_rows(ops: PlanOps, exact: bool, rows: usize) -> usize {
    if exact || (ops.window && ops.generation == Generation::Rdna3_5) {
        rows
    } else {
        bucket(rows)
    }
}

/// The items a compacted plan of `pairs` over `experts` fills at `tile` rows
/// an item: a launch covers these of `cap`.
///
/// Upstream: `live` (`moe.zig:66`).
#[must_use]
pub fn live(pairs: usize, experts: usize, tile: usize, cap: usize) -> usize {
    cap.min(max_items(pairs, experts, tile))
}

/// `max_items(pairs, experts, min(TILE, LANE_ROWS))`: an item a used expert
/// plus one a tile of pairs past its first.
///
/// Upstream: `capacity` (`moe.zig:71`).
#[must_use]
pub fn capacity(pairs: usize, experts: usize) -> usize {
    max_items(pairs, experts, TILE.min(LANE_ROWS))
}

/// The most items a plan of `pairs` over `experts` fills with `tile` rows an
/// item.
///
/// Upstream: `maxItems` (`moe.zig:76`).
fn max_items(pairs: usize, experts: usize, tile: usize) -> usize {
    pairs.min(experts) + pairs / tile.max(1)
}

/// The fewest rows a prompt pass cuts at the GEMM tile on this build's card:
/// its tuning table's, else `BLOCK_FROM`.
///
/// Labelled adaptation: this host crate embeds no HIP code objects, so there
/// is no `kernels.arch` to look up. Upstream's `card_prompt_from`
/// (`moe.zig:81`) is the tuning default here, and `card_prompt_from_arch`
/// gives the lookup for an explicit architecture string.
pub const CARD_PROMPT_FROM: usize = BLOCK_FROM;

/// The measured prompt GEMM tile start for a compiled arch string, or the
/// default `BLOCK_FROM`. Upstream: `moe.zig:81` + `tuning/tuning.zig:20`.
#[must_use]
pub fn card_prompt_from_arch(arch: &str) -> usize {
    tuning::prompt_block_from(arch).unwrap_or(BLOCK_FROM)
}

/// `tile_for`: the decode tile below the GEMM tile's start, the GEMM tile
/// from there; a lane round keeps the decode tile.
///
/// Upstream: `tileFor` (`moe.zig:84`).
#[must_use]
pub fn tile_for(ops: PlanOps, rows: usize) -> usize {
    tile_of(rows, ops.window, ops.prefill, CARD_PROMPT_FROM)
}

/// `tile_for`'s rule on its own, for a fixture that plans as serving does: a
/// prompt pass's tile starts at `prompt_from`.
///
/// Upstream: `tileOf` (`moe.zig:89`).
#[must_use]
pub fn tile_of(rows: usize, window: bool, prefill: bool, prompt_from: usize) -> usize {
    // decode and the MTP draft head keep BLOCK_FROM: a card's start is gated on the prompt pass
    let from = if prefill { prompt_from } else { BLOCK_FROM };
    if rows < from || window {
        LANE_ROWS
    } else {
        BLOCK_ROWS
    }
}

/// The stacked shared expert's tile: it holds every row, so a prompt pass
/// never cuts it below the GEMM tile.
///
/// Upstream: `sharedTileFor` (`moe.zig:96`).
#[must_use]
pub fn shared_tile_for(ops: PlanOps, rows: usize) -> usize {
    shared_tile_of(rows, ops.window, ops.prefill)
}

/// `sharedTileFor`'s rule on its own, for a fixture that plans as serving
/// does.
///
/// Upstream: `sharedTileOf` (`moe.zig:101`).
#[must_use]
pub fn shared_tile_of(rows: usize, window: bool, prefill: bool) -> usize {
    // decode and lane rounds keep tile_for's: their launches take m as the most rows an item holds
    if prefill && !window {
        BLOCK_ROWS
    } else {
        tile_of(rows, window, prefill, BLOCK_FROM)
    }
}

/// The routed launches' m before the rows cap it: the most rows a plan's item
/// holds, the shared one's where it stacks.
///
/// Upstream: `itemRowsFor` (`moe.zig:107`).
#[must_use]
pub fn item_rows_for(ops: PlanOps, rows: usize, shared: bool) -> usize {
    item_rows_of(rows, ops.window, ops.prefill, shared, CARD_PROMPT_FROM)
}

/// `itemRowsFor`'s rule on its own, for a fixture that plans as serving does.
///
/// Upstream: `itemRowsOf` (`moe.zig:112`).
#[must_use]
pub fn item_rows_of(
    rows: usize,
    window: bool,
    prefill: bool,
    shared: bool,
    prompt_from: usize,
) -> usize {
    let tile = tile_of(rows, window, prefill, prompt_from);
    if shared {
        tile.max(shared_tile_of(rows, window, prefill))
    } else {
        tile
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::caps::Caps;

    fn ops() -> PlanOps {
        PlanOps::new(false, false, Generation::Rdna3)
    }

    /// Mirrors `moe.zig:244`: buffer sizes follow moe.run and max_items.
    #[test]
    fn buffer_sizes_follow_moe_run_and_max_items() {
        assert_eq!(16, bucket(1));
        assert_eq!(16, bucket(16));
        assert_eq!(32, bucket(17));
        assert_eq!(2048, bucket(2048));
        assert_eq!(129 + 16 * 9 / 8, capacity(16 * 9, 129));
    }

    /// Mirrors `moe.zig:252`: the routed products take the decode tile below
    /// 64 rows and in a lane round, the GEMM tile from 64 rows.
    #[test]
    fn the_routed_products_take_the_decode_tile_below_64_rows_and_in_a_lane_round_the_gemm_tile_from_64_rows()
     {
        let o = ops();
        let round = PlanOps { window: true, ..o };
        assert_eq!(LANE_ROWS, tile_for(o, 1));
        assert_eq!(LANE_ROWS, tile_for(o, BLOCK_FROM - 1));
        assert_eq!(BLOCK_ROWS, tile_for(o, BLOCK_FROM));
        assert_eq!(BLOCK_ROWS, tile_for(o, 2048));
        assert_eq!(LANE_ROWS, tile_for(round, BLOCK_FROM));
        assert_eq!(LANE_ROWS, tile_for(round, 2048));
    }

    /// Mirrors `moe.zig:264`: planRows keeps RDNA3.5 lane rounds exact while
    /// leaving non-RDNA3.5 and non-window launches bucketed.
    #[test]
    fn plan_rows_keeps_rdna3_5_lane_rounds_exact_while_leaving_non_rdna3_5_and_non_window_launches_bucketed()
     {
        for name in ["gfx1030", "gfx1100", "gfx1151", "gfx1201"] {
            let caps = Caps::of(name).expect("listed caps");
            let prefill = PlanOps::new(false, false, caps.generation);
            let window = PlanOps {
                window: true,
                ..prefill
            };
            assert_eq!(16, plan_rows(prefill, false, 3));
            assert_eq!(3, plan_rows(prefill, true, 3));
            let want = if caps.generation == Generation::Rdna3_5 {
                3
            } else {
                16
            };
            assert_eq!(want, plan_rows(window, false, 3));
            assert_eq!(3, plan_rows(window, true, 3));
        }
    }

    /// Mirrors `moe.zig:281`: the shared expert takes the GEMM tile in a
    /// prompt pass at any row count, the routed tile in decode and lane
    /// rounds.
    #[test]
    fn the_shared_expert_takes_the_gemm_tile_in_a_prompt_pass_at_any_row_count_the_routed_tile_in_decode_and_lane_rounds()
     {
        let o = ops();
        let prompt = PlanOps { prefill: true, ..o };
        let round = PlanOps { window: true, ..o };
        for rows in [2usize, 33, BLOCK_FROM - 1, BLOCK_FROM, 2048] {
            assert_eq!(BLOCK_ROWS, shared_tile_for(prompt, rows));
            // on a card that starts the GEMM tile at 64 the routed experts keep tile_for's in the same prompt pass
            assert_eq!(tile_for(o, rows), tile_of(rows, false, true, BLOCK_FROM));
            assert_eq!(tile_for(o, rows), shared_tile_for(o, rows));
            assert_eq!(LANE_ROWS, shared_tile_for(round, rows));
            // the launches' m holds the plan's largest item: the shared one only where it stacks in a prompt pass
            assert_eq!(BLOCK_ROWS, item_rows_for(prompt, rows, true));
            assert_eq!(tile_for(prompt, rows), item_rows_for(prompt, rows, false));
            assert_eq!(tile_for(o, rows), item_rows_for(o, rows, true));
            assert_eq!(LANE_ROWS, item_rows_for(round, rows, true));
            assert_eq!(
                tile_of(rows, false, true, BLOCK_FROM),
                item_rows_of(rows, false, true, false, BLOCK_FROM)
            );
        }
    }

    /// Mirrors `moe.zig:302`: a card's start moves a prompt pass's GEMM tile
    /// to 33 rows; decode, lane rounds and the MTP draft head keep 64.
    #[test]
    fn a_cards_start_moves_a_prompt_passs_gemm_tile_to_33_rows_decode_lane_rounds_and_the_mtp_draft_head_keep_64()
     {
        // decode and the MTP draft head run with neither switch, a lane round with `window`
        let o = ops();
        let round = PlanOps { window: true, ..o };
        for rows in [2usize, 9, 32, 33, 40, 56, 63, 64, 65, 128] {
            let gemm_at_33 = if rows >= 33 { BLOCK_ROWS } else { LANE_ROWS };
            let gemm_at_64 = if rows >= BLOCK_FROM {
                BLOCK_ROWS
            } else {
                LANE_ROWS
            };
            // a prompt pass on a card that starts at 33, and on one left at 64
            assert_eq!(gemm_at_33, tile_of(rows, false, true, 33));
            assert_eq!(gemm_at_64, tile_of(rows, false, true, BLOCK_FROM));
            // whatever the card: decode and the draft head at 64, a lane round at the decode tile
            assert_eq!(gemm_at_64, tile_of(rows, false, false, 33));
            assert_eq!(gemm_at_64, tile_for(o, rows));
            assert_eq!(LANE_ROWS, tile_of(rows, true, true, 33));
            assert_eq!(LANE_ROWS, tile_for(round, rows));
            // the launches' m follows: the routed tile, or the shared expert's whole item where it stacks in a prompt
            assert_eq!(gemm_at_33, item_rows_of(rows, false, true, false, 33));
            assert_eq!(BLOCK_ROWS, item_rows_of(rows, false, true, true, 33));
            assert_eq!(gemm_at_64, item_rows_of(rows, false, false, true, 33));
            assert_eq!(LANE_ROWS, item_rows_of(rows, true, true, true, 33));
        }
    }

    /// Mirrors `moe.zig:326`: live covers every item a route of any expert
    /// counts can fill. Labelled adaptation: a deterministic LCG stand-in
    /// draws the same skewed spreads as Zig's `DefaultPrng(0x11FE)`.
    #[test]
    fn live_covers_every_item_a_route_of_any_expert_counts_can_fill() {
        let mut state: u64 = 0x11FE;
        let mut next = |bound: usize| -> usize {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) as usize) % bound
        };
        let mut counts = [0usize; 64];
        for _ in 0..2000 {
            let experts = 1 + next(counts.len());
            let tile = 1 + next(32);
            // a skewed spread: most pairs on a few experts, as a router's are
            let mut pairs: usize = 0;
            for c in counts[0..experts].iter_mut() {
                *c = if next(2) == 0 {
                    0
                } else {
                    let bound = next(200);
                    next(1 + bound)
                };
                pairs += *c;
            }
            let mut filled: usize = 0; // tf_moe_route: an item a tile of each used expert's pairs
            for c in counts[0..experts].iter() {
                filled += c.div_ceil(tile);
            }
            let cap = filled + next(8);
            assert!(filled <= live(pairs, experts, tile, cap));
            assert!(live(pairs, experts, tile, cap) <= cap);
        }
    }

    /// Port-added: the explicit architecture lookup matches the tuning table
    /// and the host constant keeps the tuning default.
    #[test]
    fn port_added_card_prompt_from_arch_matches_tuning_and_keeps_the_default() {
        assert_eq!(BLOCK_FROM, CARD_PROMPT_FROM);
        assert_eq!(33, card_prompt_from_arch("gfx1151"));
        for chip in ["gfx1150", "gfx1100", "gfx1201", ""] {
            assert_eq!(BLOCK_FROM, card_prompt_from_arch(chip));
        }
    }
}
