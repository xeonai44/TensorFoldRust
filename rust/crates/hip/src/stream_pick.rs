//! The stream tile's columns a lane: the widest that fills the card, the
//! narrowest at RDNA3.5's one and two rows.
//!
//! Port of `zig/src/hip/launches/stream_pick.zig` (115 lines) and its host
//! tests. The stream kernel launches and `stream_variant.Table` device
//! function overrides stay with the recorded device walks.

use crate::affine;
use crate::caps::Generation;

fn cdiv(n: i32, by: i32) -> u64 {
    ((n + by - 1) / by) as u64
}

// Output columns a block of the `c`th width: its waves' lane groups times a
// lane's outputs.
fn per_block(c: usize, lpc_log2: u32, halves: i32) -> i32 {
    affine::STREAM_WAVES
        * (32i32 >> lpc_log2)
        * (affine::STREAM_CBS[c] / halves)
}

/// The row tile of `m` rows, an index into `STREAM_ROWS`: 1, 2, then 4 rows a
/// block (`stream_pick.zig:22  pub fn rowTile`).
#[must_use]
pub fn row_tile(m: i32) -> usize {
    if m == 1 {
        0
    } else if m == 2 {
        1
    } else {
        2
    }
}

/// A launch's columns a lane, an index into `STREAM_CBS`, and its output
/// columns a block (`stream_pick.zig:27  pub const Tile`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tile {
    pub at: usize,
    pub per_block: i32,
}

/// The tile for `m` rows of `n` outputs over `items`; a `pair` lane's columns
/// are the gate and up halves of outputs (`stream_pick.zig:30  pub fn pick`).
#[must_use]
#[allow(clippy::too_many_arguments, reason = "mirrors upstream pick's shape arguments")]
pub fn pick(
    generation: Generation,
    m: i32,
    lpc_log2: u32,
    bits: i32,
    n: i32,
    items: i32,
    pair: bool,
) -> Tile {
    let ri = row_tile(m);
    // RDNA3.5's one- and two-row launches keep more loads in flight with the
    // extra waves of the narrowest
    let narrowest = generation == Generation::Rdna3_5 && ri < 2;
    let halves: i32 = if pair { 2 } else { 1 };
    // the narrowest when no width fits the lane's registers
    let mut tile = Tile {
        at: 0,
        per_block: per_block(0, lpc_log2, halves),
    };
    let mut c = affine::STREAM_CBS.len();
    while c > 0 {
        c -= 1;
        let cb = affine::STREAM_CBS[c];
        // within the registers the lane's code words take
        if cb * i32::from(affine::STREAM_ROWS[ri]) > 16 || cb * bits > affine::STREAM_CODE_WORDS {
            continue;
        }
        tile = Tile {
            at: c,
            per_block: per_block(c, lpc_log2, halves),
        };
        let waves = cdiv(n, tile.per_block)
            * affine::STREAM_WAVES as u64
            * items as u64
            * cdiv(m, i32::from(affine::STREAM_ROWS[ri]));
        if !narrowest && waves >= affine::STREAMS_WANTED {
            break;
        }
    }
    tile
}

/// A variant of the stream tile (`stream_pick.zig:49  pub const Variant`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Variant {
    None,
    Items,
}

/// Maximum K (32 lanes * 32 codes) covered in one wave round before extra
/// rounds amortize the fold (`stream_pick.zig:53  pub const single_round_k`).
pub const SINGLE_ROUND_K: i32 = 32 * 32;

/// gfx1151's single-round plain routed 4-bit plans holding 3 or 4 rows skip
/// dead-row folds (`stream_pick.zig:56  pub fn variant`).
#[must_use]
pub fn variant(
    generation: Generation,
    m: i32,
    k: i32,
    bits: i32,
    routed: bool,
    plain: bool,
) -> Variant {
    if generation != Generation::Rdna3_5
        || row_tile(m) != 2
        || m > 4
        || !(1..=SINGLE_ROUND_K).contains(&k)
    {
        return Variant::None;
    }
    if routed && plain && bits == 4 {
        Variant::Items
    } else {
        Variant::None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::caps::Caps;

    /// Mirrors `stream_pick.zig:61` test "the widest columns that fill the
    /// card, and RDNA3.5's narrowest at one and two rows".
    #[test]
    fn widest_columns_and_rdna35_narrowest() {
        assert_eq!(1, pick(Generation::Rdna3, 1, 5, 4, 12352, 1, false).at);
        assert_eq!(2, pick(Generation::Rdna3, 1, 5, 4, 248320, 1, false).at);
        assert_eq!(2, pick(Generation::Rdna3, 2, 5, 4, 248320, 1, false).at);
        assert_eq!(0, pick(Generation::Rdna3_5, 1, 5, 4, 12352, 1, false).at);
        assert_eq!(0, pick(Generation::Rdna3_5, 1, 5, 4, 248320, 1, false).at);
        assert_eq!(0, pick(Generation::Rdna3_5, 2, 5, 4, 248320, 1, false).at);
    }

    /// Mirrors `stream_pick.zig:72` test "three rows and more keep the widest
    /// that fills the card on every generation".
    #[test]
    fn three_rows_keep_widest() {
        assert_eq!(1, pick(Generation::Rdna3, 4, 5, 4, 248320, 1, false).at);
        assert_eq!(1, pick(Generation::Rdna3_5, 4, 5, 4, 248320, 1, false).at);
        assert_eq!(1, pick(Generation::Rdna3_5, 3, 5, 4, 248320, 1, false).at);
    }

    /// Mirrors `stream_pick.zig:80` test "a routed pair counts its gate and up
    /// as one column, over every item".
    #[test]
    fn routed_pair_counts_as_one_column() {
        assert_eq!(
            Tile {
                at: 2,
                per_block: 16
            },
            pick(Generation::Rdna3, 1, 5, 4, 512, 40, true)
        );
        assert_eq!(
            Tile {
                at: 0,
                per_block: 4
            },
            pick(Generation::Rdna3_5, 1, 5, 4, 512, 40, true)
        );
    }

    /// Mirrors `stream_pick.zig:88` test "a width no column count fits falls
    /// back to the narrowest tile and its block width".
    #[test]
    fn no_fitting_width_falls_back_narrowest() {
        assert_eq!(
            Tile {
                at: 0,
                per_block: 8
            },
            pick(Generation::Rdna3, 1, 5, 32, 12352, 1, false)
        );
        assert_eq!(
            Tile {
                at: 0,
                per_block: 4
            },
            pick(Generation::Rdna3_5, 1, 5, 32, 512, 9, true)
        );
    }

    /// Mirrors `stream_pick.zig:96` test "the row tile takes 1, 2, then 4 rows
    /// a block".
    #[test]
    fn row_tile_takes_1_2_then_4() {
        assert_eq!(0, row_tile(1));
        assert_eq!(1, row_tile(2));
        assert_eq!(2, row_tile(3));
        assert_eq!(2, row_tile(16));
    }

    /// Mirrors `stream_pick.zig:104` test "only RDNA3.5's single-round plain
    /// routed 4-bit plans of 3 or 4 rows take item_rows; the rest keep it off".
    #[test]
    fn only_rdna35_single_round_plain_routed_4bit_3_or_4_rows_takes_items() {
        for name in [
            "gfx1030", "gfx1100", "gfx1101", "gfx1150", "gfx1151", "gfx1152", "gfx1153",
            "gfx1200", "gfx1201",
        ] {
            let g = Caps::of(name).unwrap().generation;
            for bits in affine::BIT_WIDTHS {
                for k in [512, 640, 1024, 1056, 1856, 2048, 2688] {
                    for rows in 1i32..65 {
                        for routed in [false, true] {
                            for plain in [false, true] {
                                let m = rows;
                                let want = if g == Generation::Rdna3_5
                                    && bits == 4
                                    && routed
                                    && plain
                                    && (m == 3 || m == 4)
                                    && k <= SINGLE_ROUND_K
                                {
                                    Variant::Items
                                } else {
                                    Variant::None
                                };
                                assert_eq!(want, variant(g, m, k, bits, routed, plain));
                            }
                        }
                    }
                }
            }
        }
    }
}
