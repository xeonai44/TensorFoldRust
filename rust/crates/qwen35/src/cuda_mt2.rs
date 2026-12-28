//! The FP8 MT2 row-tile attention entry points and whether this device selects
//! them.
//!
//! Host subset of `zig/src/families/qwen3_5/cuda_mt2.zig` (69 lines):
//! `MT2_ROWS_THROUGH` lives in `cuda_shapes`, `rows_through` (170-SM class
//! moves the whole-window bound unless w2 is on) and `qualifies` (the whole
//! model's shape decides, so a pipeline stage takes the tile one engine takes),
//! plus both upstream tests. Device function resolution (`Mt2.resolve`), module
//! lookups and test overrides stay device/environment gaps.

use crate::cuda_shapes::MT2_ROWS_THROUGH;
use crate::cuda_sm110::Geometry;

/// The 170-SM class takes 2-16 rows through the whole window, unless w2 is
/// on: beside w2 the tile keeps 131,071
/// (`cuda_mt2.zig:31  pub fn rowsThrough`).
#[must_use]
pub fn rows_through(sms: usize, w2: bool) -> usize {
    if sms == 170 && !w2 {
        262_144
    } else {
        MT2_ROWS_THROUGH
    }
}

/// The whole model's shape decides, so a pipeline stage takes the tile one
/// engine takes (`cuda_mt2.zig:36  pub fn qualifies`).
#[must_use]
pub fn qualifies(g: &Geometry) -> bool {
    g.model().dense27()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda_sm110::{Arith, Geometry, Kinds, Widths};

    /// Mirrors `cuda_mt2.zig:41` test "MT2 dispatch: the 2-16-row bound moves on
    /// the 170-SM class only, and not beside w2".
    #[test]
    fn mt2_dispatch_bound_moves_on_170_sm_only_not_w2() {
        assert_eq!(262_144, rows_through(170, false));
        assert_eq!(MT2_ROWS_THROUGH, rows_through(170, true));
        for sms in [48usize, 82, 84, 188] {
            for w2 in [false, true] {
                assert_eq!(MT2_ROWS_THROUGH, rows_through(sms, w2));
            }
        }
    }

    /// Mirrors `cuda_mt2.zig:49` test "Qwen stage: MT2 qualifies a stage
    /// exactly when it qualifies the whole model".
    #[test]
    fn qwen_stage_qualifies_like_whole_model() {
        let dense = Geometry {
            hidden: 5120,
            intermediate: 17408,
            layers: 64,
            vocab: 248320,
            k_heads: 16,
            v_heads: 48,
            q_heads: 24,
            kv_heads: 4,
            eps: 1e-6,
            tied: false,
            context: 4096,
            linear: [false; 128],
            arith: Arith::Qwen,
            bits: Widths::default(),
            kinds: Kinds::default(),
            ..Geometry::default()
        };
        let mut small = dense; // the 2B's hidden and depth
        small.hidden = 2048;
        small.layers = 24;
        let mut deep = dense; // 128 layers: a 64-layer stage of it is not the 27B
        deep.layers = 128;
        for (whole, want) in [(dense, true), (small, false), (deep, false)] {
            assert_eq!(want, qualifies(&whole));
            for first in 0..whole.layers {
                for end in first + 1..whole.layers + 1 {
                    let stage = whole.stage(first, end, first == 0).unwrap();
                    assert_eq!(want, qualifies(&stage));
                }
            }
        }
    }
}
