//! The XPU Qwen27 DFlash2 drafter's host policy: tree width caps, cold-band
//! priors and node chances, plus the lane-target facts rule.
//!
//! Port of `zig/src/native/xpu_dflash2.zig` (264 lines): `TREE_MIN`,
//! `lone_tile`, `cold_context`, `priced`, `prior`, `chances`, `facts`. The
//! live `Adapter`'s lattice/hold calls, lone timing rounds and `Drafted`
//! attachment ride the XPU runtime layer (upstream's `xpu_qwen27.drafter`).

use tensorfold_lanes::draft_tree::Landing;
use tensorfold_lanes::drafted::Drafted;
use tensorfold_lanes::lone_costs;
use tensorfold_lanes::Model;

/// Drafts from which a stream's window is a DFlash2 tree (below: its chain).
///
/// Upstream: `xpu_dflash2.zig:11  pub const TREE_MIN`.
pub const TREE_MIN: u32 = 5;

/// Calibration probes every 4 rows, from row 2: 1, 5, 9, 13 and 15 drafts.
///
/// Upstream: `xpu_dflash2.zig:22  pub const lone_tile`.
pub const LONE_TILE: u32 = 4;

/// Prompt rows from which a cold band's prior narrows: the drafter's window
/// plus one (xpu/drafter.zig WIN + 1).
///
/// Upstream: `xpu_dflash2.zig:31  pub const cold_context`.
pub const COLD_CONTEXT: usize = 2048;

/// The round loop's facts through Drafted as the lane target gave them alone
/// (its own rule shares a round's rows).
///
/// Upstream: `xpu_dflash2.zig:14  pub fn facts`.
#[must_use]
pub fn facts<'t, 'd>(wrap: &'t Drafted<'d>, target: Model<'t>) -> Model<'t> {
    let mut m = wrap.facts(target);
    m.allocate_shared_drafts = target.allocate_shared_drafts;
    m
}

/// The drafts a lone tree grows under the `XPU_TREE` cap, 15 at most; None:
/// under 2 there is no width to choose.
///
/// Upstream: `xpu_dflash2.zig:26  pub fn priced`.
#[must_use]
pub fn priced(cap: u32) -> Option<u32> {
    let n = cap.min(15);
    if n >= 2 { Some(n) } else { None }
}

/// A grown tree's node chances: each its landing chance under its parent times
/// its parent's, as the CUDA drafter's.
///
/// Upstream: `xpu_dflash2.zig:32  pub fn chances`.
pub fn chances(
    landing: &Landing,
    sampled: bool,
    parents: &[i32],
    own: &[f64],
    out: &mut [f64],
) {
    for i in 0..out.len() {
        let parent = parents[i];
        out[i] = landing.chance(sampled, own[i])
            * if parent >= 0 { out[parent as usize] } else { 1.0 };
    }
}

/// A cold band's fixed nodes by prompt rows: the full tree, then 7 in band 0,
/// then 3 (the receipt's best fixed trees).
///
/// Upstream: `xpu_dflash2.zig:38  pub fn prior`.
#[must_use]
pub fn prior(rows: usize) -> u32 {
    if rows < COLD_CONTEXT {
        15
    } else if lone_costs::band(rows) == 0 {
        7
    } else {
        3
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `xpu_dflash2_lone_test.zig` "draft sources: XPU_TREE caps a lone tree, and under 2 nodes nothing is priced".
    #[test]
    fn draft_sources_xpu_tree_caps_a_lone_tree_and_under_2_nodes_nothing_is_priced() {
        assert_eq!(priced(40), Some(15));
        assert_eq!(priced(3), Some(3));
        assert_eq!(priced(1), None);
        assert_eq!(priced(0), None);
        for cap in [2u32, 3, 7, 40] {
            assert_eq!(priced(cap), Some(cap.min(15)));
        }
    }

    /// Mirrors `xpu_dflash2_lone_test.zig` "draft sources: a cold band's first request draws a prior by prompt length, under the cap"
    /// (the prompt-length boundary cases without a live engine).
    #[test]
    fn draft_sources_a_cold_bands_first_request_draws_a_prior_by_prompt_length_under_the_cap() {
        for (rows, nodes) in [
            (COLD_CONTEXT - 1, 15u32),
            (COLD_CONTEXT, 7),
            (COLD_CONTEXT + 1, 7),
            (8191, 7),
            (8192, 3),
            (8193, 3),
            (131072, 3),
        ] {
            assert_eq!(prior(rows), nodes, "rows {rows}");
            assert_eq!(prior(rows).min(priced(15).unwrap()), nodes);
        }
        // explicit small caps win over the prior
        assert_eq!(prior(100).min(priced(3).unwrap()), 3);
        assert_eq!(prior(4000).min(priced(5).unwrap()), 5);
    }

    /// Mirrors `xpu_dflash2_lone_test.zig` "draft sources: the prior's boundaries are the prompt's length, after the first token is committed".
    #[test]
    fn draft_sources_the_priors_boundaries_are_the_prompts_length_after_the_first_token_is_committed() {
        // the prompt's length boundary cases before its first token is committed
        for (prompt, nodes) in [
            (COLD_CONTEXT - 1, 15u32),
            (COLD_CONTEXT, 7),
            (8191, 7),
            (8192, 3),
        ] {
            assert_eq!(prior(prompt), nodes, "prompt {prompt}");
        }
        assert_eq!(TREE_MIN, 5);
        assert_eq!(LONE_TILE, 4);
        assert_eq!(COLD_CONTEXT, 2048);
    }

    /// Port-added: `chances` multiplies each node's landing chance by its
    /// parent's, with a rooted node using 1.0; a sampled and greedy landing
    /// bin independently.
    #[test]
    fn port_added_chances_multiply_parent_and_own_landing_chance() {
        let mut landing = Landing::default();
        landing.observe_tree(false, &[-1, 0, 1], &[0.0, 0.0, 0.0], 3, &[1, 2, 0]);
        let parents = [-1i32, 0, 1];
        let own = [-0.1, -0.2, -0.3];
        let mut out = [0.0f64; 3];
        chances(&landing, false, &parents, &own, &mut out);
        let c0 = landing.chance(false, own[0]);
        let c1 = landing.chance(false, own[1]);
        let c2 = landing.chance(false, own[2]);
        assert!((out[0] - c0).abs() < 1e-12);
        assert!((out[1] - c0 * c1).abs() < 1e-12);
        assert!((out[2] - out[1] * c2).abs() < 1e-12);
        let mut sampled = [0.0f64; 3];
        chances(&landing, true, &parents, &own, &mut sampled);
        assert!(sampled[0] > 0.0 && sampled[0] <= 1.0);
    }
}
