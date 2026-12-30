//! Depth policy and shared draft prices supplied by a model.
//!
//! Port of `zig/src/core/lanes/depth_constants.zig` (20 lines): the
//! constants record with the source's defaults.

use crate::hold_price::HoldCost;

/// The depth policy's tunables (upstream depth_constants.zig:2
/// Constants).
#[derive(Clone, Debug, PartialEq)]
pub struct Constants {
    /// draft work is fixed across positive depths
    pub fixed_draft_block: bool,
    /// a shared round's head step, when it differs from the lone price
    pub shared_step_ms: Option<f64>,
    /// weight of the newest round in a depth's acceptance
    pub depth_rate: f64,
    /// shared_costs came from another machine: learn what a row costs here
    pub learn_rows: bool,
    /// rounds between probes one depth deeper
    pub depth_probe_every: u64,
    /// weight of the newest round in a depth's measured time
    pub cost_rate: f64,
    /// a drafted depth must beat plain rounds' tokens a ms by this much
    pub plain_margin: f64,
    /// another depth must beat the one a stream holds by this much: a
    /// round's estimate is noisy
    pub depth_margin: f64,
    /// plain rounds between probes at most
    pub plain_wait_most: u64,
    /// drafts a stream offers past what its last shared round granted it
    pub draft_slack: i64,
    /// granted depths: drafts past a grant that verified every draft
    pub grant_slack: i64,
    /// granted depths: drafts past a grant that left some unverified
    pub short_slack: i64,
    /// a copy ahead takes the next round whole: the head drafts none for it
    pub copy_first: bool,
    /// under a confidence floor a greedy stream keeps its rates' depth too
    pub floor_rates: bool,
    /// a drafter's own hold pass by blocks and depth. Owned so `Config::new`
    /// keeps `Model.hold_costs` (config.zig:214) without a borrow into the
    /// caller's model; upstream stores the caller's slice.
    pub hold_costs: Vec<HoldCost>,
    /// a lazy drafter's absorb pass
    pub absorb_ms: f64,
}

impl Default for Constants {
    fn default() -> Constants {
        Constants {
            fixed_draft_block: false,
            shared_step_ms: None,
            depth_rate: 0.15,
            learn_rows: false,
            depth_probe_every: 8,
            cost_rate: 0.2,
            plain_margin: 1.05,
            depth_margin: 1.05,
            plain_wait_most: 128,
            draft_slack: 2,
            grant_slack: 1,
            short_slack: 0,
            copy_first: false,
            floor_rates: false,
            hold_costs: Vec::new(),
            absorb_ms: 0.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_defaults_are_the_sources() {
        let c = Constants::default();
        assert_eq!(c.depth_rate, 0.15);
        assert_eq!(c.cost_rate, 0.2);
        assert_eq!(c.depth_probe_every, 8);
        assert_eq!(c.plain_wait_most, 128);
        assert_eq!((c.draft_slack, c.grant_slack, c.short_slack), (2, 1, 0));
        assert_eq!(c.plain_margin, 1.05);
        assert_eq!(c.depth_margin, 1.05);
        assert!(!c.fixed_draft_block && !c.learn_rows && !c.copy_first && !c.floor_rates);
        assert_eq!(c.shared_step_ms, None);
        assert!(c.hold_costs.is_empty());
        assert_eq!(c.absorb_ms, 0.0);
    }
}
