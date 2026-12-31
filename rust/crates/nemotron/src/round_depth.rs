//! A GPU round's head depth, priced by the backend's window-cost table and
//! head step time.
//!
//! Port of `zig/src/families/nemotron/round_depth.zig` (114 lines) and its
//! four inline walks. The prior draft-landing rate is 0.75 per extra level;
//! a fixed depth keeps `most`, otherwise the best expected-kept-tokens per
//! millisecond level is chosen and re-chosen only after eight observations.

use crate::copy_lanes::Costs;
use crate::state::MAX_LEVELS;

const PRIOR: f64 = 0.75;

/// The GPU rounds' head depth (upstream round_depth.zig:5 Depth).
#[derive(Clone, Debug, PartialEq)]
pub struct Depth {
    pub levels: usize,
    pub most: usize,
    pub fixed: bool,
    /// ms at each level 1..=MAX_LEVELS (upstream's array defaults to 1).
    pub cost: [f64; MAX_LEVELS + 1],
    /// the last rounds' kept tokens at the current depth
    pub kept: [u32; 8],
    pub seen: usize,
    /// levels that landed no draft in a full observation window
    pub missed: [bool; MAX_LEVELS + 1],
}

impl Depth {
    /// Upstream: `round_depth.zig:16  pub fn init`.
    ///
    /// # Panics
    /// If the cost table is empty or its rows and widths differ in length
    /// (upstream's `std.debug.assert`).
    #[must_use]
    pub fn init(most: usize, fixed: bool, costs: Costs<'_>, head_ms: f64) -> Depth {
        let cap = most.clamp(1, MAX_LEVELS);
        let mut d = Depth {
            levels: cap,
            most: cap,
            fixed,
            cost: [1.0; MAX_LEVELS + 1],
            kept: [0; 8],
            seen: 0,
            missed: [false; MAX_LEVELS + 1],
        };
        assert!(!costs.rows.is_empty() && costs.widths.len() == costs.rows.len());
        let mut best = 1usize;
        let mut best_rate: f64 = 0.0;
        let mut expected: f64 = 1.0;
        let mut reach: f64 = 1.0;
        for (s, cost) in d.cost.iter_mut().enumerate().take(cap + 1).skip(1) {
            *cost = (costs.at(s + 1) + head_ms * s as f64).max(1e-6);
            reach *= PRIOR;
            expected += reach;
            let rate = expected / *cost;
            if rate > best_rate {
                best = s;
                best_rate = rate;
            }
        }
        if !fixed {
            d.levels = best;
        }
        d
    }

    /// A round's kept tokens (upstream `round_depth.zig:37 observe`).
    pub fn observe(&mut self, kept: u32) {
        let at = self.seen % self.kept.len();
        self.kept[at] = kept;
        self.seen += 1;
    }

    /// The next round's depth (upstream `round_depth.zig:42 next`).
    #[allow(clippy::should_implement_trait)] // upstream's name
    pub fn next(&mut self) -> usize {
        if self.fixed || self.seen < self.kept.len() || self.most <= 1 {
            return self.levels;
        }
        let cur = self.levels;
        let mut best = 1usize;
        let mut best_rate: f64 = 0.0;
        let mut cur_all: f64 = 0.0;
        for s in 1..=cur {
            let mut all: u32 = 0;
            let mut landed = false;
            for &k in &self.kept {
                all += k.min((s + 1) as u32);
                landed = landed || k > s as u32;
            }
            self.missed[s] = !landed;
            let tokens = f64::from(all);
            if s == cur {
                cur_all = tokens;
            }
            let rate = tokens / self.cost[s];
            if rate >= best_rate {
                best = s;
                best_rate = rate;
            }
        }
        if best == cur && cur < self.most && !self.missed[cur + 1] {
            let mut long: u32 = 0;
            for &k in &self.kept {
                long += u32::from(k >= (cur + 1) as u32);
            }
            let p = f64::from(long) / self.kept.len() as f64;
            let extra = f64::from(long) * p;
            if (cur_all + extra) / self.cost[cur + 1] > best_rate {
                best = cur + 1;
            }
        }
        if best != cur {
            self.levels = best;
            self.seen = 0;
        }
        self.levels
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const WIDTHS: [usize; 9] = [1, 2, 3, 4, 5, 6, 7, 8, 9];
    const STEEP_MS: [f64; 9] = [
        19.16, 26.54, 35.00, 42.09, 50.85, 57.40, 66.36, 74.43, 83.78,
    ];
    const FLAT_MS: [f64; 9] = [5.0, 5.4, 5.8, 6.2, 6.6, 7.0, 7.4, 7.8, 8.3];

    fn costs<'a>(rows: &'a [f64], widths: &'a [usize]) -> Costs<'a> {
        Costs { rows, widths }
    }

    /// Mirrors `round_depth.zig:81`: a steep per-row window table starts at
    /// 1 level and steps up only when windows saturate.
    #[test]
    fn a_steep_per_row_window_table_starts_at_1_level_and_steps_up_only_when_windows_saturate() {
        let costs = costs(&STEEP_MS, &WIDTHS);
        let mut d = Depth::init(8, false, costs, 1.47);
        assert_eq!(1, d.levels);
        for k in [2u32, 2, 1, 2, 2, 2, 1, 2] {
            d.observe(k);
        }
        assert_eq!(1, d.next());
        for _ in 0..8 {
            d.observe(2);
        }
        assert_eq!(2, d.next());
        for _ in 0..8 {
            d.observe(2);
        }
        assert_eq!(1, d.next());
    }

    /// Mirrors `round_depth.zig:95`: a flat tile window table starts at 4
    /// levels, steps up on full windows, and drops back when deep levels miss.
    #[test]
    fn a_flat_tile_window_table_starts_at_4_levels_steps_up_and_drops_back() {
        let costs = costs(&FLAT_MS, &WIDTHS);
        let mut d = Depth::init(8, false, costs, 0.45);
        assert_eq!(4, d.levels);
        for _ in 0..8 {
            d.observe(5);
        }
        assert_eq!(5, d.next());
        for _ in 0..8 {
            d.observe(4);
        }
        assert!(d.next() <= 4);
        let fixed = Depth::init(8, true, costs, 1.47);
        assert_eq!(8, fixed.levels);
    }

    /// Mirrors `round_depth.zig:109`: a draft level that never lands is not
    /// repeatedly explored over 160 rounds.
    #[test]
    fn a_draft_level_that_never_lands_is_not_repeatedly_explored_over_160_rounds() {
        let costs = costs(&STEEP_MS, &WIDTHS);
        let mut d = Depth::init(8, false, costs, 1.47);
        let mut wasted = 0usize;
        for _ in 0..160 {
            let levels = d.next();
            if levels > 1 {
                wasted += 1;
            }
            d.observe(2);
        }
        assert_eq!(8, wasted);
    }

    /// Mirrors `round_depth.zig:122`: productive deeper levels remain
    /// available after an earlier shorter window.
    #[test]
    fn productive_deeper_levels_remain_available_after_an_earlier_shorter_window() {
        let costs = costs(&STEEP_MS, &WIDTHS);
        let mut d = Depth::init(8, false, costs, 1.47);
        for _ in 0..48 {
            let levels = d.next();
            d.observe((levels + 1) as u32);
        }
        assert!(d.next() > 2);
    }
}
