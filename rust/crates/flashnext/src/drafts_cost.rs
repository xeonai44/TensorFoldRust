//! Draft depth by cost without tensor units (0.6.5's DraftDepth for one
//! stream): the most expected tokens a millisecond.
//!
//! Port of `zig/src/families/flashnext/drafts_cost.zig` (193 lines).

/// Drafts a round at most: windows up to 16 rows (drafts_cost.zig:5).
const TOP: usize = 15;

/// Per-depth landing rates and measured round times
/// (drafts_cost.zig:8 CostDepth).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CostDepth {
    /// Head rounds take at most this many drafts.
    pub most: usize,
    pub p: [f64; TOP],
    /// A round's milliseconds by drafts (0: not measured yet).
    pub ms: [f64; TOP + 1],
    pub rounds: usize,
}

impl Default for CostDepth {
    fn default() -> Self {
        CostDepth {
            most: 3,
            p: [
                0.85, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5,
            ],
            ms: [0.0; TOP + 1],
            rounds: 0,
        }
    }
}

impl CostDepth {
    /// The newest round's weight in a depth's landing rate
    /// (drafts_cost.zig:14).
    const RATE: f64 = 0.15;
    /// A measured round's weight in its depth's time.
    const COST_RATE: f64 = 0.2;
    /// Rounds between probes one deeper (and, halfway, one shallower).
    const PROBE_EVERY: usize = 8;

    /// A head round offered `drafts` and kept `landed`: draft j moves toward
    /// whether it was kept, while 1..j-1 were (drafts_cost.zig:19 observe).
    pub fn observe(&mut self, drafts: usize, landed: usize) {
        for (j, p) in self.p.iter_mut().take(drafts.min(TOP)).enumerate() {
            if landed < j {
                break;
            }
            let kept: f64 = if landed > j { 1.0 } else { 0.0 };
            *p += Self::RATE * (kept - *p);
        }
    }

    /// A round of `drafts` drafts took `ms` milliseconds (drafts_cost.zig:28
    /// time).
    pub fn time(&mut self, drafts: usize, ms: f64) {
        if drafts > TOP || ms.is_nan() || ms <= 0.0 {
            return;
        }
        let before = self.ms[drafts];
        self.ms[drafts] = if before == 0.0 {
            ms
        } else {
            before + Self::COST_RATE * (ms - before)
        };
    }

    /// A round's time at `drafts`: measured, interpolated, else past the
    /// widest along its two widest widths' slope (drafts_cost.zig:35 cost).
    pub fn cost(&self, drafts: usize) -> Option<f64> {
        if self.ms[drafts] > 0.0 {
            return Some(self.ms[drafts]);
        }
        let mut below: Option<usize> = None;
        let mut next_below: Option<usize> = None;
        let mut above: Option<usize> = None;
        for (d, ms) in self.ms.iter().enumerate() {
            if *ms > 0.0 {
                if d < drafts {
                    next_below = below;
                    below = Some(d);
                } else if above.is_none() {
                    above = Some(d);
                }
            }
        }
        let Some(hi) = above else {
            let w = below?;
            let past = (drafts - w) as f64;
            if let Some(l) = next_below {
                if self.ms[w] > self.ms[l] {
                    return Some(self.ms[w] + past * (self.ms[w] - self.ms[l]) / (w - l) as f64);
                }
            }
            // one width: a row's share
            return Some(self.ms[w] * (drafts + 1) as f64 / (w + 1) as f64);
        };
        let Some(lo) = below else {
            return Some(self.ms[hi]);
        };
        let f = (drafts - lo) as f64 / (hi - lo) as f64;
        Some(self.ms[lo] + (self.ms[hi] - self.ms[lo]) * f)
    }

    /// The drafts with the most expected tokens a ms, landing as `chance(j)`
    /// for draft j, from 1 up to `most` (drafts_cost.zig:58 best).
    fn best(&self, most: usize, chance: impl Fn(usize) -> f64) -> usize {
        let mut top_d = most;
        let mut pick_rate: f64 = -1.0;
        let mut expected: f64 = 1.0;
        let mut run: f64 = 1.0;
        for d in 1..most + 1 {
            let Some(c) = self.cost(d) else {
                return most;
            };
            run *= chance(d - 1);
            expected += run;
            if expected / c > pick_rate {
                top_d = d;
                pick_rate = expected / c;
            }
        }
        top_d
    }

    /// The next head round's drafts: unmeasured depths first, then the best,
    /// now and then one deeper or shallower (drafts_cost.zig:84 pick).
    pub fn pick(&mut self) -> usize {
        self.rounds += 1;
        let mut d = self.most;
        while d >= 1 {
            if self.ms[d] == 0.0 {
                return d;
            }
            d -= 1;
        }
        let b = self.best(self.most, |j| self.p[j]);
        if b < self.most && self.rounds % Self::PROBE_EVERY == 0 {
            return b + 1;
        }
        if b > 1 && self.rounds % Self::PROBE_EVERY == Self::PROBE_EVERY / 2 {
            return b - 1;
        }
        b
    }

    /// A copied window's drafts: copies land as `q` each; the widest window
    /// until any round has a time (drafts_cost.zig:95 copyDrafts).
    pub fn copy_drafts(&self, q: f64) -> usize {
        let q = q.min(0.99);
        self.best(TOP, |_| q)
    }
}

/// On SSD, compare whole replies so a change of depth starts with a fully
/// initialized MTP history (drafts_cost.zig:145 SsdDepth).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SsdDepth {
    pub cost: [f64; Self::DEPTHS.len()],
    pub replies: usize,
}

impl SsdDepth {
    const DEPTHS: [Option<usize>; 3] = [Some(0), Some(1), None];

    /// The next depth: an unmeasured one first, else the least time a token,
    /// probing around it every sixteen replies (drafts_cost.zig:150 pick).
    pub fn pick(&self) -> usize {
        for (i, c) in self.cost.iter().enumerate() {
            if *c == 0.0 {
                return i;
            }
        }
        let mut best = 0usize;
        for (i, c) in self.cost.iter().enumerate() {
            if *c < self.cost[best] {
                best = i;
            }
        }
        if self.replies % 16 == 0 {
            (best + 1 + (self.replies / 16) % 2) % Self::DEPTHS.len()
        } else {
            best
        }
    }

    pub fn depth(i: usize) -> Option<usize> {
        Self::DEPTHS[i]
    }

    /// One reply's ticks over its emitted tokens (drafts_cost.zig:160
    /// observe).
    ///
    /// # Panics
    /// No emitted token.
    pub fn observe(&mut self, i: usize, ticks: u64, emitted: usize) {
        assert!(emitted > 0, "a reply emits at least one token");
        let cost = ticks as f64 / emitted as f64;
        self.cost[i] = if self.cost[i] == 0.0 {
            cost
        } else {
            (self.cost[i] + cost) / 2.0
        };
        self.replies += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's first walk (drafts_cost.zig:100): unmeasured depths first,
    /// then the most expected tokens a ms.
    #[test]
    fn unmeasured_depths_come_first_then_the_best() {
        let mut c = CostDepth::default();
        assert_eq!(c.pick(), 3);
        c.time(3, 30.0);
        assert_eq!(c.pick(), 2);
        c.time(2, 20.0);
        assert_eq!(c.pick(), 1);
        // every draft as dear as a row: one draft wins
        c.time(1, 10.0);
        c.rounds = 0;
        assert_eq!(c.pick(), 1);
        for d in 1..4 {
            c.time(d, 20.0);
        }
        for (d, ms) in c.ms.iter_mut().enumerate().take(4).skip(1) {
            *ms = 20.0 + d as f64;
        }
        c.rounds = 1;
        assert_eq!(c.pick(), 3);
    }

    /// Upstream's second walk (drafts_cost.zig:116): past the widest measured
    /// width a round costs its slope a row.
    #[test]
    fn past_the_widest_width_the_slope_prices_a_row() {
        let mut c = CostDepth::default();
        c.time(1, 11.9);
        c.time(2, 14.3);
        c.time(3, 17.2);
        assert!((c.cost(15).unwrap() - (17.2 + 12.0 * 2.9)).abs() < 1e-9);
        let wide = c.copy_drafts(0.97);
        assert!((8..=12).contains(&wide));
        assert!(c.copy_drafts(0.6) <= 3);
    }

    /// Upstream's third walk (drafts_cost.zig:127): landing rates move toward
    /// kept drafts; costs extend past the widest by rows.
    #[test]
    fn landing_rates_move_and_costs_extend() {
        let mut c = CostDepth::default();
        c.observe(3, 1);
        assert!(c.p[0] > 0.85 && c.p[1] < 0.75 && c.p[2] == 0.7);
        assert_eq!(c.cost(2), None);
        c.time(3, 40.0);
        assert_eq!(c.cost(1), Some(40.0));
        assert_eq!(c.cost(15), Some(160.0));
        c.time(1, 20.0);
        assert_eq!(c.cost(2), Some(30.0));
        assert_eq!(c.copy_drafts(0.99), 1);
        c.ms[3] = 24.0;
        c.time(15, 60.0);
        assert_eq!(c.copy_drafts(0.99), 15);
        assert_eq!(c.copy_drafts(0.6), 3);
    }

    /// Upstream's fourth walk (drafts_cost.zig:168): the SSD selector
    /// explores depths and prefers the least time a token.
    #[test]
    fn the_ssd_selector_explores_and_prefers_the_cheapest() {
        let mut s = SsdDepth::default();
        for (i, ticks) in [100u64, 300, 200].into_iter().enumerate() {
            assert_eq!(s.pick(), i);
            s.observe(i, ticks, 10);
        }
        assert_eq!(s.pick(), 0);
    }

    /// Upstream's fifth walk (drafts_cost.zig:177): short replies still
    /// explore every depth.
    #[test]
    fn short_replies_still_explore() {
        let mut s = SsdDepth::default();
        for (i, ticks) in [100u64, 300, 200].into_iter().enumerate() {
            assert_eq!(s.pick(), i);
            s.observe(i, ticks, 2);
        }
        assert_eq!(s.pick(), 0);
    }

    /// Upstream's sixth walk (drafts_cost.zig:186): replies ending after the
    /// prompt's first token count.
    #[test]
    fn replies_after_the_first_token_count() {
        let mut s = SsdDepth::default();
        for (i, ticks) in [100u64, 300, 200].into_iter().enumerate() {
            assert_eq!(s.pick(), i);
            s.observe(i, ticks, 1);
        }
        assert_eq!(s.pick(), 0);
        assert_eq!(SsdDepth::depth(2), None);
    }
}
