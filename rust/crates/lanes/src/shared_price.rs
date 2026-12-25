//! Exact-count, exact-mode shared prices: an independent plain option
//! alongside the existing drafted curve.
//!
//! Port of `zig/src/core/lanes/shared_price.zig` (127 lines). The allocator is
//! gone (the buckets own their storage).

/// Rounds between trials of a missing or stale plain price.
pub const EVERY: u64 = 64;
/// A plain or drafted point not refreshed for this many rounds is stale.
pub const STALE: u64 = 256;
/// An unpriced round this many times its load-time forward runs on the table's
/// prices well past the clock.
pub const OVER_TABLE: f64 = 2.0;

/// One measured point: ms past the table, the rows it covered, its head
/// steps, and the round it was taken at.
///
/// Upstream: `shared_price.zig:8  const Point`.
#[derive(Clone, Copy, Default)]
struct Point {
    residual: f64,
    rows: f64,
    head: f64,
    at: u64,
}

/// The measurements at one stream count and sampling mode.
///
/// Upstream: `shared_price.zig:9  const Bucket`.
#[derive(Clone)]
struct Bucket {
    streams: usize,
    sampled: bool,
    rounds: u64,
    last_probe: u64,
    /// Completed all-plain trials, the first of them a warm-up.
    trials: u64,
    plain: Option<Point>,
    draft: Option<Point>,
    /// A round with no plain price took `OVER_TABLE` times its load-time
    /// forward.
    over: bool,
}

impl Bucket {
    fn new(streams: usize, sampled: bool) -> Bucket {
        Bucket {
            streams,
            sampled,
            rounds: 0,
            last_probe: 0,
            trials: 0,
            plain: None,
            draft: None,
            over: false,
        }
    }
}

/// A shared round's price: the plain option, the fixed and head costs, and
/// the learned row cost.
///
/// Upstream: `shared_price.zig:19  pub const Price`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Price {
    pub plain: f64,
    pub fixed: f64,
    pub row: f64,
    pub head: f64,
}

/// The measured prices, a bucket a stream count and sampling mode.
///
/// Upstream: `shared_price.zig:21  pub const Prices`.
#[derive(Default)]
pub struct Prices {
    buckets: Vec<Bucket>,
}

impl Prices {
    /// An empty price record.
    pub fn new() -> Prices {
        Prices {
            buckets: Vec::new(),
        }
    }

    fn find(&self, streams: usize, sampled: bool) -> Option<usize> {
        self.buckets
            .iter()
            .position(|b| b.streams == streams && b.sampled == sampled)
    }

    fn get(&mut self, streams: usize, sampled: bool) -> &mut Bucket {
        let at = match self.find(streams, sampled) {
            Some(i) => i,
            None => {
                self.buckets.push(Bucket::new(streams, sampled));
                self.buckets.len() - 1
            }
        };
        &mut self.buckets[at]
    }

    /// The number of measured stream-count/sampling buckets (test reads).
    pub fn buckets_len(&self) -> usize {
        self.buckets.len()
    }

    /// A missing or stale plain price earns a trial 64 rounds apart; a marked
    /// count takes its first two in a row.
    ///
    /// Upstream: `shared_price.zig:40  pub fn due`.
    pub fn due(&mut self, streams: usize, sampled: bool) -> bool {
        let b = self.get(streams, sampled);
        let next = b.rounds.saturating_add(1);
        let old = match b.plain {
            Some(v) => next.saturating_sub(v.at) >= STALE,
            None => true,
        };
        // the kept trial must follow a completed warm-up: a selected trial
        // that never completed waits `EVERY`
        let early = b.plain.is_none()
            && b.over
            && (b.last_probe == 0 || (b.trials == 1 && b.last_probe == b.rounds));
        old && (early || next.saturating_sub(b.last_probe) >= EVERY)
    }

    /// A round of a count with no plain price that takes `OVER_TABLE` times
    /// its load-time forward marks the count.
    ///
    /// Upstream: `shared_price.zig:50  pub fn observeTable`.
    pub fn observe_table(&mut self, streams: usize, sampled: bool, ms: f64, forward: f64) {
        let b = self.get(streams, sampled);
        if b.plain.is_none() && ms >= OVER_TABLE * forward {
            b.over = true;
        }
    }

    /// Spend the trial's spacing when it is selected, even if its forward
    /// width cannot be measured.
    ///
    /// Upstream: `shared_price.zig:56  pub fn probed`.
    pub fn probed(&mut self, streams: usize, sampled: bool) {
        let b = self.get(streams, sampled);
        b.last_probe = b.rounds.saturating_add(1);
    }

    /// No drafting round moves the plain point; a count's first plain trial is
    /// a warm-up, each later one replaces it.
    ///
    /// Upstream: `shared_price.zig:62  pub fn observe`.
    pub fn observe(
        &mut self,
        streams: usize,
        rows: u64,
        residual: f64,
        sampled: bool,
        plain: bool,
        calibration: bool,
    ) {
        self.observe_head(streams, rows, residual, 0.0, sampled, plain, calibration);
    }

    /// [`Prices::observe`] with the round's head steps.
    ///
    /// Upstream: `shared_price.zig:66  pub fn observeHead`.
    #[allow(clippy::too_many_arguments)]
    pub fn observe_head(
        &mut self,
        streams: usize,
        rows: u64,
        residual: f64,
        head: f64,
        sampled: bool,
        plain: bool,
        calibration: bool,
    ) {
        let b = self.get(streams, sampled);
        b.rounds = b.rounds.saturating_add(1);
        if calibration {
            b.last_probe = b.rounds;
        }
        let trial = calibration && plain && rows as usize == streams;
        if trial {
            b.trials = b.trials.saturating_add(1);
        }
        if !residual.is_finite() {
            return;
        }
        let point = Point {
            residual,
            rows: rows as f64,
            head,
            at: b.rounds,
        };
        if trial {
            if b.trials > 1 {
                b.plain = Some(point);
            }
        } else if plain && rows as usize == streams {
            blend(&mut b.plain, point);
        } else if rows as usize > streams {
            // A drafted point no drafted round refreshed for `STALE` rounds is
            // replaced, not blended onto.
            if let Some(v) = b.draft {
                if b.rounds.saturating_sub(v.at) >= STALE {
                    b.draft = None;
                }
            }
            blend(&mut b.draft, point);
        }
    }

    /// Until a plain round is measured, leave the existing allocator and its
    /// draft ranking in charge.
    ///
    /// Upstream: `shared_price.zig:88  pub fn blockPrice`.
    pub fn block_price(
        &self,
        streams: usize,
        sampled: bool,
        fixed: f64,
        head: f64,
        row: f64,
    ) -> Option<Price> {
        let b = &self.buckets[self.find(streams, sampled)?];
        let plain = b.plain?;
        let draft = b.draft;
        // A stale block observation cannot suppress the existing allocator's
        // next positive probe forever.
        if let Some(v) = draft {
            if b.rounds.saturating_sub(v.at) >= STALE {
                return None;
            }
        }
        Some(Price {
            plain: plain.residual,
            fixed: match draft {
                Some(v) => v.residual,
                None => fixed,
            },
            row,
            head: match draft {
                Some(v) => v.head,
                None => head,
            },
        })
    }

    /// Copy and chained-head models keep the measured row feedback, head steps
    /// priced apart, until it goes `STALE`.
    ///
    /// Upstream: `shared_price.zig:98  pub fn price`.
    pub fn price(&self, streams: usize, sampled: bool, row: f64) -> Option<Price> {
        let b = &self.buckets[self.find(streams, sampled)?];
        let plain = b.plain?;
        let mut out = Price {
            plain: plain.residual,
            fixed: plain.residual,
            row,
            head: 0.0,
        };
        if let Some(draft) = b.draft {
            if draft.rows > plain.rows && b.rounds.saturating_sub(draft.at) < STALE {
                out.row = ((draft.residual - plain.residual) / (draft.rows - plain.rows)).max(0.0);
            }
        }
        Some(out)
    }
}

/// Blend a point into its slot at a fifth.
///
/// Upstream: `shared_price.zig:109  fn blend`.
fn blend(to: &mut Option<Point>, v: Point) {
    match to {
        Some(old) => {
            old.residual += 0.2 * (v.residual - old.residual);
            old.rows += 0.2 * (v.rows - old.rows);
            old.head += 0.2 * (v.head - old.head);
            old.at = v.at;
        }
        None => *to = Some(v),
    }
}

/// Explicit confidence, custom family trim and forced tokens retain their own
/// policies. Upstream: `shared_price.zig:130  pub fn calibrate`.
pub fn calibrate(e: &mut crate::engine::Engine<'_>, plans: &[crate::windows::Plan<'_>]) -> bool {
    if !e.cfg.timed
        || !e.cfg.plain_guard
        || e.cfg.draft_confidence.is_some()
        || e.trim.is_some()
        || plans.len() < 2
        || e.cfg.shared_costs.is_empty()
    {
        return false;
    }
    for p in plans {
        // Safety: the plan's stream is live under the crate invariants.
        if p.kind == crate::windows::Kind::Forced || unsafe { (*p.stream).rounds } == 0 {
            return false;
        }
    }
    let sampled = crate::windows::any_sampled(plans);
    if !e.rule.shared_price.due(plans.len(), sampled) {
        return false;
    }
    e.rule.shared_price.probed(plans.len(), sampled);
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A count's first plain trial is a warm-up: nothing is priced until the
    /// second completes.
    #[test]
    fn the_first_plain_trial_is_a_warmup_and_the_second_prices_it() {
        let mut p = Prices::new();
        // no plain price yet: draft rounds alone, and a trial comes every 64
        // rounds, counted from the first
        for _ in 0..EVERY {
            p.observe_head(4, 6, 8.0, 0.0, false, false, false);
        }
        assert!(p.due(4, false));
        p.probed(4, false);
        p.observe_head(4, 4, 6.0, 0.0, false, true, true); // the warm-up trial
        assert_eq!(p.price(4, false, 0.0), None);
        assert!(!p.due(4, false)); // just probed
        p.observe_head(4, 4, 6.0, 0.0, false, true, true); // the second trial prices it
        let priced = p.price(4, false, 0.0).unwrap();
        assert_eq!(priced.plain, 6.0);
        assert_eq!(priced.fixed, 6.0);
        assert_eq!(priced.row, 1.0); // (8 - 6) / (6 - 4)
    }

    /// A drafted point prices rows apart from plain, and goes stale.
    #[test]
    fn a_drafted_point_prices_rows_and_goes_stale() {
        let mut p = Prices::new();
        for _ in 0..2 {
            p.observe_head(2, 2, 4.0, 0.0, false, true, true);
        }
        p.observe_head(2, 6, 10.0, 2.0, false, false, false);
        let priced = p.price(2, false, 0.0).unwrap();
        assert_eq!(priced.row, (10.0 - 4.0) / (6.0 - 2.0));
        for _ in 0..STALE + 1 {
            p.observe_head(2, 2, 4.0, 0.0, false, true, false);
        }
        assert_eq!(p.price(2, false, 0.0).unwrap().row, 0.0);
    }
}
