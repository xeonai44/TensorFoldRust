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

    // Mirrors `zig/src/core/lanes/shared_price_test.zig` (12 walks): the
    // independent plain option through the Prices/Rule units and the real
    // lanes Engine over the fake target, plus exact token preservation.
    mod engine_walks {
        use super::*;
        use crate::allocate::{allocate_drafts, Cost, HeadCost};
        use crate::backend::{Clock, Mark};
        use crate::config::{Config, Model};
        use crate::depth::{Constants, Rule};
        use crate::engine::Engine;
        use crate::fake::Fake;
        use crate::stream::{Spec, Stream};
        use crate::table::Table;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;
        use tensorfold_engine::Sampling;

        /// A clock reading the fake's last verify rows through the verify
        /// hook's shared counter (the safe stand-in for upstream's raw
        /// `target` pointer).
        struct RowClock {
            rows: Arc<AtomicUsize>,
            row_ms: f64,
        }

        impl Clock for RowClock {
            fn start(&mut self) {}
            fn elapsed_ms(&mut self, _mark: Mark) -> f64 {
                let rows = self.rows.load(Ordering::Acquire);
                12.0 + self.row_ms * rows.saturating_sub(2) as f64
            }
        }

        /// The fake target with its last-rows count mirrored to the clock.
        fn fake_with_rows(head_accepts: usize) -> (Fake, Arc<AtomicUsize>) {
            let rows = Arc::new(AtomicUsize::new(0));
            let r = Arc::clone(&rows);
            let mut target = Fake::new();
            target.head_accepts = Some(head_accepts);
            target.verify_windows_hook = Some(Box::new(move |windows| {
                let n: usize = windows.iter().map(|w| w.rows()).sum();
                r.store(n, Ordering::Release);
            }));
            (target, rows)
        }

        fn run(sampled: bool, row_ms: f64, plain_only: bool) -> (Vec<u32>, Vec<u32>) {
            let costs = [Cost { width: 1, ms: 10.0 }, Cost { width: 4, ms: 10.0 }];
            let cfg = Config::new(
                &Model {
                    exact_width: 4,
                    mtp: true,
                    speculate: true,
                    speculate_early: false,
                    drafts: 1,
                    draft_prior: &[0.8],
                    window_costs: &costs,
                    plain_guard: true,
                    hidden_rows: true,
                    ..Model::default()
                },
                4,
                3,
            )
            .unwrap();
            let (mut target, rows) = fake_with_rows(1);
            let mut clock = RowClock {
                rows: Arc::clone(&rows),
                row_ms,
            };
            let mut e = Engine::init(&cfg, &mut target, &mut clock);
            let sampling = sampling_opt(sampled);
            let spec = |i: usize| Spec {
                id: if i == 0 { "price-a" } else { "price-b" },
                prompt: &[1, 2, 3],
                max_new: 800,
                eos: &[],
                drafts: !plain_only,
                sampling,
                ..Spec::new("p", &[1, 2, 3], 800)
            };
            let mut streams: Vec<Box<Stream>> =
                vec![Box::new(Stream::init(spec(0))), Box::new(Stream::init(spec(1)))];
            for s in &mut streams {
                unsafe { e.add_stream(&mut **s) }.unwrap();
            }
            let mut previous_probe: usize = 0;
            let mut probes: usize = 0;
            let mut drafted_before: usize = 0;
            let mut drafted_after: usize = 0;
            // at 9 ms a row the first drafted round, 2, takes 3x the table, so
            // trials follow; at 0.5 ms they stay at 64, 128
            let over = row_ms > 5.0;
            let warm: usize = if over { 3 } else { 64 };
            let kept: usize = if over { 4 } else { 128 };
            let mut round: usize = 0;
            while e.active_count() > 0 {
                round += 1;
                let due = if !plain_only {
                    e.rule.shared_price.due(2, sampled)
                } else {
                    false
                };
                e.step().unwrap();
                if plain_only {
                    continue;
                }
                let last_rows = rows.load(Ordering::Acquire);
                if due && last_rows == 2 {
                    if round > kept {
                        assert!(round - previous_probe >= 64);
                    }
                    previous_probe = round;
                    probes += 1;
                }
                if round < warm {
                    drafted_before += usize::from(last_rows > 2);
                }
                if round > kept + 1 && e.active_count() == 2 {
                    drafted_after += usize::from(last_rows > 2);
                }
                // the first trial is the count's warm-up: the second one sets
                // the plain price
                if round == warm {
                    assert!(e.rule.shared_price(2, sampled).is_none());
                }
                if round == kept {
                    let p = e.rule.shared_price(2, sampled).expect("the plain price");
                    assert!((p.plain - 2.0).abs() < 1e-9);
                    assert!((p.row - row_ms).abs() < 1e-9);
                }
                if over && round == kept + 1 {
                    assert_eq!(2, last_rows);
                }
            }
            if !plain_only {
                // rounds before the warm-up draft on the load-time table
                if over {
                    assert_eq!(1, drafted_before);
                } else {
                    assert!(drafted_before > 32);
                }
                // plain wins; a drafted point that goes `stale` stops pricing
                // rows, so drafting is re-probed once a window
                if row_ms > 5.0 {
                    assert!(drafted_after >= 1 && drafted_after <= round / STALE as usize);
                } else {
                    assert!(drafted_after > 200);
                    assert!(probes >= 2 && probes <= round.div_ceil(64));
                }
            }
            let out: Vec<Vec<u32>> = streams
                .iter()
                .map(|s| {
                    assert_eq!(800, s.emitted().len());
                    s.emitted().to_vec()
                })
                .collect();
            (out[0].clone(), out[1].clone())
        }

        fn sampling_opt(sampled: bool) -> Option<Sampling> {
            sampled.then(|| Sampling {
                seed: 19,
                temperature: 0.7,
                ..Sampling::default()
            })
        }

        /// Upstream `shared_price_test.zig:89`.
        #[test]
        fn shared_prices_cheaper_plain_wins_after_its_first_warm_measurement_and_target_tokens_stay_exact() {
            for sampled in [false, true] {
                let oracle = run(sampled, 9.0, true);
                let got = run(sampled, 9.0, false);
                assert_eq!(oracle, got);
            }
        }

        /// Upstream `shared_price_test.zig:97`.
        #[test]
        fn shared_prices_profitable_drafts_keep_winning_with_bounded_plain_calibration_and_exact_tokens() {
            for sampled in [false, true] {
                let oracle = run(sampled, 0.5, true);
                let got = run(sampled, 0.5, false);
                assert_eq!(oracle, got);
            }
        }

        /// Upstream `shared_price_test.zig:105`.
        #[test]
        fn shared_prices_missing_and_stale_trials_obey_exact_independent_count_and_mode_clocks() {
            let mut p = Prices::new();
            for round in 1..641 {
                let due = p.due(4, true);
                // the warm-up at 64 leaves the price missing, so the next trial
                // comes `every` rounds on
                assert_eq!(
                    round == 64 || round == 128 || round == 384 || round == 640,
                    due
                );
                assert!(!p.due(4, false));
                assert!(!p.due(2, true));
                // Rechecking without completing a round cannot spend another
                // calibration or age another mode.
                assert_eq!(due, p.due(4, true));
                p.observe(
                    4,
                    if due { 4 } else { 8 },
                    if due { 2.0 } else { 6.0 },
                    true,
                    due,
                    due,
                );
            }
            // A completed calibration that failed to measure a plain width
            // still respects the 64-round spacing.
            let mut q = Prices::new();
            for round in 1..193 {
                let due = q.due(2, false);
                assert_eq!(round % 64 == 0, due);
                q.observe(2, 4, 12.0, false, false, due);
            }
        }

        /// Upstream `shared_price_test.zig:128`.
        #[test]
        fn shared_prices_an_unpriced_count_whose_rounds_stay_under_twice_the_table_keeps_mains_trial_rounds() {
            let mut p = Prices::new();
            for round in 1..129 {
                let due = p.due(4, false);
                assert_eq!(round == 64 || round == 128, due);
                // a drafted round at 1.9 times its load-time forward
                if !due {
                    p.observe_table(4, false, 1.9 * 20.0, 20.0);
                }
                p.observe(4, if due { 4 } else { 8 }, if due { 2.0 } else { 6.0 }, false, due, due);
            }
        }

        /// Upstream `shared_price_test.zig:140`.
        #[test]
        fn shared_prices_an_unpriced_count_whose_round_takes_twice_the_table_takes_its_warmup_and_kept_trial_next() {
            let mut p = Prices::new();
            let mut trials: Vec<u64> = Vec::new();
            for round in 1..400 {
                let due = p.due(4, false);
                if due {
                    trials.push(round);
                }
                if !due {
                    p.observe_table(4, false, 2.0 * 20.0, 20.0);
                }
                p.observe(4, if due { 4 } else { 8 }, if due { 2.0 } else { 6.0 }, false, due, due);
                // the warm-up leaves the price missing; the trial after it sets it
                if round == 2 {
                    assert!(p.price(4, false, 0.0).is_none());
                }
                if round == 3 {
                    assert_eq!(2.0, p.price(4, false, 0.0).expect("a price").plain);
                }
                // another count and the other mode keep their own clocks
                assert!(!p.due(2, false));
                assert!(!p.due(4, true));
            }
            // a measured price's next trial waits until it is `stale`, as on main
            assert_eq!(trials, vec![2u64, 3, 259]);
        }

        /// Upstream `shared_price_test.zig:164`.
        #[test]
        fn shared_prices_an_early_trial_that_never_completes_leaves_the_count_on_mains_spacing() {
            let mut p = Prices::new();
            p.observe_table(4, false, 50.0, 20.0);
            p.observe(4, 8, 6.0, false, false, false);
            assert!(p.due(4, false));
            // the trial is selected, and its round never completes
            p.probed(4, false);
            for round in 2..67 {
                assert_eq!(round == 66, p.due(4, false));
                p.observe(4, 8, 6.0, false, false, false);
            }
        }

        /// Upstream `shared_price_test.zig:178`.
        #[test]
        fn shared_prices_drafted_work_at_plain_width_cannot_update_the_intercept_two_point_fit_separates_rows() {
            let mut p = Prices::new();
            p.observe(4, 4, 50.0, false, false, false);
            assert!(p.price(4, false, 0.0).is_none());
            p.observe(4, 4, 2.0, false, true, false);
            p.observe(4, 8, 10.0, false, false, false);
            let v = p.price(4, false, 99.0).unwrap();
            assert_eq!(2.0, v.plain);
            assert_eq!(2.0, v.fixed);
            assert_eq!(2.0, v.row);
            assert!(p.price(4, true, 0.0).is_none());
            assert!(p.price(2, false, 0.0).is_none());
        }

        /// Upstream `shared_price_test.zig:193`.
        #[test]
        fn shared_prices_a_drafted_point_with_no_drafted_round_for_stale_rounds_stops_pricing_rows() {
            let mut p = Prices::new();
            p.observe(4, 4, 2.0, false, true, false);
            p.observe(4, 8, 10.0, false, false, false);
            assert_eq!(2.0, p.price(4, false, 99.0).unwrap().row);
            for _ in 0..(STALE - 1) {
                p.observe(4, 4, 2.0, false, true, false);
            }
            assert_eq!(2.0, p.price(4, false, 99.0).unwrap().row);
            p.observe(4, 4, 2.0, false, true, false);
            let v = p.price(4, false, 99.0).unwrap();
            assert_eq!(99.0, v.row);
            assert_eq!(2.0, v.plain);
            assert_eq!(2.0, v.fixed);
        }

        /// Upstream `shared_price_test.zig:208`.
        #[test]
        fn shared_prices_a_drafted_round_after_a_stale_point_replaces_it_instead_of_blending_onto_it() {
            let mut p = Prices::new();
            p.observe(4, 4, 2.0, false, true, false);
            p.observe(4, 8, 10.0, false, false, false);
            for _ in 0..STALE {
                p.observe(4, 4, 2.0, false, true, false);
            }
            p.observe(4, 8, 6.0, false, false, false);
            assert_eq!(1.0, p.price(4, false, 99.0).unwrap().row);
            p.observe(4, 8, 10.0, false, false, false);
            assert!((1.2 - p.price(4, false, 99.0).unwrap().row).abs() < 1e-12);
        }

        fn rule_with(table: &Table, prior: &[f64], mtp_step_ms: f64, batch_rows: u32) -> Rule {
            Rule::new(
                Constants::default(),
                prior,
                1,
                table,
                table,
                mtp_step_ms,
                true,
                false,
                batch_rows,
            )
        }

        /// Upstream `shared_price_test.zig:220`.
        #[test]
        fn shared_prices_the_round_observer_subtracts_modeled_heads_before_fitting_rows() {
            let mut table = Table::new();
            for n in 1..9 {
                table.put(n, 10.0);
            }
            let mut r = rule_with(&table, &[0.8], 3.0, 8);
            r.observe_shared(4, 4, 12.0, false, 0.0, true, false).unwrap();
            r.observe_shared(4, 8, 32.0, false, 12.0, false, false).unwrap();
            assert_eq!(2.0, r.shared_price(4, false).unwrap().row);
            r.observe_shared(4, 4, 100.0, false, 12.0, false, false).unwrap();
            assert_eq!(2.0, r.shared_price(4, false).unwrap().plain);
        }

        /// Upstream `shared_price_test.zig:233`.
        #[test]
        fn shared_prices_an_unmeasured_plain_option_keeps_mains_winning_drafted_width() {
            let mut table = Table::new();
            for n in 1..13 {
                table.put(n, 10.0 + 2.0 * n as f64);
            }
            let mut r = rule_with(&table, &[0.2], 0.0, 12);
            r.observe_shared(4, 8, table.get(8).unwrap() + 50.0, false, 0.0, false, false)
                .unwrap();
            let old = r.overhead_ms(4, false);
            let paired = r.shared_price(4, false);
            let probs: [&[f64]; 4] = [&[0.2], &[0.2], &[0.2], &[0.2]];
            let counts = allocate_drafts(
                &[1, 1, 1, 1],
                &probs,
                &table,
                if let Some(p) = paired { p.fixed } else { old },
                12,
                HeadCost {
                    plain_ms: paired.map(|p| p.plain),
                    ..HeadCost::default()
                },
            );
            assert_eq!(counts, vec![1, 1, 1, 1]);
            r.observe_shared(4, 4, table.get(4).unwrap() + 2.0, false, 0.0, true, false)
                .unwrap();
            let p = r.shared_price(4, false).unwrap();
            let measured = allocate_drafts(
                &[1, 1, 1, 1],
                &probs,
                &table,
                p.fixed,
                12,
                HeadCost {
                    plain_ms: Some(p.plain),
                    row_ms: p.row,
                    ..HeadCost::default()
                },
            );
            assert_eq!(measured, vec![0, 0, 0, 0]);
        }

        /// Upstream `shared_price_test.zig:253`.
        #[test]
        fn shared_prices_only_measured_plain_timing_excludes_a_preceding_deferred_draft() {
            struct ClockAtDraft {
                drafts: Arc<AtomicUsize>,
                at: Arc<AtomicUsize>,
                now: usize,
            }
            impl Clock for ClockAtDraft {
                fn start(&mut self) {
                    self.now = self.drafts.load(Ordering::Acquire);
                    self.at.store(self.now, Ordering::Release);
                }
                fn elapsed_ms(&mut self, _mark: Mark) -> f64 {
                    20.0 + 5.0 * (self.drafts.load(Ordering::Acquire) - self.now) as f64
                }
            }
            for independent in [false, true] {
                for measured in [false, true] {
                    let costs = [
                        Cost { width: 1, ms: 10.0 },
                        Cost { width: 8, ms: 10.0 },
                    ];
                    let cfg = Config::new(
                        &Model {
                            exact_width: 8,
                            mtp: true,
                            speculate: true,
                            speculate_early: false,
                            drafts: 1,
                            window_costs: &costs,
                            plain_guard: independent,
                            hidden_rows: true,
                            ..Model::default()
                        },
                        8,
                        7,
                    )
                    .unwrap();
                    let drafts = Arc::new(AtomicUsize::new(0));
                    let d = Arc::clone(&drafts);
                    let mut target = Fake::new();
                    target.head_accepts = Some(1);
                    target.defer_lone_draft = true;
                    target.draft_hook = Some(Box::new(move |_req| {
                        d.fetch_add(1, Ordering::AcqRel);
                        Ok(())
                    }));
                    let at = Arc::new(AtomicUsize::new(0));
                    let mut clock = ClockAtDraft {
                        drafts: Arc::clone(&drafts),
                        at: Arc::clone(&at),
                        now: 0,
                    };
                    let mut e = Engine::init(&cfg, &mut target, &mut clock);
                    if independent && measured {
                        e.rule
                            .observe_shared(2, 2, 12.0, false, 0.0, true, false)
                            .unwrap();
                    }
                    let mut streams: Vec<Box<Stream>> = (0..2)
                        .map(|i| {
                            Box::new(Stream::init(Spec {
                                id: if i == 0 { "timing-a" } else { "timing-b" },
                                prompt: &[1, 2, 3],
                                max_new: 40,
                                ..Spec::new("p", &[1, 2, 3], 40)
                            }))
                        })
                        .collect();
                    for (i, s) in streams.iter_mut().enumerate() {
                        unsafe { e.add_stream(&mut **s) }.unwrap();
                        if i == 0 {
                            e.step().unwrap();
                        }
                    }
                    assert!(e.late.has_request());
                    e.step().unwrap();
                    assert_eq!(
                        drafts.load(Ordering::Acquire)
                            - if independent && measured { 2 } else { 3 },
                        at.load(Ordering::Acquire)
                    );
                    assert_eq!(
                        0,
                        e.rule.shared_price.buckets_len() - usize::from(independent)
                    );
                }
            }
        }
    }
}
