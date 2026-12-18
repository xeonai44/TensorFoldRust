//! What a shared round's rows cost past the cost table on this machine,
//! learned from the rounds it ran.
//!
//! Port of `zig/src/core/lanes/row_cost.zig` (450 lines). The allocator is
//! gone (each fit owns its widths). The four walks that price through
//! `depth.Rule` and `allocate` wait on that wiring; the other thirteen are
//! mirrored here.

const MOST_ROWS: usize = 64;
const RATE: f64 = 0.1; // weight of the newest round at a width
const ENOUGH: u32 = 4; // rounds at a width before it counts
const HEAVIEST: u32 = 16; // a width's rounds past this weigh no more in the fit
const LEAST_WIDTHS: u32 = 3; // counted widths: two always fit a line, so noise could read as a slope
const LEAST_SPAN: usize = 4; // rows between the narrowest and widest counted widths
const FRESH_ROUNDS: u64 = 2048; // a width not run for this long stops counting
const SPARSE_ROUNDS: u64 = 256; // a width back after this long moves half way at once
const LEAST_MS: f64 = 0.5; // a row's excess below this is the table's own noise
const SPREAD: [u64; 3] = [0, 2, 4]; // rows past the streams' own a round measures while there is no fit
const MOST_MS: f64 = 25.0; // a row's excess past this is noise

/// The rounds at one stream count: ms past the table, by total rows.
///
/// Upstream: `row_cost.zig:18  const Widths`.
#[derive(Clone, Copy)]
struct Widths {
    streams: u32,
    ms: [f64; MOST_ROWS + 1],
    rounds: [u32; MOST_ROWS + 1],
    /// The clock when this width last ran.
    last: [u64; MOST_ROWS + 1],
}

impl Default for Widths {
    fn default() -> Widths {
        Widths {
            streams: 0,
            ms: [0.0; MOST_ROWS + 1],
            rounds: [0; MOST_ROWS + 1],
            last: [0; MOST_ROWS + 1],
        }
    }
}

impl Widths {
    /// Whether this row count has run enough times lately to count.
    ///
    /// Upstream: `row_cost.zig:24  fn counted`.
    fn counted(&self, r: usize, now: u64) -> bool {
        self.rounds[r] >= ENOUGH && now - self.last[r] <= FRESH_ROUNDS
    }

    /// The least-squares ms a row across the counted widths; `None` until a
    /// fit clears its own noise.
    ///
    /// Upstream: `row_cost.zig:29  fn slope`.
    fn slope(&self, now: u64) -> Option<f64> {
        let mut weight: f64 = 0.0;
        let mut rows_sum: f64 = 0.0;
        let mut ms_sum: f64 = 0.0;
        let mut widths: u32 = 0;
        let mut narrowest: usize = MOST_ROWS;
        let mut widest: usize = 0;
        for r in 0..=MOST_ROWS {
            if !self.counted(r, now) {
                continue;
            }
            let v = f64::from(self.rounds[r].min(HEAVIEST));
            weight += v;
            rows_sum += v * r as f64;
            ms_sum += v * self.ms[r];
            widths += 1;
            narrowest = narrowest.min(r);
            widest = widest.max(r);
        }
        if widths < LEAST_WIDTHS || widest < narrowest + LEAST_SPAN {
            return None;
        }
        let rows_mean = rows_sum / weight;
        let ms_mean = ms_sum / weight;
        let mut across: f64 = 0.0;
        let mut together: f64 = 0.0;
        for r in 0..=MOST_ROWS {
            if !self.counted(r, now) {
                continue;
            }
            let v = f64::from(self.rounds[r].min(HEAVIEST));
            let d = r as f64 - rows_mean;
            across += v * d * d;
            together += v * d * (self.ms[r] - ms_mean);
        }
        let fit = together / across;
        let mut left: f64 = 0.0;
        for r in 0..=MOST_ROWS {
            if !self.counted(r, now) {
                continue;
            }
            let v = f64::from(self.rounds[r].min(HEAVIEST));
            let miss = self.ms[r] - ms_mean - fit * (r as f64 - rows_mean);
            left += v * miss * miss;
        }
        // the widths' scatter about the line over their spread in rows: a
        // slope inside twice this may be nothing
        if fit.abs() > 2.0 * (left / across).sqrt() {
            Some(fit)
        } else {
            None
        }
    }
}

/// One fit's rounds, by stream count.
///
/// Upstream: `row_cost.zig:72  const Fit`.
#[derive(Default)]
struct Fit {
    widths: Vec<Widths>,
    clock: u64,
}

impl Fit {
    /// Record one round.
    ///
    /// Upstream: `row_cost.zig:76  fn observe`.
    fn observe(&mut self, streams: u32, rows: u64, ms: f64) {
        self.clock += 1;
        let at = match self.widths.iter().position(|x| x.streams == streams) {
            Some(i) => i,
            None => {
                self.widths.push(Widths {
                    streams,
                    ..Widths::default()
                });
                self.widths.len() - 1
            }
        };
        let w = &mut self.widths[at];
        let slot = rows as usize;
        let gap = self.clock - w.last[slot];
        if gap > FRESH_ROUNDS {
            w.rounds[slot] = 0; // what it measured then says nothing now
        }
        w.last[slot] = self.clock;
        w.rounds[slot] = w.rounds[slot].saturating_add(1);
        // a plain mean of the first rounds, so one slow first round does not linger
        let weight = RATE
            .max(1.0 / f64::from(w.rounds[slot]))
            .max(if gap > SPARSE_ROUNDS { 0.5 } else { 0.0 });
        w.ms[slot] += weight * (ms - w.ms[slot]);
    }

    /// While a stream count has no fit and has not measured every width of
    /// `SPREAD`: the rows this round may take.
    ///
    /// Upstream: `row_cost.zig:95  fn cap`.
    fn cap(&self, streams: usize) -> Option<u64> {
        let Some(w) = self.widths.iter().find(|x| x.streams as usize == streams) else {
            return Some(streams as u64); // nothing measured here yet: start from the plain width
        };
        if w.slope(self.clock).is_some() {
            return None;
        }
        let mut measured = true;
        for past in SPREAD {
            measured = measured
                && streams + past as usize <= MOST_ROWS
                && w.counted(streams + past as usize, self.clock);
        }
        if measured {
            return None; // every width counted and still no fit: the table fits
        }
        Some(
            streams as u64
                + SPREAD[((self.clock / u64::from(ENOUGH)) % SPREAD.len() as u64) as usize],
        )
    }

    /// The fit at the nearest stream count that has one.
    ///
    /// Upstream: `row_cost.zig:107  fn extra`.
    fn extra(&self, streams: usize) -> f64 {
        let mut best: Option<f64> = None;
        let mut gap: usize = usize::MAX;
        for w in &self.widths {
            let d = (w.streams as usize).abs_diff(streams);
            if d >= gap {
                continue;
            }
            let Some(s) = w.slope(self.clock) else {
                continue;
            };
            best = Some(s);
            gap = d;
        }
        let Some(ms) = best else {
            return 0.0;
        };
        if ms.abs() < LEAST_MS {
            0.0
        } else {
            ms.clamp(-MOST_MS, MOST_MS)
        }
    }
}

/// The learned row cost: every round's fit, and the greedy one apart.
///
/// Upstream: `row_cost.zig:122  pub const RowCost`.
#[derive(Default)]
pub struct RowCost {
    all: Fit,
    /// Rounds without a sampled stream: a sampled row costs more, as the
    /// overhead keeps apart.
    greedy: Fit,
}

impl RowCost {
    /// A shared round of `rows` at `streams` took `ms` past the table; a lone
    /// stream prices by its own window costs.
    ///
    /// Upstream: `row_cost.zig:132  pub fn observe`.
    pub fn observe(&mut self, streams: u32, rows: u64, ms: f64, sampled: bool) {
        if streams < 2 || rows > MOST_ROWS as u64 {
            return;
        }
        self.all.observe(streams, rows, ms);
        if sampled {
            self.greedy.clock += 1;
        } else {
            self.greedy.observe(streams, rows, ms);
        }
    }

    /// The most rows a shared round may take: `most`, or a width to measure
    /// while learning (no fit forms at one width).
    ///
    /// Upstream: `row_cost.zig:139  pub fn capRows`.
    pub fn cap_rows(&self, streams: usize, sampled: bool, most: u64) -> u64 {
        if streams < 2 || self.all.clock == 0 {
            return most;
        }
        let width = if sampled {
            self.all.cap(streams)
        } else {
            self.greedy.cap(streams)
        };
        match width {
            Some(w) => w.min(most),
            None => most,
        }
    }

    /// While learning, the width `cap_rows` measures, reached whatever it
    /// costs (0 once a fit or the table holds).
    ///
    /// Upstream: `row_cost.zig:146  pub fn leastRows`.
    pub fn least_rows(&self, streams: usize, sampled: bool) -> u64 {
        if streams < 2 || self.all.clock == 0 {
            return 0;
        }
        if sampled {
            self.all.cap(streams)
        } else {
            self.greedy.cap(streams)
        }
        .unwrap_or(0)
    }

    /// The ms each row costs past the table (below it when rows cost less);
    /// nothing while no fit clears its noise.
    ///
    /// Upstream: `row_cost.zig:152  pub fn extraMs`.
    pub fn extra_ms(&self, streams: usize, sampled: bool) -> f64 {
        if streams < 2 {
            return 0.0;
        }
        if sampled {
            self.all.extra(streams)
        } else {
            self.greedy.extra(streams)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn feed(c: &mut RowCost, streams: u32, rows: u64, ms: f64, times: usize) {
        for _ in 0..times {
            c.observe(streams, rows, ms, false);
        }
    }

    /// Upstream: `row_cost.zig:164  test "row cost: nothing is charged until
    /// three widths span enough rows, and a lone stream is never charged"`.
    #[test]
    fn nothing_is_charged_until_three_widths_span_enough_rows() {
        let mut c = RowCost::default();
        assert_eq!(c.extra_ms(4, false), 0.0);
        feed(&mut c, 4, 4, 10.0, 8);
        feed(&mut c, 4, 9, 35.0, 8);
        assert_eq!(c.extra_ms(4, false), 0.0); // two widths always fit a line
        feed(&mut c, 4, 5, 15.0, 8);
        assert!((c.extra_ms(4, false) - 5.0).abs() <= 1e-9);
        feed(&mut c, 1, 2, 10.0, 8);
        feed(&mut c, 1, 8, 50.0, 8);
        assert_eq!(c.extra_ms(1, false), 0.0);
    }

    /// Upstream: `row_cost.zig:178  test "row cost: the excess is the fit
    /// across widths, at the nearest stream count"`.
    #[test]
    fn the_excess_is_the_fit_across_widths_at_the_nearest_stream_count() {
        let mut c = RowCost::default();
        for rows in [4u64, 6, 9] {
            feed(&mut c, 4, rows, 2.0 + 4.25 * rows as f64, 8);
        }
        assert!((c.extra_ms(4, false) - 4.25).abs() <= 1e-9);
        assert!((c.extra_ms(3, false) - 4.25).abs() <= 1e-9);
        assert!((c.extra_ms(8, false) - 4.25).abs() <= 1e-9);
    }

    /// Upstream: `row_cost.zig:187  test "row cost: a width seen too few
    /// times does not count, and a falling fit lowers the price"`.
    #[test]
    fn a_width_seen_too_few_times_does_not_count_and_a_falling_fit_lowers_the_price() {
        let mut c = RowCost::default();
        feed(&mut c, 2, 2, 10.0, 8);
        feed(&mut c, 2, 4, 12.0, 8);
        feed(&mut c, 2, 9, 500.0, 3);
        assert_eq!(c.extra_ms(2, false), 0.0);
        let mut falling = RowCost::default();
        for rows in [2u64, 5, 9] {
            feed(&mut falling, 2, rows, 20.0 - rows as f64, 8);
        }
        assert!((falling.extra_ms(2, false) - -1.0).abs() <= 1e-9);
    }

    /// Upstream: `row_cost.zig:200  test "row cost: jitter where the table
    /// fits charges nothing"`.
    #[test]
    fn jitter_where_the_table_fits_charges_nothing() {
        let mut c = RowCost::default();
        for (rows, ms) in [
            (4u64, 10.0),
            (5, 13.0),
            (6, 9.0),
            (7, 12.0),
            (8, 10.0),
            (9, 12.0),
        ] {
            feed(&mut c, 4, rows, ms, 8);
        }
        assert_eq!(c.extra_ms(4, false), 0.0);
        let mut small = RowCost::default();
        for rows in [4u64, 6, 8] {
            feed(&mut small, 4, rows, 0.2 * rows as f64, 8);
        }
        assert_eq!(small.extra_ms(4, false), 0.0); // a clean fit, but too small to be the table's error
    }

    /// Upstream: `row_cost.zig:211  test "row cost: a wild fit stops at the
    /// cap, and rows past the end are ignored"`.
    #[test]
    fn a_wild_fit_stops_at_the_cap_and_rows_past_the_end_are_ignored() {
        let mut c = RowCost::default();
        for rows in [4u64, 6, 8] {
            feed(&mut c, 4, rows, 1000.0 * rows as f64, 8);
        }
        assert_eq!(c.extra_ms(4, false), MOST_MS);
        c.observe(4, MOST_ROWS as u64 + 1, 1.0, false);
    }

    /// Upstream: `row_cost.zig:219  test "row cost: one slow first round does
    /// not outlast the rounds after it"`.
    #[test]
    fn one_slow_first_round_does_not_outlast_the_rounds_after_it() {
        let mut c = RowCost::default();
        feed(&mut c, 4, 4, 10.0, 8);
        feed(&mut c, 4, 6, 10.0, 8);
        c.observe(4, 8, 900.0, false);
        feed(&mut c, 4, 8, 10.0, 80);
        assert_eq!(c.extra_ms(4, false), 0.0);
    }

    /// Upstream: `row_cost.zig:229  test "row cost: widths that stopped
    /// running stop counting, so priced-out drafts come back and measure
    /// again"`.
    #[test]
    fn widths_that_stopped_running_stop_counting() {
        let mut c = RowCost::default();
        for rows in [4u64, 6, 9] {
            feed(&mut c, 4, rows, 4.0 * rows as f64, 8);
        }
        assert!((c.extra_ms(4, false) - 4.0).abs() <= 1e-9);
        feed(&mut c, 4, 4, 16.0, FRESH_ROUNDS as usize + 1); // drafts off: only the plain width runs
        assert_eq!(c.extra_ms(4, false), 0.0);
        // the wide widths measure from scratch: what they said before the gap
        // is gone
        for rows in [6u64, 9] {
            feed(&mut c, 4, rows, 16.0, 8);
        }
        assert_eq!(c.extra_ms(4, false), 0.0);
    }

    /// Upstream: `row_cost.zig:241  test "row cost: sampled rounds stay out
    /// of the greedy fit and count for sampled streams"`.
    #[test]
    fn sampled_rounds_stay_out_of_the_greedy_fit() {
        let mut c = RowCost::default();
        for rows in [4u64, 6, 9] {
            for _ in 0..8 {
                c.observe(4, rows, 7.0 * rows as f64, true);
            }
        }
        assert_eq!(c.extra_ms(4, false), 0.0);
        assert!((c.extra_ms(4, true) - 7.0).abs() <= 1e-9);
    }

    /// Upstream: `row_cost.zig:323  test "row cost: a width seen now and then
    /// follows today's cost, not the one it learned long ago"`.
    #[test]
    fn a_width_seen_now_and_then_follows_todays_cost() {
        let mut c = RowCost::default();
        for rows in [4u64, 6, 8, 10] {
            feed(&mut c, 4, rows, 8.0 * rows as f64, 8);
        }
        assert!(c.extra_ms(4, false) > 7.0);
        // contention gone: only a wide round now and then among the plain
        // ones, and rows cost the table's price again
        for _ in 0..6 {
            feed(&mut c, 4, 4, 32.0, SPARSE_ROUNDS as usize + 1);
            for rows in [6u64, 8, 10] {
                c.observe(4, rows, 32.0, false);
            }
        }
        assert_eq!(c.extra_ms(4, false), 0.0);
    }

    /// Upstream: `row_cost.zig:336  test "row cost: a sampled stretch ages the
    /// greedy fit too"`.
    #[test]
    fn a_sampled_stretch_ages_the_greedy_fit_too() {
        let mut c = RowCost::default();
        for rows in [4u64, 6, 9] {
            feed(&mut c, 4, rows, 4.0 * rows as f64, 8);
        }
        for _ in 0..FRESH_ROUNDS + 1 {
            c.observe(4, 4, 16.0, true);
        }
        assert_eq!(c.extra_ms(4, false), 0.0);
    }

    /// Upstream: `row_cost.zig:396  test "row cost: while learning, rounds
    /// visit each width, then stop being capped"`.
    #[test]
    fn while_learning_rounds_visit_each_width_then_stop_being_capped() {
        let mut c = RowCost::default();
        assert_eq!(c.cap_rows(4, false, 16), 16); // nothing seen: nothing known to measure yet
        assert_eq!(c.cap_rows(1, false, 16), 16); // a lone stream is never capped
        let mut seen = [0u32; 17];
        for _ in 0..24 {
            let rows = c.cap_rows(4, false, 16);
            seen[rows as usize] += 1;
            c.observe(4, rows, 20.0, false);
        }
        assert!(seen[4] >= ENOUGH && seen[6] >= ENOUGH && seen[8] >= ENOUGH);
        assert_eq!(c.cap_rows(4, false, 16), 16); // every width counted, no fit: the table fits
        feed(&mut c, 4, 4, 20.0, FRESH_ROUNDS as usize + 1);
        assert!(c.cap_rows(4, false, 16) < 16); // the wide widths went stale: measure them again
    }

    /// Upstream: `row_cost.zig:420  test "row cost: a table that prices rows
    /// too high is corrected down, and a wild fall stops at the cap"`.
    #[test]
    fn a_table_that_prices_rows_too_high_is_corrected_down() {
        let mut c = RowCost::default();
        // rows cost 2 ms less each than the table says (a table timed on a
        // slower build)
        for rows in [16u64, 18, 20] {
            feed(&mut c, 16, rows, 3.0 - 2.0 * (rows - 16) as f64, 8);
        }
        assert!((c.extra_ms(16, false) - -2.0).abs() <= 1e-9);
        assert!((c.extra_ms(12, false) - -2.0).abs() <= 1e-9);
        let mut wild = RowCost::default();
        for rows in [4u64, 6, 8] {
            feed(&mut wild, 4, rows, -1000.0 * rows as f64, 8);
        }
        assert_eq!(wild.extra_ms(4, false), -MOST_MS);
    }

    /// Upstream: `row_cost.zig:433  test "row cost: while learning, a round
    /// reaches the width it measures; nothing is forced once a fit holds"`.
    #[test]
    fn while_learning_a_round_reaches_the_width_it_measures() {
        let mut c = RowCost::default();
        assert_eq!(c.least_rows(4, false), 0); // nothing seen yet
        assert_eq!(c.least_rows(1, false), 0); // a lone stream prices by its own windows
        let mut seen = [false; 3];
        let mut rounds: usize = 0;
        loop {
            assert!(rounds < 64);
            let rows = c.least_rows(4, false).max(4);
            if rounds > 0 && c.least_rows(4, false) == 0 {
                break;
            }
            seen[((rows - 4) / 2) as usize] = true;
            c.observe(4, rows, -1.5 * (rows - 4) as f64, false);
            rounds += 1;
        }
        assert!(seen[0] && seen[1] && seen[2]);
        assert!((c.extra_ms(4, false) - -1.5).abs() <= 1e-9);
        assert_eq!(c.least_rows(4, false), 0);
    }

    use crate::allocate::{HeadCost, allocate, allocate_drafts};
    use crate::depth::Rule;
    use crate::depth_constants::Constants;
    use crate::table::Table;
    use tensorfold_core::contract::zig_random::Random;

    /// A shared forward's table as one chip measured it, and a rule pricing by
    /// it; rounds that really cost 8.4 ms a row.
    fn fed(table: &mut Table, learn: bool) -> Rule {
        for w in 1..33 {
            table.put(w, 12.5 + 4.1 * (w - 1) as f64);
        }
        let mut rule = Rule::new(
            Constants {
                learn_rows: learn,
                ..Constants::default()
            },
            &[0.6],
            4,
            &*table,
            &*table,
            0.0,
            false,
            false,
            32,
        );
        for rows in [4u64, 6, 8, 10] {
            for _ in 0..8 {
                rule.observe_overhead(4, rows, 31.0 + 8.4 * (rows - 4) as f64, false, 0.0)
                    .unwrap();
            }
        }
        rule
    }

    /// Upstream: `row_cost.zig:265  test "row cost: rows the table underprices
    /// stay out of the overhead, and a draft that loses is not taken"`.
    #[test]
    fn rows_the_table_underprices_stay_out_of_the_overhead_and_a_draft_that_loses_is_not_taken() {
        let mut table = Table::new();
        let learned = fed(&mut table, true);
        let mut told = Table::new();
        let blind = fed(&mut told, false);
        assert!((learned.row_cost.extra_ms(4, false) - 4.3).abs() <= 1e-6);
        assert_eq!(blind.row_cost.extra_ms(4, false), 0.0);
        // the blind rule calls a wide round's excess fixed, which makes the
        // next draft look cheaper
        assert!(blind.overhead_ms(4, false) > 25.0);
        assert!(learned.overhead_ms(4, false) < 8.0);

        let chance = [0.6, 0.36];
        let probs: [&[f64]; 4] = [&chance, &chance, &chance, &chance];
        let ones = [1u32; 4];
        let wide = allocate(&ones, &probs, &told, blind.overhead_ms(4, false), 32);
        assert!(wide[0] > 0);
        let plain = allocate_drafts(
            &ones,
            &probs,
            &table,
            learned.overhead_ms(4, false),
            32,
            HeadCost {
                row_ms: learned.row_cost.extra_ms(4, false),
                ..HeadCost::default()
            },
        );
        assert_eq!(plain, [0, 0, 0, 0]);
    }

    /// Upstream: `row_cost.zig:291  test "row cost: a draft that pays at the
    /// learned price is still taken"`.
    #[test]
    fn a_draft_that_pays_at_the_learned_price_is_still_taken() {
        let mut table = Table::new();
        let learned = fed(&mut table, true);
        let sure = [1.0, 1.0];
        let probs: [&[f64]; 2] = [&sure, &sure];
        let ones = [1u32, 1];
        // two streams on a slow fixed cost: a certain token for one row's
        // price beats the round's rate
        let counts = allocate_drafts(
            &ones,
            &probs,
            &table,
            100.0,
            32,
            HeadCost {
                row_ms: learned.row_cost.extra_ms(4, false),
                ..HeadCost::default()
            },
        );
        assert!(counts[0] > 0 && counts[1] > 0);
    }

    /// Upstream: `row_cost.zig:305  test "row cost: a forced row pays the
    /// excess too, so a draft beside it is priced from the same base"`.
    #[test]
    fn a_forced_row_pays_the_excess_too() {
        let mut table = Table::new();
        for w in 1..33 {
            table.put(w, 10.0 + w as f64);
        }
        let chance = [0.5];
        let none: [f64; 0] = [];
        let probs: [&[f64]; 2] = [&none, &chance];
        // five forced rows at 8 ms past the table: the round is dear, so the
        // half-likely row pays only if the base says so
        let forced = [6u32, 1];
        let counts = allocate_drafts(
            &forced,
            &probs,
            &table,
            0.0,
            32,
            HeadCost {
                row_ms: 8.0,
                ..HeadCost::default()
            },
        );
        // base 7 / (17 + 40) is 0.123 tokens a ms, and the draft 7.5 / (18 + 48)
        // is 0.114: it stays out
        assert_eq!(counts[1], 0);
        let free = allocate_drafts(&forced, &probs, &table, 0.0, 32, HeadCost::default());
        assert_eq!(free[1], 1);
    }

    /// One closed-loop run's result.
    #[derive(Debug)]
    struct Loop {
        rate: f64,
        first: Option<usize>,
        #[allow(dead_code)]
        ms: f64,
    }

    /// Rounds costing `excess` a row past the table, priced by the rule they
    /// teach: tokens a ms, first charge's round.
    ///
    /// Upstream: `row_cost.zig:345  fn closedLoop`.
    fn closed_loop(excess: f64, learn: bool, rounds: usize, chain: [f64; 4]) -> Loop {
        let mut table = Table::new();
        for w in 1..17 {
            table.put(w, 12.5 + 4.1 * (w - 1) as f64);
        }
        let mut rule = Rule::new(
            Constants {
                learn_rows: learn,
                ..Constants::default()
            },
            &[0.6],
            4,
            &table,
            &table,
            0.0,
            false,
            false,
            16,
        );
        let mut random = Random::new(4111);
        let ones = [1u32; 4];
        let mut chances = [[0f64; 4]; 4];
        let mut tokens: f64 = 0.0;
        let mut spent: f64 = 0.0;
        let mut first: Option<usize> = None;
        for i in 0..rounds {
            let mut probs: [&[f64]; 4] = [&[]; 4];
            for (held, p) in chances.iter_mut().zip(probs.iter_mut()) {
                let scale = 0.5 + 0.65 * random.float();
                for (x, base) in held.iter_mut().zip(chain) {
                    *x = 1.0f64.min(base * scale);
                }
                *p = held;
            }
            let row_ms = rule.row_cost.extra_ms(4, false);
            if first.is_none() && row_ms > 0.0 {
                first = Some(i);
            }
            let counts = allocate_drafts(
                &ones,
                &probs,
                &table,
                rule.overhead_ms(4, false),
                rule.row_cost.cap_rows(4, false, 16),
                HeadCost {
                    row_ms,
                    ..HeadCost::default()
                },
            );
            let mut rows: u64 = 4;
            let mut landed: f64 = 4.0;
            for (n, p) in counts.iter().zip(probs.iter()) {
                rows += u64::from(*n);
                for x in &p[..*n as usize] {
                    landed += x;
                }
            }
            let ms = 31.0 + (4.1 + excess) * (rows - 4) as f64 + 3.0 * (random.float() - 0.5);
            tokens += landed;
            spent += ms;
            rule.observe_overhead(4, rows, ms, false, 0.0).unwrap();
        }
        Loop {
            rate: tokens / spent,
            first,
            ms: spent / rounds as f64,
        }
    }

    const USUAL: [f64; 4] = [0.85, 0.6, 0.45, 0.3];
    /// Every stream wants the cap: rounds never vary by themselves.
    const CERTAIN: [f64; 4] = [1.0, 1.0, 1.0, 1.0];

    /// Upstream: `row_cost.zig:386  test "row cost: the learner starts within a
    /// few rounds however dear the rows, and beats the rule it replaces"`.
    #[test]
    fn the_learner_starts_within_a_few_rounds_and_beats_the_rule_it_replaces() {
        for chain in [USUAL, CERTAIN] {
            for excess in [4.3f64, 5.0, 6.0, 8.0, 12.0] {
                let learned = closed_loop(excess, true, 2000, chain);
                let blind = closed_loop(excess, false, 2000, chain);
                assert!(learned.first.is_some() && learned.first.unwrap() < 40);
                assert!(
                    learned.rate > blind.rate,
                    "excess {excess}: learned {learned:?}, blind {blind:?}"
                );
            }
        }
    }

    /// Upstream: `row_cost.zig:413  test "row cost: where the table fits, the
    /// learner charges nothing and matches the rule it replaces"`.
    #[test]
    fn where_the_table_fits_the_learner_charges_nothing() {
        let learned = closed_loop(0.0, true, 2000, USUAL);
        let blind = closed_loop(0.0, false, 2000, USUAL);
        assert!(learned.first.is_none());
        assert!(learned.rate > blind.rate * 0.97);
    }
}
