//! Host-only cost-rule suites: the Metal review, CUDA scripted equivalence
//! and Metal fake-timer walks, without importing a device module.
//!
//! Mirrors `zig/src/core/lanes/metal_cost_review_test.zig` (15 walks),
//! `cuda_cost_rule_test.zig` (5 walks) and `metal_cost_rule_test.zig`
//! (5 walks). Labelled adaptations: shared device timers become safe
//! `Rc<RefCell<_>>` wrappers or separate no-op heads (headless walks never
//! call the head timer); upstream's custom `error.LevelRejected` is
//! `Error::Backend("LevelRejected")`; the explicit-root cache uses the
//! port's `cost_cache::save_at`/`load_at` with transparent POD newtypes;
//! `rule.context`/`rule.warm_prices` resolve through the port's
//! `cost_rule` re-exports; debug prints are omitted.

mod metal_cost_review {
    use std::cell::Cell;
    use std::rc::Rc;

    use tensorfold_lanes::Error;
    use tensorfold_lanes::cost_context;
    use tensorfold_lanes::cost_rule::{self, AfterWidth, Timer, measure_widths, warm_prices};
    use tensorfold_lanes::metal_cost_heal::{self, HealError, Local, Plan, Stats};

    struct FakeTimer {
        setups: usize,
        setup_ms: f64,
        wall: f64,
        value: f64,
        seen: [usize; 8],
        n: usize,
    }

    impl Default for FakeTimer {
        fn default() -> FakeTimer {
            FakeTimer {
                setups: 0,
                setup_ms: 0.0,
                wall: 0.0,
                value: 10.0,
                seen: [0; 8],
                n: 0,
            }
        }
    }

    impl FakeTimer {
        fn with_value(value: f64) -> FakeTimer {
            FakeTimer {
                value,
                ..FakeTimer::default()
            }
        }

        fn tick(&mut self, i: usize) -> f64 {
            self.seen[self.n] = i;
            self.n += 1;
            self.wall += self.value;
            self.value
        }
    }

    impl Timer for FakeTimer {
        fn time(&mut self, i: usize) -> Result<f64, Error> {
            Ok(self.tick(i))
        }
    }

    impl metal_cost_heal::Timer for FakeTimer {
        type Error = Error;
        const READS_ELAPSED: bool = true;

        fn prepare(&mut self, _: Plan, _: &[u32]) {
            self.setups += 1;
            self.wall += self.setup_ms;
        }

        fn elapsed_ms(&self) -> f64 {
            self.wall
        }

        fn time(&mut self, i: usize) -> Result<f64, Self::Error> {
            Ok(self.tick(i))
        }
    }

    fn prepared(
        timer: &mut FakeTimer,
        ms: &mut [f64],
        widths: &[u32],
        cursor: &mut u64,
    ) -> Result<Stats, HealError<std::convert::Infallible, Error>> {
        let mut agree = Local;
        metal_cost_heal::prepared(timer, ms, widths, cursor, 0.0, &mut agree, true)
    }

    /// Upstream: `metal_cost_review_test.zig:34  test "Metal review: no-fit
    /// warm load does no setup or reads and leaves its cursor"`.
    #[test]
    fn no_fit_warm_load_does_no_setup_or_reads_and_leaves_its_cursor() {
        let mut timer = FakeTimer::default();
        let mut ms = [10.0, 210.0];
        let mut cursor = 17u64;
        let _ = prepared(&mut timer, &mut ms, &[1, 64], &mut cursor).unwrap();
        assert_eq!(timer.setups, 0);
        assert_eq!(timer.n, 0);
        assert_eq!(cursor, 17);
    }

    /// Upstream: `metal_cost_review_test.zig:44  test "Metal review: a useful
    /// 150ms entry is not starved by a discarded widest warm-up"`.
    #[test]
    fn a_useful_150ms_entry_is_not_starved_by_a_discarded_widest_warm_up() {
        let mut timer = FakeTimer::with_value(140.0);
        let mut ms = [150.0];
        let mut cursor = 0u64;
        let stats = prepared(&mut timer, &mut ms, &[64], &mut cursor).unwrap();
        assert_eq!(ms[0], 140.0);
        assert_eq!(timer.n, 1);
        assert_eq!(stats.lowered, 1);
    }

    /// Upstream: `metal_cost_review_test.zig:54  test "Metal review: setup
    /// overrun cools down and advances to the next width"`.
    #[test]
    fn setup_overrun_cools_down_and_advances_to_the_next_width() {
        let mut timer = FakeTimer {
            setup_ms: 195.0,
            ..FakeTimer::default()
        };
        let mut ms = [10.0, 20.0];
        let mut cursor = 0u64;
        let _ = prepared(&mut timer, &mut ms, &[1, 2], &mut cursor).unwrap();
        assert_eq!(timer.setups, 1);
        assert_eq!(timer.n, 0);
        let mut skipped = FakeTimer {
            setup_ms: 195.0,
            ..FakeTimer::default()
        };
        let _ = prepared(&mut skipped, &mut ms, &[1, 2], &mut cursor).unwrap();
        assert_eq!(skipped.setups, 0);
        let mut next = FakeTimer::default();
        let _ = prepared(&mut next, &mut ms, &[1, 2], &mut cursor).unwrap();
        assert_eq!(next.seen[0], 1);
    }

    /// Upstream: `metal_cost_review_test.zig:69  test "Metal review: real
    /// 16/17 32/33 48/49 pairs run narrower first"`.
    #[test]
    fn real_16_17_32_33_48_49_pairs_run_narrower_first() {
        let widths: Vec<u32> = (1..=64).collect();
        for phase in [0u64, 1, 2] {
            let mut timer = FakeTimer::default();
            let mut ms = [11.0f64; 64];
            let mut cursor = phase;
            let _ = cost_rule::heal_windows(&mut timer, &mut ms, &widths, &mut cursor).unwrap();
            let edge = 16 * (1 + phase as usize);
            let calls = &timer.seen[..timer.n];
            let narrow = calls.iter().position(|&i| i == edge - 1);
            let wider = calls.iter().position(|&i| i == edge);
            assert!(narrow.is_some() && wider.is_some());
            assert!(narrow.unwrap() < wider.unwrap());
        }
    }

    /// Upstream: `metal_cost_review_test.zig:86  test "Metal review: partial
    /// healing cannot undercut an unhealed predecessor"`.
    #[test]
    fn partial_healing_cannot_undercut_an_unhealed_predecessor() {
        let mut timer = FakeTimer::with_value(10.0);
        let mut ms = [10.8, 11.8, 12.8, 13.8];
        let mut cursor = 1u64;
        let _ = cost_rule::heal_windows(&mut timer, &mut ms, &[1, 2, 3, 4], &mut cursor).unwrap();
        for i in 1..ms.len() {
            assert!(ms[i] >= ms[i - 1]);
        }
    }

    /// Upstream: `metal_cost_review_test.zig:94  test "Metal review: zero and
    /// nonfinite samples cannot erase seven good readings"`.
    #[test]
    fn zero_and_nonfinite_samples_cannot_erase_seven_good_readings() {
        struct Bad {
            calls: usize,
            invalid: f64,
        }

        impl Timer for Bad {
            fn time(&mut self, _: usize) -> Result<f64, Error> {
                self.calls += 1;
                Ok(if self.calls == 4 { self.invalid } else { 10.0 })
            }
        }

        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let mut timer = Bad {
                calls: 0,
                invalid: bad,
            };
            let mut ms = [0.0f64; 1];
            cost_rule::measure_windows(&mut timer, &mut ms, false).unwrap();
            assert_eq!(ms[0], 10.0);
        }
    }

    /// Upstream: `metal_cost_review_test.zig:111  test "Metal review: both
    /// entries in a two-wide high plateau are retimed"`.
    #[test]
    fn both_entries_in_a_two_wide_high_plateau_are_retimed() {
        let mut timer = FakeTimer::default();
        let mut ms = [10.0, 10.0, 10.5, 10.5, 10.0, 10.0];
        cost_rule::smooth(&mut timer, &mut ms).unwrap();
        assert_eq!(ms, [10.0, 10.0, 10.0, 10.0, 10.0, 10.0]);
    }

    /// Upstream: `metal_cost_review_test.zig:118  test "Metal review: shared17
    /// cannot heal below the live narrow16 price"`.
    #[test]
    fn shared17_cannot_heal_below_the_live_narrow16_price() {
        let mut timer = FakeTimer::with_value(10.0);
        let mut ms = [13.0, 14.0];
        let mut cursor = 0u64;
        let mut agree = Local;
        let _ = metal_cost_heal::prepared(
            &mut timer,
            &mut ms,
            &[17, 18],
            &mut cursor,
            12.0,
            &mut agree,
            true,
        )
        .unwrap();
        assert_eq!(ms, [13.0, 14.0]);
    }

    /// Upstream: `metal_cost_review_test.zig:128  test "Metal review: clamped
    /// edge pairs contain only the available boundary widths"`.
    #[test]
    fn clamped_edge_pairs_contain_only_the_available_boundary_widths() {
        let p = warm_prices::select(&[10.0, 11.0, 12.0], &[17, 18, 19], 0);
        assert_eq!(p.entries().len(), 1);
        assert_eq!(p.widest(&[17, 18, 19]), 17);
        let q = warm_prices::select(&[10.0, 11.0], &[15, 16], 1);
        assert_eq!(q.entries().len(), 1);
        assert_eq!(q.entries()[0], 1);
    }

    /// Upstream: `metal_cost_review_test.zig:139  test "Metal review: repair
    /// uses real coordinates on exponentially spaced prices"`.
    #[test]
    fn repair_uses_real_coordinates_on_exponentially_spaced_prices() {
        struct WidthTimer {
            calls: usize,
        }

        impl Timer for WidthTimer {
            fn time(&mut self, i: usize) -> Result<f64, Error> {
                self.calls += 1;
                Ok(10.0 + f64::from([4u32, 8, 16, 32, 64, 128][i]))
            }
        }

        let widths = [4u32, 8, 16, 32, 64, 128];
        let mut ms = [14.0, 18.0, 26.0, 42.0, 74.0, 138.0];
        let mut timer = WidthTimer { calls: 0 };
        cost_rule::smooth_widths(&mut timer, &mut ms, &widths).unwrap();
        assert_eq!(timer.calls, 0);
        ms[3] *= 1.1;
        cost_rule::smooth_widths(&mut timer, &mut ms, &widths).unwrap();
        assert_eq!(ms[3], 42.0);
    }

    /// Upstream: `metal_cost_review_test.zig:157  test "Metal review: each
    /// width's head observation spans the interleaved passes"`.
    #[test]
    fn each_widths_head_observation_spans_the_interleaved_passes() {
        struct Counting {
            calls: Rc<Cell<usize>>,
        }

        impl Timer for Counting {
            fn time(&mut self, _: usize) -> Result<f64, Error> {
                self.calls.set(self.calls.get() + 1);
                Ok(10.0)
            }
        }

        struct Observer {
            calls: Rc<Cell<usize>>,
            before_end: usize,
        }

        impl AfterWidth for Observer {
            fn after_width(&mut self, _: usize) -> Result<(), Error> {
                if self.calls.get() < 7 {
                    self.before_end += 1;
                }
                Ok(())
            }
        }

        let calls = Rc::new(Cell::new(0));
        let mut timer = Counting {
            calls: Rc::clone(&calls),
        };
        let mut observer = Observer {
            calls,
            before_end: 0,
        };
        let mut ms = [0.0f64; 1];
        cost_rule::interleave_widths(&mut timer, &mut observer, &mut ms, false).unwrap();
        assert_eq!(observer.before_end, 1);
    }

    /// Upstream: `metal_cost_review_test.zig:172  test "Metal review: Qwen
    /// tight-context cold timing work stays below a twenty-percent increase"`.
    #[test]
    fn qwen_tight_context_cold_timing_work_stays_below_a_twenty_percent_increase() {
        struct Sweep {
            capacity: usize,
            prompt: usize,
            offset: usize,
            refills: usize,
            rows: usize,
        }

        impl Sweep {
            fn new(capacity: usize, prompt: usize) -> Sweep {
                Sweep {
                    capacity,
                    prompt,
                    offset: 0,
                    refills: 0,
                    rows: 0,
                }
            }
        }

        impl Timer for Sweep {
            fn time(&mut self, i: usize) -> Result<f64, Error> {
                let width = i + 1;
                if self.offset == 0 || self.offset + width > self.capacity {
                    self.offset = self.prompt;
                    self.rows += self.prompt;
                    self.refills += 1;
                }
                self.rows += width;
                self.offset += 1;
                Ok(10.0 + width as f64)
            }
        }

        struct NoObserver;

        impl AfterWidth for NoObserver {
            fn after_width(&mut self, _: usize) -> Result<(), Error> {
                Ok(())
            }
        }

        for width in [16usize, 32, 64] {
            for capacity in [width + 1, 128, 256, 16384] {
                if capacity <= width {
                    continue;
                }
                let mut baseline = Sweep::new(capacity, 192.min(capacity - width));
                let mut candidate = Sweep::new(
                    capacity,
                    cost_context::prompt_rows(capacity, width, width + 5),
                );
                for _ in 0..5 {
                    let _ = baseline.time(width - 1).unwrap();
                    let _ = candidate.time(width - 1).unwrap();
                }
                let mut old = [0.0f64; 64];
                let mut now = [0.0f64; 64];
                let mut observer = NoObserver;
                measure_widths(&mut baseline, &mut observer, &mut old[..width], false).unwrap();
                cost_rule::measure_windows(&mut candidate, &mut now[..width], false).unwrap();
                cost_rule::smooth(&mut candidate, &mut now[..width]).unwrap();
                assert!(candidate.rows * 100 <= baseline.rows * 120);
                assert!(
                    candidate.refills * candidate.prompt * 100
                        <= baseline.refills * baseline.prompt * 120
                );
            }
        }
    }

    /// Upstream: `metal_cost_review_test.zig:211  test "Metal review: the
    /// rotating 150ms width cannot be starved by an earlier edge"`.
    #[test]
    fn the_rotating_150ms_width_cannot_be_starved_by_an_earlier_edge() {
        let mut timer = FakeTimer::with_value(140.0);
        let mut ms = [100.0, 150.0];
        let mut cursor = 1u64;
        let _ = cost_rule::heal_windows(&mut timer, &mut ms, &[1, 64], &mut cursor).unwrap();
        assert_eq!(ms[1], 140.0);
        assert_eq!(timer.n, 1);
        assert_eq!(timer.seen[0], 1);
    }

    /// Upstream: `metal_cost_review_test.zig:221  test "Metal review: no valid
    /// measured pass refuses a fresh table"`.
    #[test]
    fn no_valid_measured_pass_refuses_a_fresh_table() {
        struct Invalid;

        impl Timer for Invalid {
            fn time(&mut self, _: usize) -> Result<f64, Error> {
                Ok(0.0)
            }
        }

        let mut invalid = Invalid;
        let mut ms = [0.0f64; 2];
        assert_eq!(
            cost_rule::measure_windows(&mut invalid, &mut ms, false).unwrap_err(),
            Error::InvalidWindowCost
        );
    }

    /// Upstream: `metal_cost_review_test.zig:231  test "Metal review: setup
    /// and edges leave every rotating width reachable"`.
    #[test]
    fn setup_and_edges_leave_every_rotating_width_reachable() {
        let lone: [u32; 21] = [
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 20, 24, 28, 31, 33,
        ];
        let shared: Vec<u32> = (17..=64).collect();
        let sets: [&[u32]; 3] = [&[4, 8, 16, 32, 64, 128], &lone, &shared];
        for widths in sets {
            let mut values = [50.0f64; 48];
            values[widths.len() - 1] = 150.0;
            let ms = &mut values[..widths.len()];
            let mut cursor = 0u64;
            for i in 0..widths.len() {
                let mut timer = FakeTimer {
                    setup_ms: 1.0,
                    value: if i == widths.len() - 1 { 150.0 } else { 50.0 },
                    ..FakeTimer::default()
                };
                let _ = prepared(&mut timer, ms, widths, &mut cursor).unwrap();
                assert!(timer.n > 0);
                assert_eq!(i, timer.seen[0]);
            }
            let phase0 = warm_prices::select(ms, widths, 0);
            let phase1 = warm_prices::select(ms, widths, widths.len() as u64);
            assert_ne!(phase0.entries(), phase1.entries());
        }
    }
}

mod cuda_cost_rule {
    use std::cell::RefCell;
    use std::rc::Rc;

    use tensorfold_lanes::Error;
    use tensorfold_lanes::cost_rule::{self, Timer};

    const ROWS: usize = 3;

    #[derive(Clone, Copy, Default, Debug, PartialEq)]
    struct Raw {
        verify: [f64; ROWS + 1],
        level: f64,
    }

    #[derive(Clone)]
    struct Script {
        values: [[f64; 64]; ROWS],
        calls: [usize; ROWS],
        chains: [[f64; 2]; ROWS],
        chain_at: usize,
        events: [u8; 512],
        count: usize,
        reject_level: bool,
    }

    impl Script {
        fn init(base: [f64; ROWS], after: [f64; ROWS]) -> Script {
            let mut s = Script {
                values: [[0.0; 64]; ROWS],
                calls: [0; ROWS],
                chains: [[2.0, 16.0], [4.0, 11.0], [3.0, 13.0]],
                chain_at: 0,
                events: [0; 512],
                count: 0,
                reject_level: false,
            };
            for r in 0..ROWS {
                for (i, value) in s.values[r].iter_mut().enumerate() {
                    *value = if i % 8 == 0 {
                        0.001
                    } else {
                        let first = if i < 8 { base[r] } else { after[r] };
                        first + ((i - 1) % 7) as f64
                    };
                }
            }
            s
        }

        fn record(&mut self, event: u8) {
            self.events[self.count] = event;
            self.count += 1;
        }
    }

    struct Windows {
        s: Rc<RefCell<Script>>,
    }

    impl Timer for Windows {
        fn time(&mut self, i: usize) -> Result<f64, Error> {
            let mut s = self.s.borrow_mut();
            let at = s.calls[i];
            s.calls[i] += 1;
            s.record((i + 1) as u8);
            Ok(s.values[i][at])
        }
    }

    struct Chains {
        s: Rc<RefCell<Script>>,
    }

    impl Timer for Chains {
        fn time(&mut self, levels: usize) -> Result<f64, Error> {
            let mut s = self.s.borrow_mut();
            s.record((100 + levels) as u8);
            if s.reject_level {
                return Err(Error::Backend("LevelRejected".to_string()));
            }
            let value = s.chains[s.chain_at][if levels == 1 { 0 } else { 1 }];
            if levels == 8 {
                s.chain_at += 1;
            }
            Ok(value)
        }
    }

    fn legacy_fastest(w: &mut Windows, i: usize) -> Result<f64, Error> {
        let mut best = f64::INFINITY;
        for j in 0..8 {
            let value = w.time(i)?;
            if j > 0 {
                best = best.min(value);
            }
        }
        Ok(best)
    }

    #[allow(clippy::needless_range_loop)] // upstream indexes verify by row r
    fn legacy(s: &Rc<RefCell<Script>>, raw: &mut Raw, keep: bool) -> Result<(), Error> {
        let mut w = Windows { s: Rc::clone(s) };
        let mut h = Chains { s: Rc::clone(s) };
        let mut chains = [f64::INFINITY; 2];
        for r in 1..ROWS + 1 {
            let value = legacy_fastest(&mut w, r - 1)?;
            raw.verify[r] = if keep {
                raw.verify[r].min(value)
            } else {
                value
            };
            for (levels, best) in [1usize, 8].iter().zip(chains.iter_mut()) {
                let t = h.time(*levels)?;
                *best = (*best).min(t);
            }
        }
        if !keep {
            raw.verify[0] = 0.0;
        }
        for _ in 0..2 {
            let mut steady = true;
            for r in 2..ROWS + 1 {
                if raw.verify[r] < raw.verify[r - 1] * (1.0 - 0.03) {
                    steady = false;
                    let left = legacy_fastest(&mut w, r - 2)?;
                    raw.verify[r - 1] = raw.verify[r - 1].min(left);
                    let right = legacy_fastest(&mut w, r - 1)?;
                    raw.verify[r] = raw.verify[r].min(right);
                }
            }
            if steady {
                break;
            }
        }
        let level = (chains[1] - chains[0]) / 7.0;
        raw.level = if keep { raw.level.min(level) } else { level };
        Ok(())
    }

    fn shared(s: &Rc<RefCell<Script>>, raw: &mut Raw, keep: bool) -> Result<(), Error> {
        let mut windows = Windows { s: Rc::clone(s) };
        let mut chains = cost_rule::ChainLevel::new(Chains { s: Rc::clone(s) });
        cost_rule::measure_widths(&mut windows, &mut chains, &mut raw.verify[1..], keep)?;
        if !keep {
            raw.verify[0] = 0.0;
        }
        cost_rule::smooth_serial(&mut windows, &mut raw.verify[1..])?;
        let level = chains.level();
        raw.level = if keep { raw.level.min(level) } else { level };
        Ok(())
    }

    fn equivalent(fixture: Script, initial: Raw, keep: bool) -> Result<(Script, Raw), Error> {
        let old = Rc::new(RefCell::new(fixture.clone()));
        let new = Rc::new(RefCell::new(fixture));
        let mut old_raw = initial;
        let mut new_raw = initial;
        legacy(&old, &mut old_raw, keep)?;
        shared(&new, &mut new_raw, keep)?;
        {
            let old_s = old.borrow();
            let new_s = new.borrow();
            assert_eq!(old_raw.verify, new_raw.verify);
            assert_eq!(old_raw.level, new_raw.level);
            assert_eq!(old_s.calls, new_s.calls);
            assert_eq!(&old_s.events[..old_s.count], &new_s.events[..new_s.count]);
        }
        let script = new.borrow().clone();
        Ok((script, new_raw))
    }

    /// Upstream: `cuda_cost_rule_test.zig:110  test "CUDA initial pass keeps
    /// seven timed minima and interleaves one then eight levels"`.
    #[test]
    fn initial_pass_keeps_seven_timed_minima_and_interleaves_one_then_eight_levels() {
        let (script, raw) = equivalent(
            Script::init([10.0, 20.0, 30.0], [10.0, 20.0, 30.0]),
            Raw {
                verify: [123.0; ROWS + 1],
                level: 0.0,
            },
            false,
        )
        .unwrap();
        assert_eq!(raw.verify, [0.0, 10.0, 20.0, 30.0]);
        assert_eq!(raw.level, 9.0 / 7.0);
        assert!(raw.level != 1.0);
        for i in 0..ROWS {
            let start = i * 10;
            for event in &script.events[start..start + 8] {
                assert_eq!(*event, (i + 1) as u8);
            }
            assert_eq!(&script.events[start + 8..start + 10], &[101, 108]);
        }
    }

    /// Upstream: `cuda_cost_rule_test.zig:122  test "CUDA retry retains
    /// per-width and level minima, including verify index zero"`.
    #[test]
    fn retry_retains_per_width_and_level_minima_including_verify_index_zero() {
        let mut fixture = Script::init([12.0, 18.0, 40.0], [12.0, 18.0, 40.0]);
        fixture.chains = [[2.0, 19.0], [4.0, 18.0], [3.0, 20.0]];
        let (_, raw) = equivalent(
            fixture,
            Raw {
                verify: [123.0, 10.0, 20.0, 30.0],
                level: 1.0,
            },
            true,
        )
        .unwrap();
        assert_eq!(raw.verify, [123.0, 10.0, 18.0, 30.0]);
        assert_eq!(raw.level, 1.0);
        let mut faster_fixture = Script::init([9.0, 18.0, 30.0], [9.0, 18.0, 30.0]);
        faster_fixture.chains = [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]];
        let (_, faster) = equivalent(faster_fixture, raw, true).unwrap();
        assert_eq!(faster.level, 3.0 / 7.0);
    }

    /// Upstream: `cuda_cost_rule_test.zig:134  test "CUDA dip retiming matches
    /// the legacy loop without resampling levels"`.
    #[test]
    fn dip_retiming_matches_the_legacy_loop_without_resampling_levels() {
        let (corrected, corrected_raw) = equivalent(
            Script::init([10.0, 8.0, 12.0], [7.0, 8.0, 12.0]),
            Raw::default(),
            false,
        )
        .unwrap();
        assert_eq!(corrected_raw.verify, [0.0, 7.0, 8.0, 12.0]);
        assert_eq!(corrected.calls, [16, 16, 8]);
        assert_eq!(corrected.chain_at, ROWS);
        let (persistent, _) = equivalent(
            Script::init([10.0, 8.0, 6.0], [10.0, 8.0, 6.0]),
            Raw::default(),
            false,
        )
        .unwrap();
        assert_eq!(persistent.calls, [24, 40, 24]);
        assert_eq!(persistent.chain_at, ROWS);
    }

    /// Upstream: `cuda_cost_rule_test.zig:144  test "CUDA independent chain
    /// minima include a slow end stretch and propagate timer errors"`.
    #[test]
    fn independent_chain_minima_include_a_slow_end_stretch_and_propagate_timer_errors() {
        let mut fixture = Script::init([10.0, 20.0, 30.0], [10.0, 20.0, 30.0]);
        fixture.chains = [[1.0, 3.38], [1.2, 3.5], [2.0, 6.27]];
        let (_, raw) = equivalent(fixture.clone(), Raw::default(), false).unwrap();
        assert!((raw.level - 0.34).abs() < 0.000_000_1);
        fixture.reject_level = true;
        let rc = Rc::new(RefCell::new(fixture));
        let mut raw = Raw::default();
        assert_eq!(
            shared(&rc, &mut raw, false).unwrap_err(),
            Error::Backend("LevelRejected".to_string())
        );
    }

    /// Upstream: `cuda_cost_rule_test.zig:154  test "CUDA drift comparison
    /// preserves its zero-reference policy"`.
    #[test]
    fn drift_comparison_preserves_its_zero_reference_policy() {
        let pairs: [(f64, f64); 7] = [
            (0.0, 0.0),
            (1.0, 0.0),
            (10.0, 10.0),
            (11.5, 10.0),
            (11.6, 10.0),
            (-1.0, 0.0),
            (0.0, -1.0),
        ];
        for (ms, reference) in pairs {
            let old = (ms - reference).abs() > 0.15 * reference;
            assert_eq!(old, cost_rule::changed(ms, reference));
        }
        assert!(!cost_rule::changed(0.0, 0.0));
        assert!(cost_rule::drifted(&[0.0], &[0.0]));
    }
}

mod metal_cost_rule {
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicUsize, Ordering};

    use tensorfold_lanes::Error;
    use tensorfold_lanes::cost_cache::{self, Pod};
    use tensorfold_lanes::cost_rule::{self, Timer, warm_prices};

    #[derive(Default)]
    struct FakeGpuTimer {
        calls: usize,
        total: f64,
        slow: bool,
    }

    impl FakeGpuTimer {
        fn tick(&mut self, i: usize) -> f64 {
            let noisy = self.slow && self.calls >= 30 * 8 && self.calls < 31 * 8;
            let value = truth(i) * if noisy { 1.08 } else { 1.0 };
            self.calls += 1;
            self.total += value;
            value
        }
    }

    impl Timer for FakeGpuTimer {
        fn time(&mut self, i: usize) -> Result<f64, Error> {
            Ok(self.tick(i))
        }
    }

    impl warm_prices::Timer for FakeGpuTimer {
        type Error = Error;
        const READS_ELAPSED: bool = false;

        fn time(&mut self, i: usize) -> Result<f64, Self::Error> {
            Ok(self.tick(i))
        }
    }

    fn truth(i: usize) -> f64 {
        let width = i + 1;
        10.0 + 0.5 * width as f64
            + if width > 16 { 2.0 } else { 0.0 }
            + if width > 32 { 3.0 } else { 0.0 }
            + if width > 48 { 4.0 } else { 0.0 }
    }

    /// Upstream: `metal_cost_rule_test.zig:22  test "Metal window prices:
    /// interleaved minima survive one whole-width slow stretch"`.
    #[test]
    fn interleaved_minima_survive_one_whole_width_slow_stretch() {
        struct UnusedHeads;

        impl Timer for UnusedHeads {
            fn time(&mut self, _: usize) -> Result<f64, Error> {
                Err(Error::UnexpectedHead)
            }
        }

        let mut timer = FakeGpuTimer {
            slow: true,
            ..FakeGpuTimer::default()
        };
        let mut heads = UnusedHeads;
        let mut ms = [0.0f64; 64];
        cost_rule::measure(&mut timer, &mut heads, &mut ms, None, false).unwrap();
        cost_rule::smooth(&mut timer, &mut ms).unwrap();
        for (i, m) in ms.iter().enumerate() {
            let expected = truth(i);
            assert!((*m - expected).abs() <= 0.01 * expected.abs().max(m.abs()));
        }
        let mut baseline = 0.0;
        for i in 0..64 {
            baseline += 8.0 * truth(i);
        }
        assert!(timer.total <= baseline * 1.2);
    }

    /// Upstream: `metal_cost_rule_test.zig:34  test "Metal window prices: a
    /// high outlier below the dip threshold is retimed and real tile steps
    /// survive"`.
    #[test]
    fn a_high_outlier_below_the_dip_threshold_is_retimed_and_real_tile_steps_survive() {
        let mut timer = FakeGpuTimer::default();
        let mut ms = [0.0f64; 64];
        for (i, m) in ms.iter_mut().enumerate() {
            *m = truth(i);
        }
        ms[8] *= 1.04;
        cost_rule::smooth(&mut timer, &mut ms).unwrap();
        for (i, m) in ms.iter().enumerate() {
            assert!((*m - truth(i)).abs() <= 1e-9);
        }
        for i in [16usize, 32, 48] {
            assert!(ms[i] > ms[i - 1] + 1.0);
        }
        assert!(timer.calls <= ms.len());
    }

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new() -> TempDir {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let path = std::env::temp_dir().join(format!(
                "tensorfold-lanes-cost-rule-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir_all(&path).expect("temp dir");
            TempDir { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    #[repr(transparent)]
    #[derive(Clone, Copy)]
    struct Table([f64; 64]);
    impl Pod for Table {}

    #[repr(transparent)]
    #[derive(Clone, Copy)]
    struct Cursor(u64);
    impl Pod for Cursor {}

    /// Upstream: `metal_cost_rule_test.zig:45  test "Metal window prices: a
    /// bad saved table heals across bounded warm loads without raising costs"`.
    #[test]
    fn a_bad_saved_table_heals_across_bounded_warm_loads_without_raising_costs() {
        let tmp = TempDir::new();
        let dir = tmp.path();
        let key = cost_cache::build_key(b"same-binary", &["same-shape"]);
        let cursor_key = cost_cache::build_key(&key, &["metal-heal-v1"]);
        let mut original = Table([0.0; 64]);
        let mut widths = [0u32; 64];
        for i in 0..64 {
            original.0[i] = truth(i) * 1.08;
            widths[i] = i as u32 + 1;
        }
        cost_cache::save_at(&key, &original, dir);
        let mut maximum_ms = 0.0f64;
        let mut maximum_reads = 0usize;
        for _ in 0..64 {
            let mut kept: Table = cost_cache::load_at(&key, dir).expect("kept table");
            let mut cursor = cost_cache::load_at::<Cursor>(&cursor_key, dir)
                .map(|c| c.0)
                .unwrap_or(0);
            let mut timer = FakeGpuTimer::default();
            let _ = cost_rule::heal_windows(&mut timer, &mut kept.0, &widths, &mut cursor).unwrap();
            for (m, before) in kept.0.iter().zip(original.0) {
                assert!(*m <= before);
            }
            assert!(timer.total <= 200.0);
            assert!(timer.calls <= 7);
            maximum_ms = maximum_ms.max(timer.total);
            maximum_reads = maximum_reads.max(timer.calls);
            cost_cache::save_at(&key, &kept, dir);
            cost_cache::save_at(&cursor_key, &Cursor(cursor), dir);
        }
        let healed: Table = cost_cache::load_at(&key, dir).expect("healed table");
        for (i, m) in healed.0.iter().enumerate() {
            let expected = truth(i);
            assert!((*m - expected).abs() <= 0.01 * expected.abs().max(m.abs()));
        }
        let cursor: Cursor = cost_cache::load_at(&cursor_key, dir).expect("cursor");
        assert_eq!(cursor.0, 64);
        let _ = (maximum_ms, maximum_reads);
    }

    /// Upstream: `metal_cost_rule_test.zig:84  test "Metal window prices:
    /// paired warm probes follow identical calls despite different clocks and
    /// saved state"`.
    #[test]
    fn paired_warm_probes_follow_identical_calls_despite_different_clocks_and_saved_state() {
        struct Wire {
            bits: Vec<bool>,
            at: usize,
            lead: bool,
        }

        impl warm_prices::Agree for Wire {
            type Error = std::convert::Infallible;

            fn decide(&mut self, mine: bool) -> Result<bool, Self::Error> {
                if self.lead {
                    self.bits.push(mine);
                    Ok(mine)
                } else {
                    let bit = self.bits[self.at];
                    self.at += 1;
                    Ok(bit)
                }
            }
        }

        struct Reads {
            calls: Vec<usize>,
            scale: f64,
        }

        impl warm_prices::Timer for Reads {
            type Error = std::convert::Infallible;

            fn time(&mut self, i: usize) -> Result<f64, Self::Error> {
                self.calls.push(i);
                Ok(truth(i) * self.scale)
            }
        }

        let mut wire = Wire {
            bits: Vec::new(),
            at: 0,
            lead: true,
        };
        let mut lead = Reads {
            calls: Vec::new(),
            scale: 1.0,
        };
        let mut peer = Reads {
            calls: Vec::new(),
            scale: 2.0,
        };
        let mut ms = [0.0f64; 64];
        let mut unused = [0.0f64; 64];
        let mut widths = [0u32; 64];
        for i in 0..64 {
            ms[i] = truth(i) * 1.08;
            widths[i] = i as u32 + 1;
        }
        let mut cursor = 31u64;
        let mut peer_cursor = 0u64;
        let _ =
            warm_prices::synced(&mut lead, &mut ms, &widths, &mut cursor, &mut wire, true).unwrap();
        wire.lead = false;
        let _ = warm_prices::synced(
            &mut peer,
            &mut unused,
            &widths,
            &mut peer_cursor,
            &mut wire,
            false,
        )
        .unwrap();
        assert_eq!(lead.calls, peer.calls);
        assert!(lead.calls.len() > 1);
        assert_eq!(wire.bits.len(), wire.at);
        assert_eq!(cursor, 32);
        assert_eq!(peer_cursor, 0);
    }

    /// Upstream: `metal_cost_rule_test.zig:133  test "Metal window prices:
    /// stateful Qwen cold timing restores the serial saved-table oracle"`.
    #[test]
    fn stateful_qwen_cold_timing_restores_the_serial_saved_table_oracle() {
        struct Stateful {
            calls: usize,
        }

        impl Timer for Stateful {
            fn time(&mut self, i: usize) -> Result<f64, Error> {
                let value = truth(i) + self.calls as f64;
                self.calls += 1;
                Ok(value)
            }
        }

        let mut timer = Stateful { calls: 0 };
        let mut ms = [0.0f64; 16];
        cost_rule::serial_windows(&mut timer, &mut ms).unwrap();
        let mut expected = [0.0f64; 16];
        for (i, m) in expected.iter_mut().enumerate() {
            *m = truth(i) + (8 * i + 1) as f64;
        }
        assert_eq!(ms, expected);
        assert_eq!(timer.calls, 16 * 8);
        let old_reference = [1.0f64; 16];
        assert!(cost_rule::drifted(&ms, &old_reference));
        cost_rule::again(&mut timer, &mut ms).unwrap();
        assert_eq!(ms, expected);
        assert_eq!(timer.calls, 2 * 16 * 8);
    }
}
