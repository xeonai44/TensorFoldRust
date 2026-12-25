//! Live single-stream prices must charge an extra target tile only when its
//! accepted tokens repay it.
//!
//! Port of `zig/src/core/lanes/lone_costs_test.zig` (515 lines), all 16 tests.
//! The allocator arguments are gone; the test streams and engines are owned
//! values exactly like upstream's stack/arena fixtures.

use crate::backend::{Backend, Clock, Mark};
use crate::config::{Config, Cost, Model};
use crate::engine::Engine;
use crate::fake::Fake;
use crate::FixedClock;
use crate::lone_costs as own;
use crate::shape;
use crate::stream::{Reuse, Spec, Stream};
use crate::windows as win;
use crate::Sampling;
use std::ffi::c_void;

const A: &[u32] = &[3, 1, 4];

fn setup() -> Config {
    let costs: &'static [Cost] = Box::leak(Box::new([
        Cost { width: 1, ms: 80.0 },
        Cost { width: 16, ms: 80.0 },
        Cost { width: 17, ms: 81.0 },
        Cost { width: 64, ms: 90.0 },
    ]));
    Config::new(
        &Model {
            exact_width: 64,
            mtp: true,
            speculate: true,
            speculate_early: false,
            drafts: 63,
            plain_guard: true,
            draft_probabilities: true,
            hidden_rows: true,
            batch_rows: 128,
            window_costs: costs,
            lone_cost_tile: 16,
            ..Model::default()
        },
        64,
        63,
    )
    .expect("the test config")
}

fn tail<'s>(
    stream: *mut Stream<'s>,
    position: u64,
    tokens: &'static [u32],
) -> win::Plan<'s> {
    win::Plan {
        stream,
        position,
        kind: win::Kind::Head,
        held: 0,
        cost_probe_rows: None,
        probe_rows: None,
        tokens,
        forced: &[],
        parents: None,
        branch_from: 0,
        tried: false,
        recalled: false,
        lanes: None,
        masks: &[],
        context_copy: false,
        copy_trusted: true,
        deferred_copy: &[],
        grammar_from: 0,
        graft_recalled: &[],
    }
}

fn observe(e: &mut Engine<'_>, drafts: i64, ms: f64, s: &mut Stream<'_>) {
    // Safety: the stream is live and owned by the test.
    let who = unsafe { win::who(s as *mut Stream<'_>) };
    e.rule.observe_cost(drafts, ms, false, Some(who)).unwrap();
}

fn selected(wide_ms: f64, alone: bool, timed: bool, neighbor_ms: Option<f64>) -> usize {
    let mut cfg = setup();
    cfg.timed = timed;
    let mut target = Fake::new();
    let mut clock = FixedClock::default();
    let mut e = Engine::init(&cfg, &mut target, &mut clock);
    e.alone = alone;
    let mut s = Stream::init(Spec::new("own-width", A, 128));
    // Near-certain prefixes are synthetic controls; the two round prices are
    // supplied timing witnesses.
    {
        let who = unsafe { win::who(&mut s as *mut Stream<'_>) };
        let _ = e.rule.rates(who).unwrap();
    }
    s.depth.as_mut().unwrap().p.fill(0.99);
    observe(&mut e, 15, 94.5, &mut s);
    observe(&mut e, 16, wide_ms, &mut s);
    if let Some(ms) = neighbor_ms {
        let mut other = Stream::init(Spec::new("neighbor", &[7], 128));
        observe(&mut e, 16, ms, &mut other);
    }
    let tokens: &'static [u32] = Box::leak(vec![7u32; 16].into_boxed_slice());
    let mut plans = [win::Plan {
        stream: &mut s,
        position: 3,
        kind: win::Kind::Head,
        held: 0,
        cost_probe_rows: None,
        probe_rows: None,
        tokens,
        forced: &[],
        parents: None,
        branch_from: 0,
        tried: false,
        recalled: false,
        lanes: None,
        masks: &[],
        context_copy: false,
        copy_trusted: true,
        deferred_copy: &[],
        grammar_from: 0,
        graft_recalled: &[],
    }];
    win::allocate(&mut e, &mut plans).unwrap();
    plans[0].count()
}

/// Upstream: `lone_costs_test.zig:39  test "lone price: a marginal second tile
/// loses on actual round time, but wins when it pays"`.
#[test]
fn a_marginal_second_tile_loses_on_actual_round_time_but_wins_when_it_pays() {
    assert_eq!(selected(107.5, true, true, None), 15);
    assert_eq!(selected(95.0, true, true, None), 16);
}

/// Upstream: `lone_costs_test.zig:42  test "lone price: another stream's
/// measurements cannot change this stream's width"`.
#[test]
fn another_streams_measurements_cannot_change_this_streams_width() {
    assert_eq!(selected(107.5, true, true, Some(1.0)), 15);
    assert_eq!(selected(107.5, true, true, Some(1000.0)), 15);
}

/// Upstream: `lone_costs_test.zig:47  test "lone price: untimed and shared
/// allocation retain the startup cost policy"`.
#[test]
fn untimed_and_shared_allocation_retain_the_startup_cost_policy() {
    assert_eq!(selected(107.5, false, true, None), 16);
    assert_eq!(selected(107.5, true, false, None), 16);
}

/// Upstream: `lone_costs_test.zig:55  test "lone price: unseen widths retain
/// measured tile jumps and full rounds are not charged twice"`.
#[test]
fn unseen_widths_retain_measured_tile_jumps_and_full_rounds_are_not_charged_twice() {
    let mut startup = crate::table::Table::new();
    let mut samples = crate::table::Table::new();
    startup.put(15, 80.0);
    startup.put(16, 80.0);
    startup.put(17, 100.0);
    samples.put(15, 94.5);
    assert_eq!(own::estimate(&startup, &samples, 16, 200.0), Some(94.5));
    assert_eq!(own::estimate(&startup, &samples, 15, 200.0), Some(94.5));
    assert_eq!(own::estimate(&startup, &samples, 17, 200.0), Some(114.5));
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        samples.put(16, bad);
        assert_eq!(own::estimate(&startup, &samples, 17, 200.0), Some(114.5));
    }
}

/// Upstream: `lone_costs_test.zig:73  test "lone price: with enough widths
/// sampled one noisy timing does not move its neighbours' prices"`.
#[test]
fn with_enough_widths_sampled_one_noisy_timing_does_not_move_its_neighbours_prices() {
    let mut startup = crate::table::Table::new();
    let mut samples = crate::table::Table::new();
    for rows in 1..11 {
        startup.put(rows, 36.0 + 0.5 * rows as f64);
    }
    // samples are keyed by drafts: 1, 5 and 8 (2, 6 and 9 rows) are 2 ms over
    // the startup model, the 5-draft one 5 ms
    samples.put(1, 39.0);
    samples.put(5, 44.0);
    samples.put(8, 42.5);
    assert!(own::price_of(&startup, &samples, 6, 0.0, true).unwrap() < 43.0);
    assert!(own::price_of(&startup, &samples, 7, 0.0, true).unwrap() < 43.0);
    // without the line a width keeps its own time and its neighbour the nearest
    // one's
    assert_eq!(own::price_of(&startup, &samples, 6, 0.0, false), Some(44.0));
    assert_eq!(own::price_of(&startup, &samples, 7, 0.0, false), Some(44.5));
    // two samples keep each width's own time
    samples.clear_slot(8);
    assert_eq!(own::price_of(&startup, &samples, 6, 0.0, true), Some(44.0));
}

/// Upstream: `lone_costs_test.zig:90  test "lone price: tile probes are
/// bounded, respect available rows, and stop after calibration"`.
#[test]
fn tile_probes_are_bounded_respect_available_rows_and_stop_after_calibration() {
    let cfg = setup();
    let mut target = Fake::new();
    let mut clock = FixedClock::default();
    let mut e = Engine::init(&cfg, &mut target, &mut clock);
    let mut s = Stream::init(Spec::new("probe-widths", &[3], 128));
    let tokens: &'static [u32] = Box::leak(vec![7u32; 63].into_boxed_slice());
    let mut p = tail(&mut s, 1, tokens);
    // The plan borrows the stream; drive the probe through raw stream fields
    // exactly as upstream's pointer call does.
    for count in [0u32, 15, 31, 47, 63] {
        // 8 rounds: the first deadline (cost_probe_after) and the default
        // Cooldown.spacing, so a width is owed
        let token_slice: &'static [u32] = Box::leak(vec![7u32; 63].into_boxed_slice());
        p.tokens = token_slice;
        unsafe {
            (*p.stream).rounds += 8;
        }
        let got = own::probe(&e, &p, None);
        assert_eq!(got, Some(count));
        observe(&mut e, i64::from(count), 100.0, unsafe { &mut *p.stream });
        own::observe(unsafe { &mut *p.stream }, Some(count + 1), count as usize + 1, 100.0);
        unsafe {
            (*p.stream).rounds += 1;
        }
        assert_eq!(own::probe(&e, &p, None), None);
        unsafe {
            (*p.stream).rounds -= 1;
        }
    }
    // 8 more rounds: the walk 1, 16, 32, 48, 64 is sampled, so null means
    // nothing is owed
    unsafe {
        (*p.stream).rounds += 8;
    }
    assert_eq!(own::probe(&e, &p, None), None);
    p.tokens = &tokens[..16];
    assert_eq!(own::probe(&e, &p, None), Some(16));
    observe(&mut e, 16, 100.0, unsafe { &mut *p.stream });
    own::observe(unsafe { &mut *p.stream }, Some(17), 17, 100.0);
    // 8 rounds is the default Cooldown.spacing: past it, null means nothing is
    // owed, not a cooldown running
    unsafe {
        (*p.stream).rounds += 8;
    }
    assert_eq!(own::probe(&e, &p, None), None);
}

struct WidthClock {
    target: *mut Fake,
}

impl Clock for WidthClock {
    fn start(&mut self) {}
    fn elapsed_ms(&mut self, _: Mark) -> f64 {
        // Safety: the target outlives the engine and is only read here.
        let rows = unsafe { (*self.target).last_rows };
        if rows <= 16 { 94.5 } else { 107.5 }
    }
}

fn emitted(
    drafted: bool,
    live: bool,
    cohort: usize,
    seed: Option<u64>,
    restored: usize,
) -> Vec<Vec<u32>> {
    let mut cfg = setup();
    cfg.lone_cost_tile = if live { 16 } else { 0 };
    let mut target = Fake::new();
    let prompt = [3u32, 1, 4, 1, 5, 9, 2, 6, 5];
    let mut saved_ptrs: Vec<*mut Vec<u32>> = Vec::new();
    let mut saved_for_cohort: Vec<*mut Vec<u32>> = Vec::new();
    for _ in 0..cohort {
        let saved = if restored > 0 {
            let mut early = Box::new(Stream::init(Spec {
                eos: &[96],
                max_new: 1,
                ..Spec::new("early", &prompt[..restored], 1)
            }));
            target.prefill(&mut *early).unwrap();
            let saved = unsafe { target.save_for_test(&mut *early, restored as u32) }.unwrap();
            target.release(&mut *early);
            saved_ptrs.push(saved);
            saved
        } else {
            std::ptr::null_mut()
        };
        saved_for_cohort.push(saved);
    }
    let mut clock = WidthClock {
        target: &mut target as *mut Fake,
    };
    let mut e = Engine::init(&cfg, &mut target, &mut clock);
    let mut streams: Vec<Box<Stream<'_>>> = Vec::new();
    for (i, saved) in saved_for_cohort.into_iter().enumerate() {
        let sampling = seed.map(|k| Sampling {
            seed: k + i as u64,
            temperature: 0.8,
            ..Sampling::default()
        });
        let stream = Box::new(Stream::init(Spec {
            id: "equal-widths",
            prompt: &prompt,
            max_new: 96,
            drafts: drafted,
            sampling,
            reuse: Reuse {
                saved: saved as *mut c_void,
                at: restored as u32,
                ..Reuse::default()
            },
            ..Spec::new("equal-widths", &prompt, 96)
        }));
        streams.push(stream);
    }
    for s in streams.iter_mut() {
        unsafe { e.add_stream(&mut **s) }.unwrap();
    }
    let mut steps = 0usize;
    let mut learned = false;
    let mut scheduled = false;
    while e.active_count() > 0 && steps < 4096 {
        e.step().unwrap();
        steps += 1;
        for s in &streams {
            scheduled = scheduled || s.cost_probe_after > 8;
            if let Some(state) = &s.depth {
                if let Some(ms) = &state.ms {
                    learned = learned || !ms.is_empty();
                }
            }
        }
    }
    if drafted && live && cohort == 1 {
        assert!(learned);
        assert!(scheduled);
    }
    assert_eq!(e.active_count(), 0);
    let out: Vec<Vec<u32>> = streams.iter().map(|s| s.emitted().to_vec()).collect();
    drop(e);
    drop(streams);
    for saved in saved_ptrs {
        unsafe { target.drop_saved(saved) };
    }
    out
}

/// Upstream: `lone_costs_test.zig:190  test "lone price: changing widths keeps
/// drafted, plain, resumed, fresh and concurrent outputs exact"`.
#[test]
fn changing_widths_keeps_drafted_plain_resumed_fresh_and_concurrent_outputs_exact() {
    for seed in [None, Some(41)] {
        for live in [false, true] {
            for restored in [0usize, 5] {
                for cohort in [1usize, 2, 4] {
                    let actual = emitted(true, live, cohort, seed, restored);
                    for (i, tokens) in actual.iter().enumerate() {
                        let plain = emitted(false, false, 1, seed.map(|k| k + i as u64), 0);
                        assert_eq!(&plain[0], tokens, "{seed:?} {live} {restored} {cohort} {i}");
                    }
                }
            }
        }
    }
}

/// Upstream: `lone_costs_test.zig:207  test "lone price: an explicit head-lane
/// shape and confidence override keep their own policy"`.
#[test]
fn an_explicit_head_lane_shape_and_confidence_override_keep_their_own_policy() {
    let cfg = setup();
    let mut target = Fake::new();
    let mut clock = FixedClock::default();
    let mut e = Engine::init(&cfg, &mut target, &mut clock);
    e.alone = true;
    let mut s = Stream::init(Spec::new("owned-policy", &[3], 128));
    let tokens: &'static [u32] = Box::leak(vec![7u32].into_boxed_slice());
    let mut p = tail(&mut s, 1, tokens);
    assert!(own::enabled(&e, &p));
    let l = shape::best(&shape::Odds::new(shape::START_ODDS, shape::START_WEIGHT), 4, 4);
    p.lanes = Some(&l as *const shape::Shape);
    assert!(!own::enabled(&e, &p));
    p.lanes = None;
    assert!(own::enabled(&e, &p));
    // The confidence override is a config field; a fresh config pins the same
    // policy assertion (upstream mutates its pointer-backed config in place).
    let mut cfg2 = setup();
    cfg2.draft_confidence = Some(0.7);
    let mut target2 = Fake::new();
    let mut clock2 = FixedClock::default();
    let e2 = Engine::init(&cfg2, &mut target2, &mut clock2);
    let mut s2 = Stream::init(Spec::new("owned-policy-2", &[3], 128));
    let p2 = tail(&mut s2, 1, tokens);
    assert!(!own::enabled(&e2, &p2));
}

/// Upstream: `lone_costs_test.zig:225  test "lone price: varying offers cannot
/// phase-lock a profitable unseen width out of calibration"`.
#[test]
fn varying_offers_cannot_phase_lock_a_profitable_unseen_width_out_of_calibration() {
    let mut cfg = setup();
    for rows in 1..65 {
        cfg.shared_costs
            .put(rows, if rows <= 16 { 10.0 } else { 32.0 });
    }
    let mut target = Fake::new();
    let mut clock = FixedClock::default();
    let mut e = Engine::init(&cfg, &mut target, &mut clock);
    e.alone = true;
    let mut s = Stream::init(Spec::new("variable-offers", &[3], 8192));
    {
        let who = unsafe { win::who(&mut s as *mut Stream<'_>) };
        let _ = e.rule.rates(who).unwrap();
    }
    s.depth.as_mut().unwrap().p.fill(1.0);
    observe(&mut e, 0, 20.0, &mut s);
    observe(&mut e, 15, 20.0, &mut s);
    let tokens: &'static [u32] = Box::leak(vec![7u32; 31].into_boxed_slice());
    let mut wide_offers: usize = 0;
    let mut wide_trials: usize = 0;
    for completed in 1..129usize {
        s.rounds = completed as u64;
        let rows: usize = if completed % 8 == 0 { 16 } else { 32 };
        wide_offers += usize::from(rows == 32);
        let mut plans = [win::Plan {
            stream: &mut s,
            position: 1,
            kind: win::Kind::Head,
            held: 0,
            cost_probe_rows: None,
            probe_rows: None,
            tokens: &tokens[..rows - 1],
            forced: &[],
            parents: None,
            branch_from: 0,
            tried: false,
            recalled: false,
            lanes: None,
            masks: &[],
            context_copy: false,
            copy_trusted: true,
            deferred_copy: &[],
            grammar_from: 0,
            graft_recalled: &[],
        }];
        win::allocate(&mut e, &mut plans).unwrap();
        let actual = plans[0].count() + 1;
        let cost_rows = plans[0].cost_probe_rows;
        wide_trials += usize::from(actual == 32);
        let ms = if actual == 32 { 35.0 } else { 20.0 };
        let who = unsafe { win::who(plans[0].stream) };
        e.rule
            .observe_cost((actual - 1) as i64, ms, false, Some(who))
            .unwrap();
        s.rounds += 1;
        own::observe(&mut s, cost_rows, actual, ms);
    }
    assert_eq!(wide_offers, 112);
    assert_eq!(wide_trials, 105);
    assert!(s.depth.as_ref().unwrap().ms.as_ref().unwrap().get(31).is_some());
}

/// Upstream: `lone_costs_test.zig:249  test "lone price: probe debt survives
/// short offers and unexecuted selections, then waits eight completed rounds"`.
#[test]
fn probe_debt_survives_short_offers_and_unexecuted_selections_then_waits_eight_completed_rounds() {
    let mut cfg = setup();
    for rows in 1..65 {
        cfg.shared_costs
            .put(rows, if rows <= 16 { 10.0 } else { 32.0 });
    }
    let mut target = Fake::new();
    let mut clock = FixedClock::default();
    let mut e = Engine::init(&cfg, &mut target, &mut clock);
    e.alone = true;
    let mut s = Stream::init(Spec::new("probe-debt", &[3], 8192));
    {
        let who = unsafe { win::who(&mut s as *mut Stream<'_>) };
        let _ = e.rule.rates(who).unwrap();
    }
    s.depth.as_mut().unwrap().p.fill(1.0);
    observe(&mut e, 0, 20.0, &mut s);
    observe(&mut e, 15, 20.0, &mut s);
    let tokens: &'static [u32] = Box::leak(vec![7u32; 47].into_boxed_slice());
    s.rounds = 8;
    let mut short = [win::Plan {
        stream: &mut s,
        position: 1,
        kind: win::Kind::Head,
        held: 0,
        cost_probe_rows: None,
        probe_rows: None,
        tokens: &tokens[..15],
        forced: &[],
        parents: None,
        branch_from: 0,
        tried: false,
        recalled: false,
        lanes: None,
        masks: &[],
        context_copy: false,
        copy_trusted: true,
        deferred_copy: &[],
        grammar_from: 0,
        graft_recalled: &[],
    }];
    win::allocate(&mut e, &mut short).unwrap();
    assert_eq!(short[0].cost_probe_rows, None);
    assert_eq!(s.cost_probe_after, 8);
    s.rounds = 9;
    let mut wide = [win::Plan {
        stream: &mut s,
        position: 1,
        kind: win::Kind::Head,
        held: 0,
        cost_probe_rows: None,
        probe_rows: None,
        tokens: &tokens[..31],
        forced: &[],
        parents: None,
        branch_from: 0,
        tried: false,
        recalled: false,
        lanes: None,
        masks: &[],
        context_copy: false,
        copy_trusted: true,
        deferred_copy: &[],
        grammar_from: 0,
        graft_recalled: &[],
    }];
    win::allocate(&mut e, &mut wide).unwrap();
    assert_eq!(wide[0].cost_probe_rows, Some(32));
    assert_eq!(s.cost_probe_after, 8);
    own::observe(&mut s, wide[0].cost_probe_rows, 16, 20.0);
    assert_eq!(s.cost_probe_after, 8);
    observe(&mut e, 31, 35.0, &mut s);
    s.rounds = 10;
    own::observe(&mut s, wide[0].cost_probe_rows, 32, 35.0);
    assert_eq!(s.cost_probe_after, 18);
    let next = tail(&mut s, 1, tokens);
    s.rounds = 17;
    assert_eq!(own::probe(&e, &next, None), None);
    s.rounds = 18;
    assert_eq!(own::probe(&e, &next, None), Some(47));
    own::observe(unsafe { &mut *next.stream }, None, 48, 100.0);
    assert_eq!(s.cost_probe_after, 18);
}

fn measured(e: &mut Engine<'_>, s: &mut Stream<'_>, rounds: u64) {
    {
        let who = unsafe { win::who(s as *mut Stream<'_>) };
        let _ = e.rule.rates(who).unwrap();
    }
    observe(e, 15, 94.5, s);
    observe(e, 16, 107.5, s);
    s.rounds = rounds;
    s.cost_probe_after = rounds + 40;
    s.cost_probe_spacing = 64;
    s.cost_probes[16] = own::Cooldown {
        after: rounds + 100,
        spacing: 128,
        retry: true,
    };
}

/// Upstream: `lone_costs_test.zig:299  test "lone price: a finished lone
/// stream's prices and backed-off deadlines start the next stream"`.
#[test]
fn a_finished_lone_streams_prices_and_backed_off_deadlines_start_the_next_stream() {
    let cfg = setup();
    let mut target = Fake::new();
    let mut clock = FixedClock::default();
    let mut e = Engine::init(&cfg, &mut target, &mut clock);
    let mut done = Stream::init(Spec::new("done", A, 128));
    measured(&mut e, &mut done, 60);
    own::keep(&mut e.lone_kept[0][0], &done);
    let mut next = Stream::init(Spec::new("next", &[2, 7], 128));
    next.rounds = 2;
    {
        let who = unsafe { win::who(&mut next as *mut Stream<'_>) };
        let _ = e.rule.rates(who).unwrap();
    }
    own::seed(e.lone_kept[0][0].as_ref(), &mut next);
    let ms = next.depth.as_ref().unwrap().ms.as_ref().unwrap();
    assert_eq!(ms.get(15), Some(94.5));
    assert_eq!(ms.get(16), Some(107.5));
    assert_eq!(next.cost_probe_after, 42);
    assert_eq!(next.cost_probe_spacing, 64);
    assert_eq!(next.cost_probes[16].after, 102);
    assert_eq!(next.cost_probes[16].spacing, 128);
    assert!(next.cost_probes[16].retry);
}

/// Upstream: `lone_costs_test.zig:318  test "lone price: a stream that shared a
/// round leaves nothing, and a priced stream keeps its own"`.
#[test]
fn a_stream_that_shared_a_round_leaves_nothing_and_a_priced_stream_keeps_its_own() {
    let cfg = setup();
    let mut target = Fake::new();
    let mut clock = FixedClock::default();
    let mut e = Engine::init(&cfg, &mut target, &mut clock);
    let mut shared = Stream::init(Spec::new("shared", &[1], 128));
    measured(&mut e, &mut shared, 30);
    shared.shared_round = true;
    own::keep(&mut e.lone_kept[0][0], &shared);
    assert!(e.lone_kept[0][0].is_none());
    shared.shared_round = false;
    own::keep(&mut e.lone_kept[0][0], &shared);
    let mut priced = Stream::init(Spec::new("priced", &[2], 128));
    {
        let who = unsafe { win::who(&mut priced as *mut Stream<'_>) };
        let _ = e.rule.rates(who).unwrap();
    }
    observe(&mut e, 15, 70.0, &mut priced);
    own::seed(e.lone_kept[0][0].as_ref(), &mut priced);
    let ms = priced.depth.as_ref().unwrap().ms.as_ref().unwrap();
    assert_eq!(ms.get(15), Some(70.0));
    assert_eq!(ms.get(16), None);
    assert_eq!(priced.cost_probe_after, 8);
}

/// Upstream: `lone_costs_test.zig:339  test "lone price: a long prompt's
/// calibration starts only long streams, and leaves a short one's in place"`.
#[test]
fn a_long_prompts_calibration_starts_only_long_streams_and_leaves_a_shorts_in_place() {
    let cfg = setup();
    let mut target = Fake::new();
    let mut clock = FixedClock::default();
    let mut e = Engine::init(&cfg, &mut target, &mut clock);
    let mut short = Stream::init(Spec::new("short", A, 128));
    measured(&mut e, &mut short, 60);
    own::keep(own::slot(&mut e.lone_kept, &short), &short);
    // a 200,000-token prompt: its wide rounds timed slow, and its losing tile
    // probe backed off far past a short reply
    let prompt: &'static [u32] = Box::leak(vec![5u32; 200_000].into_boxed_slice());
    let mut long = Stream::init(Spec::new("long", prompt, 128));
    {
        let who = unsafe { win::who(&mut long as *mut Stream<'_>) };
        let _ = e.rule.rates(who).unwrap();
    }
    observe(&mut e, 15, 94.5, &mut long);
    observe(&mut e, 16, 400.0, &mut long);
    long.rounds = 60;
    long.cost_probes[16] = own::Cooldown {
        after: 5000,
        spacing: 4096,
        retry: true,
    };
    own::keep(own::slot(&mut e.lone_kept, &long), &long);
    assert_eq!(own::band(3), 0);
    assert_eq!(own::band(200_000), 5);
    let mut next = Stream::init(Spec::new("next", &[2, 7], 128));
    {
        let who = unsafe { win::who(&mut next as *mut Stream<'_>) };
        let _ = e.rule.rates(who).unwrap();
    }
    own::seed(own::slot(&mut e.lone_kept, &next).as_ref(), &mut next);
    assert_eq!(next.depth.as_ref().unwrap().ms.as_ref().unwrap().get(16), Some(107.5));
    assert_eq!(next.cost_probes[16].after, 100);
    let mut later = Stream::init(Spec::new("later", prompt, 128));
    {
        let who = unsafe { win::who(&mut later as *mut Stream<'_>) };
        let _ = e.rule.rates(who).unwrap();
    }
    own::seed(own::slot(&mut e.lone_kept, &later).as_ref(), &mut later);
    assert_eq!(later.depth.as_ref().unwrap().ms.as_ref().unwrap().get(16), Some(400.0));
}

/// Upstream: `lone_costs_test.zig:369  test "lone price: deadlines a run of
/// streams backed off start the next stream at most carry_most rounds out"`.
#[test]
fn deadlines_a_run_of_streams_backed_off_start_the_next_stream_at_most_carry_most_rounds_out() {
    let cfg = setup();
    let mut target = Fake::new();
    let mut clock = FixedClock::default();
    let mut e = Engine::init(&cfg, &mut target, &mut clock);
    let mut done = Stream::init(Spec::new("done", A, 128));
    measured(&mut e, &mut done, 60);
    // a long run's losing one-row trials: each doubled the spacing, and the
    // deadline sits far past any reply
    done.cost_probe_after = 60 + (1 << 20);
    done.cost_probe_spacing = 1 << 20;
    done.cost_probes[16] = own::Cooldown {
        after: 60 + (1 << 21),
        spacing: 1 << 21,
        retry: true,
    };
    own::keep(own::slot(&mut e.lone_kept, &done), &done);
    let mut next = Stream::init(Spec::new("next", &[2, 7], 128));
    next.rounds = 2;
    {
        let who = unsafe { win::who(&mut next as *mut Stream<'_>) };
        let _ = e.rule.rates(who).unwrap();
    }
    own::seed(own::slot(&mut e.lone_kept, &next).as_ref(), &mut next);
    assert_eq!(next.depth.as_ref().unwrap().ms.as_ref().unwrap().get(16), Some(107.5));
    assert_eq!(next.cost_probe_after, 2 + own::CARRY_MOST);
    assert_eq!(next.cost_probe_spacing, own::CARRY_MOST);
    assert_eq!(next.cost_probes[16].after, 2 + own::CARRY_MOST);
    assert_eq!(next.cost_probes[16].spacing, own::CARRY_MOST);
}

/// Upstream: `lone_costs_test.zig:388  test "lone price: without plain_guard no
/// probe asks for a round with no draft, and a lone round is priced by its own
/// times"`.
#[test]
fn without_plain_guard_no_probe_asks_for_a_round_with_no_draft_and_a_lone_round_is_priced_by_its_own_times() {
    let mut cfg = setup();
    cfg.plain_guard = false;
    cfg.lone_cost_tile = 4;
    let mut target = Fake::new();
    let mut clock = FixedClock::default();
    let mut e = Engine::init(&cfg, &mut target, &mut clock);
    e.alone = true;
    let mut s = Stream::init(Spec::new("no-plain", &[3], 128));
    let tokens: &'static [u32] = Box::leak(vec![7u32; 15].into_boxed_slice());
    let p = tail(&mut s, 1, tokens);
    // the engine keeps shared pricing without plain_guard; a backend marks its
    // lone rounds and probes by itself
    assert!(!own::enabled(&e, &p));
    let mut w = unsafe { win::who(p.stream) };
    w.lone = true;
    // 8 rounds is the first deadline, as for a stream's cost_probe_after and
    // every Cooldown
    unsafe {
        (*p.stream).rounds += 8;
    }
    for drafts in [1u32, 5, 9, 13, 15] {
        unsafe {
            (*p.stream).rounds += 8;
        }
        assert_eq!(own::probe(&e, &p, None), Some(drafts));
        e.rule.observe_cost(i64::from(drafts), 100.0, false, Some(w)).unwrap();
        own::observe(unsafe { &mut *p.stream }, Some(drafts + 1), drafts as usize + 1, 100.0);
    }
    let sref = unsafe { &*p.stream };
    assert_eq!(sref.depth.as_ref().unwrap().ms.as_ref().unwrap().get(15), Some(100.0));
    assert!(e.rule.greedy_ms.is_empty()); // the shared rounds' table is left alone
    // 8 rounds is the default Cooldown.spacing: past it, null means nothing is
    // owed, not a cooldown running
    unsafe {
        (*p.stream).rounds += 8;
    }
    assert_eq!(own::probe(&e, &p, None), None);
}

/// Upstream: `lone_costs_test.zig:421  test "lone price: a sampled width no
/// retry can make win is not retried, an unsampled one is still calibrated"`.
#[test]
fn a_sampled_width_no_retry_can_make_win_is_not_retried_and_an_unsampled_one_is_still_calibrated() {
    let mut cfg = setup();
    cfg.plain_guard = false;
    cfg.lone_cost_tile = 4;
    let mut target = Fake::new();
    let mut clock = FixedClock::default();
    let mut e = Engine::init(&cfg, &mut target, &mut clock);
    e.alone = true;
    let mut s = Stream::init(Spec::new("hopeless-retry", &[3], 128));
    let tokens: &'static [u32] = Box::leak(vec![7u32; 15].into_boxed_slice());
    let p = tail(&mut s, 1, tokens);
    // a chain of drafts each 90 % likely under its parent; a round takes 34 ms
    // and 0.45 ms more a draft
    let mut chances = [0.0f64; 15];
    let mut chain: f64 = 1.0;
    for c in &mut chances {
        chain *= 0.9;
        *c = chain;
    }
    let mut w = unsafe { win::who(p.stream) };
    w.lone = true;
    for drafts in 1..16usize {
        let ms = 34.0 + 0.45 * drafts as f64;
        e.rule
            .observe_cost(drafts as i64, ms, false, Some(w))
            .unwrap();
        own::observe(unsafe { &mut *p.stream }, Some(drafts as u32 + 1), drafts + 1, ms);
    }
    let mut widest: f64 = 1.0;
    for &c in &chances {
        widest += c;
    }
    let ms15 = unsafe {
        (*p.stream)
            .depth
            .as_ref()
            .unwrap()
            .ms
            .as_ref()
            .unwrap()
            .get(15)
            .unwrap()
    };
    let bar = own::Bar {
        chances: &chances,
        rate: widest / ms15,
    };
    unsafe {
        (*p.stream).rounds = 64;
        (*p.stream).cost_probe_after = 0;
        for cd in (*p.stream).cost_probes.iter_mut() {
            *cd = own::Cooldown {
                after: 0,
                spacing: 8,
                retry: true,
            };
        }
    }
    // every retry is due: the rule alone asks for the narrowest, the bar skips
    // 1, 5 and 9 drafts (no time repays them)
    assert_eq!(own::probe(&e, &p, None), Some(1));
    assert_eq!(own::probe(&e, &p, Some(&bar)), Some(13));
    // a width never timed is still calibrated first, however its tokens look
    unsafe {
        (*p.stream)
            .depth
            .as_mut()
            .unwrap()
            .ms
            .as_mut()
            .unwrap()
            .clear_slot(1);
    }
    assert_eq!(own::probe(&e, &p, Some(&bar)), Some(1));
}
