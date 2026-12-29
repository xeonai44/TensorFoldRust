//! Invalid copy-pricing inputs refuse or keep the unpriced width without moving
//! its backoff.
//!
//! Port of `zig/src/core/lanes/copy_edges_test.zig` (138 lines, 6 walks at
//! `:19`, `:31`, `:50`, `:71`, `:88`, `:107`). Labelled adaptations:
//! upstream mutates `cfg.max_copy` after constructing the engine through a raw
//! pointer; Rust's `Engine` borrows `&Config`, so the last walk closes that
//! engine scope and builds a second one over the same fake target with the
//! changed config (same observable state); `Rule` is built through `Rule::new`
//! and then its public fields (`copy_guard`, `family_costs`) are set as the
//! Zig test's struct literal does; and the empty event log is read through the
//! port-added `events::Log::len` accessor.

use tensorfold_lanes::backend::FixedClock;
use tensorfold_lanes::config::{Config, Cost, Model};
use tensorfold_lanes::copy_price;
use tensorfold_lanes::depth::{Constants, Rule, State, Who};
use tensorfold_lanes::engine::Engine;
use tensorfold_lanes::events::Log;
use tensorfold_lanes::fake::Fake;
use tensorfold_lanes::lone_copy;
use tensorfold_lanes::stream::{Spec, Stream};
use tensorfold_lanes::table::Table;

fn startup() -> Table {
    let mut t = Table::new();
    for width in 1..6i64 {
        t.put(width, 9.0 + width as f64);
    }
    t
}

fn rule(costs: *const Table) -> Rule {
    let mut r = Rule::new(
        Constants::default(),
        &[0.8],
        4,
        costs,
        costs,
        0.0,
        true,
        false,
        32,
    );
    r.copy_guard = true;
    r
}

fn who(state: &mut Option<State>) -> Who {
    Who {
        state,
        sampled: false,
        draft_room: 16,
        finished: false,
        forced: false,
        granted: None,
        gain: None,
        grant_short: false,
        lone: false,
        stream: None,
    }
}

#[test]
fn empty_chances_have_a_named_refusal_before_state_allocation() {
    let costs = startup();
    let mut r = rule(&costs);
    let mut state: Option<State> = None;
    for take in [false, true] {
        let w = who(&mut state);
        assert!(matches!(
            r.copy_rows(w, &[], 4, take),
            Err(tensorfold_lanes::Error::EmptyCopyChances)
        ));
    }
    assert!(state.is_none());
}

#[test]
fn inactive_empty_table_and_empty_offer_paths_keep_their_early_returns() {
    let costs = startup();
    let empty = Table::new();
    let mut r = rule(&costs);
    let mut state: Option<State> = None;
    assert_eq!(r.copy_rows(who(&mut state), &[], 0, true).unwrap(), 0);
    r.copy_guard = false;
    assert_eq!(r.copy_rows(who(&mut state), &[], 4, true).unwrap(), 4);
    r.copy_guard = true;
    r.family_costs = &empty as *const Table;
    assert_eq!(r.copy_rows(who(&mut state), &[], 4, true).unwrap(), 4);
    assert!(state.is_none());
}

#[test]
fn zero_and_non_finite_measured_costs_keep_the_offered_width_and_backoff() {
    let bad_costs = [0.0, -0.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN];
    for bad in bad_costs {
        for take in [false, true] {
            let costs = startup();
            let mut r = rule(&costs);
            let mut state: Option<State> = None;
            copy_price::observe_copy(&mut r, 1, bad, false, who(&mut state)).unwrap();
            {
                let st = state.as_mut().unwrap();
                st.copy_plain = Some(3);
                st.copy_wait = Some(16);
            }
            let rounds = state.as_ref().unwrap().copy_rounds;
            assert_eq!(
                r.copy_rows(who(&mut state), &[0.75], 4, take).unwrap(),
                4
            );
            let st = state.as_ref().unwrap();
            assert_eq!(st.copy_plain, Some(3));
            assert_eq!(st.copy_wait, Some(16));
            assert_eq!(st.copy_rounds, rounds);
        }
    }
}

#[test]
fn a_later_invalid_cost_also_falls_back_from_a_previously_priced_prefix() {
    let costs = startup();
    let mut r = rule(&costs);
    let mut state: Option<State> = None;
    copy_price::observe_copy(&mut r, 1, 5.0, false, who(&mut state)).unwrap();
    copy_price::observe_copy(&mut r, 2, f64::NAN, false, who(&mut state)).unwrap();
    {
        let st = state.as_mut().unwrap();
        st.copy_plain = Some(3);
        st.copy_wait = Some(16);
    }
    assert_eq!(
        r.copy_rows(who(&mut state), &[0.75], 4, true).unwrap(),
        4
    );
    let st = state.as_ref().unwrap();
    assert_eq!(st.copy_plain, Some(3));
    assert_eq!(st.copy_wait, Some(16));
}

#[test]
fn finite_prices_still_select_the_hand_priced_prefix_and_preserve_read_versus_take() {
    let costs = startup();
    let mut r = rule(&costs);
    let mut state: Option<State> = None;
    for (ms, width) in [5.0, 20.0, 50.0, 100.0].into_iter().zip(1..) {
        copy_price::observe_copy(&mut r, width, ms, false, who(&mut state)).unwrap();
    }
    {
        let st = state.as_mut().unwrap();
        st.copy_plain = Some(3);
        st.copy_wait = Some(16);
    }
    assert_eq!(
        r.copy_rows(who(&mut state), &[0.75], 4, false).unwrap(),
        1
    );
    {
        let st = state.as_ref().unwrap();
        assert_eq!(st.copy_plain, Some(3));
        assert_eq!(st.copy_wait, Some(16));
    }
    assert_eq!(
        r.copy_rows(who(&mut state), &[0.75], 4, true).unwrap(),
        1
    );
    let st = state.as_ref().unwrap();
    assert_eq!(st.copy_plain, Some(0));
    assert_eq!(st.copy_wait, Some(r.k.depth_probe_every));
}

#[test]
fn copies_off_performs_no_pricing_clock_read_allocation_trail_or_retention() {
    let forwards = [
        Cost { width: 1, ms: 10.0 },
        Cost { width: 2, ms: 11.0 },
    ];
    let mut cfg = Config::new(
        &Model {
            exact_width: 16,
            copy_guard: true,
            copy_drafts: false,
            window_costs: &forwards,
            ..Model::default()
        },
        16,
        15,
    )
    .unwrap();
    let mut target = Fake::new();
    let mut clock = FixedClock::default();
    let mut stream = Stream::init(Spec::new("copies-off", &[1, 2, 3], 16));
    stream.rounds = 2;
    {
        let mut e = Engine::init(&cfg, &mut target, &mut clock);
        e.log = Some(Log::new());
        assert!(cfg.copy_guard && cfg.max_copy == 0);
        assert!(!lone_copy::enabled(&e, &stream));
        // Safety: the stream is live and owned by this test.
        let sp: *mut Stream<'_> = &mut stream;
        lone_copy::time(&mut e, sp, tensorfold_lanes::windows::Kind::None, 1, None).unwrap();
        lone_copy::keep(&mut e, &stream);
        assert!(stream.depth.is_none() && !stream.prices_seeded);
        assert_eq!(e.log.as_ref().unwrap().len(), 0);
        for modes in &e.lone_kept {
            for kept in modes {
                assert!(kept.is_none());
            }
        }
    }
    assert_eq!(clock.calls, 0);
    cfg.max_copy = 1;
    {
        let e = Engine::init(&cfg, &mut target, &mut clock);
        assert!(lone_copy::enabled(&e, &stream));
    }
}
