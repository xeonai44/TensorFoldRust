//! A lone stream chains up to a model's most drafts while shared rounds keep
//! the model's shared cap.
//!
//! Port of `zig/src/core/lanes/deep_chain_test.zig` (172 lines, 7 walks at
//! `:34`, `:48`, `:64`, `:80`, `:96`, `:120`, `:150`). Labelled adaptations:
//! Zig's `?depth.State` is Rust's `Option<State>` (dropped automatically, no
//! `deinit`); the `Probe` callback is an `unsafe fn` matching `depth::Probe`;
//! upstream sets `r.prior = &low` by slice assignment and Rust assigns
//! `r.prior = low.to_vec()`; the engine walks hold boxed streams because
//! `shared_drafts::budgets` and `first_depth` take raw stream pointers.

use std::ffi::c_void;

use crate::backend::FixedClock;
use crate::config::{Config, Model};
use crate::depth::{Constants, Probe, Rule, State, Who};
use crate::engine::{Engine, OpenReach};
use crate::fake::Fake;
use crate::shared_drafts;
use crate::stream::{Spec, Stream};
use crate::table::Table;
use crate::windows::{Kind, Plan};

const HIGH: [f64; 7] = [0.95; 7];
const LOW: [f64; 7] = [0.5; 7];

unsafe fn no_copy(_: *mut c_void, _: *mut Who) -> bool {
    false
}

fn probe_ptr() -> Probe {
    Probe {
        ptr: std::ptr::null_mut(),
        copy: no_copy,
    }
}

fn rule(prior: &[f64], shared_cap: u32, empty: &Table) -> Rule {
    let mut r = Rule::new(
        Constants::default(),
        prior,
        7,
        empty as *const Table,
        empty as *const Table,
        0.0,
        false,
        false,
        16,
    );
    r.shared_cap = shared_cap;
    r
}

fn none_plan(stream: *mut Stream<'static>, position: u64) -> Plan<'static> {
    Plan {
        stream,
        position,
        kind: Kind::None,
        held: 0,
        cost_probe_rows: None,
        probe_rows: None,
        tokens: &[],
        forced: &[],
        parents: None,
        branch_from: 0,
        tried: false,
        recalled: false,
        lanes: None,
        masks: &[],
        context_copy: false,
        copy_trusted: false,
        deferred_copy: &[],
        grammar_from: 0,
        graft_recalled: &[],
    }
}

fn who(state: &mut Option<State>) -> Who {
    Who {
        state,
        sampled: false,
        draft_room: 100,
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
fn a_lone_stream_asks_for_most_drafts_on_a_high_first_draft_acceptance_and_stays_low_on_a_low_one() {
    let probe = probe_ptr();
    let empty = Table::new();
    let mut r = rule(&HIGH, 3, &empty);
    let mut s: Option<State> = None;
    assert_eq!(r.head_depth(&who(&mut s), None, probe).unwrap(), 7);
    r.prior = LOW.to_vec();
    let mut t: Option<State> = None;
    assert_eq!(r.head_depth(&who(&mut t), None, probe).unwrap(), 1);
}

#[test]
fn a_stream_with_one_token_left_drafts_none_through_the_head_rule_and_the_depth_rule_alike() {
    let probe = probe_ptr();
    let empty = Table::new();
    let mut r = rule(&HIGH, 3, &empty);
    let mut s: Option<State> = None;
    let mut w = who(&mut s);
    w.draft_room = 1;
    assert_eq!(r.head_depth(&w, None, probe).unwrap(), 0);
    assert_eq!(r.head_depth(&w, Some(3), probe).unwrap(), 0);
    assert_eq!(r.depth(w).unwrap(), 0);
    w.draft_room = 2;
    assert_eq!(r.head_depth(&w, None, probe).unwrap(), 1);
}

#[test]
fn streams_that_share_a_round_chain_at_most_the_shared_cap_each() {
    let probe = probe_ptr();
    let empty = Table::new();
    let mut r = rule(&HIGH, 3, &empty);
    let mut a: Option<State> = None;
    let mut b: Option<State> = None;
    let whos = [who(&mut a), who(&mut b)];
    let mut out = [0i64; 2];
    r.budgets(&whos, probe, false, &mut out).unwrap();
    assert!(out[0] > 0 && out[1] > 0);
    assert!(out[0] <= 3 && out[1] <= 3);
}

#[test]
fn a_zero_shared_cap_keeps_the_ladders_top_of_three_for_a_lone_stream_and_most_drafts_for_shared_budgets() {
    let probe = probe_ptr();
    let empty = Table::new();
    let mut r = rule(&HIGH, 0, &empty);
    let mut a: Option<State> = None;
    let mut b: Option<State> = None;
    assert_eq!(r.head_depth(&who(&mut a), None, probe).unwrap(), 3);
    let whos = [who(&mut a), who(&mut b)];
    let mut out = [0i64; 2];
    r.budgets(&whos, probe, false, &mut out).unwrap();
    assert!(out[0] > 3 || out[1] > 3);
}

#[test]
fn under_a_confidence_floor_or_node_probabilities_a_shared_round_chains_at_most_the_cap() {
    let probe = probe_ptr();
    for (floor, granted) in [(Some(0.5), false), (None, false), (None, true)] {
        for cap in [3u32, 0] {
            let empty = Table::new();
            let mut r = rule(&HIGH, cap, &empty);
            r.node_probabilities = true;
            r.confidence_floor = floor;
            r.granted_depth = granted;
            let mut a: Option<State> = None;
            let mut b: Option<State> = None;
            assert_eq!(r.head_depth(&who(&mut a), None, probe).unwrap(), 7);
            let whos = [who(&mut a), who(&mut b)];
            let mut out = [0i64; 2];
            r.budgets(&whos, probe, false, &mut out).unwrap();
            let want = if cap == 0 { 7 } else { 3 };
            assert_eq!(out, [want, want]);
        }
    }
}

#[test]
fn allocated_shared_rows_granted_or_not_reserve_at_most_the_shared_cap_a_stream() {
    for granted in [false, true] {
        for cap in [3u32, 0] {
            let cfg = Config::new(
                &Model {
                    exact_width: 8,
                    drafts: 7,
                    shared_mtp_cap: cap,
                    allocate_shared_drafts: true,
                    draft_probabilities: granted,
                    granted_depth: granted,
                    batch_rows: 16,
                    ..Model::default()
                },
                8,
                7,
            )
            .unwrap();
            let mut back = Fake::new();
            let mut clock = FixedClock::default();
            let mut e = Engine::init(&cfg, &mut back, &mut clock);
            let mut one = Box::new(Stream::init(Spec::new("one", &[7, 13, 29], 64)));
            let mut two = Box::new(Stream::init(Spec::new("two", &[7, 13, 29], 64)));
            one.draft_chances.extend(std::iter::repeat_n(1.0, 7));
            two.draft_chances.extend(std::iter::repeat_n(1.0, 7));
            let plans = [
                none_plan(&mut *one as *mut Stream<'static>, 0),
                none_plan(&mut *two as *mut Stream<'static>, 0),
            ];
            let mut out = [0i64; 2];
            shared_drafts::budgets(&mut e, &plans, &[0, 1], &mut out).unwrap();
            let want = if cap == 0 { 7 } else { 3 };
            assert_eq!(out, [want, want]);
        }
    }
}

#[test]
fn a_stream_that_opens_beside_a_live_one_takes_at_most_the_shared_cap_as_its_first_drafts() {
    for cap in [3u32, 0] {
        let cfg = Config::new(
            &Model {
                exact_width: 8,
                drafts: 7,
                shared_mtp_cap: cap,
                draft_probabilities: true,
                batch_rows: 16,
                ..Model::default()
            },
            8,
            7,
        )
        .unwrap();
        let mut back = Fake::new();
        let mut clock = FixedClock::default();
        let mut e = Engine::init(&cfg, &mut back, &mut clock);
        let mut live = Box::new(Stream::init(Spec::new("live", &[7, 13, 29], 64)));
        let mut new = Box::new(Stream::init(Spec::new("new", &[7, 13, 29], 64)));
        assert_eq!(
            e.first_depth(&mut *new, OpenReach::Head).unwrap(),
            7
        );
        e.live.push(&mut *live as *mut Stream<'_>);
        assert_eq!(
            e.first_depth(&mut *new, OpenReach::Head).unwrap(),
            if cap == 0 { 7 } else { 3 }
        );
        e.live.clear();
    }
}
