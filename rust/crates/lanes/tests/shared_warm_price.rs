//! A mixed round retains the legacy head-only rule until an independent
//! plain observation exists.
//!
//! Port of `zig/src/core/lanes/shared_warm_price_test.zig` (105 lines; 5 walks
//! at `:22`, `:37`, `:52`, `:99`, `:103`). All 5 walks are mirrored.
//!
//! Labelled adaptations: `Rule::new` replaces the field literal;
//! `r.k.hold_costs` is an owned `Vec` (it carries `Model.hold_costs` through
//! `Config::new`); `pay_holds_for`/`budgets_for` and boxed streams replace the
//! Zig allocator/array forms.

mod pricing_support;

use tensorfold_lanes::backend::FixedClock;
use tensorfold_lanes::config::{Config, Cost, Model};
use tensorfold_lanes::depth::{Constants, Rule, State, Who};
use tensorfold_lanes::engine::Engine;
use tensorfold_lanes::fake::Fake;
use tensorfold_lanes::hold_price::HoldCost;
use tensorfold_lanes::shared_drafts;
use tensorfold_lanes::stream::{Spec, Stream};
use tensorfold_lanes::table::Table;
use tensorfold_lanes::windows::{Kind, Plan};

fn table() -> Table {
    let mut out = Table::new();
    for n in 1..17 {
        out.put(n, 10.0 + 2.0 * n as f64);
    }
    out
}

fn rule(costs: &Table) -> Rule {
    Rule::new(
        Constants::default(),
        &[0.3],
        1,
        costs as *const Table,
        costs as *const Table,
        0.0,
        true,
        false,
        16,
    )
}

fn who(state: *mut Option<State>, draft_room: i64) -> Who {
    Who {
        state,
        sampled: false,
        draft_room,
        finished: false,
        forced: false,
        granted: None,
        gain: None,
        grant_short: false,
        lone: false,
        stream: None,
    }
}

/// Upstream: `shared_warm_price_test.zig:22  test "shared prices: one head
/// among four unmeasured streams keeps the legacy draft and probe"`.
#[test]
fn one_head_among_four_unmeasured_streams_keeps_the_legacy_draft_and_probe() {
    let costs = table();
    let mut r = rule(&costs);
    let mut state: Option<State> = None;
    let who = [who(&mut state, 20)];
    let mut out = [0i64; 1];
    r.budgets_for(&who, pricing_support::no_copy_probe(), false, &mut out, 4)
        .unwrap();
    assert_eq!(1, out[0]);
    assert_eq!(1, r.shared_rounds);
    assert!(r.shared_price(4, false).is_none());
}

/// Upstream: `shared_warm_price_test.zig:37  test "shared prices: unmeasured
/// holds use the head count and its original fixed cost"`.
#[test]
fn unmeasured_holds_use_the_head_count_and_its_original_fixed_cost() {
    let costs = table();
    let mut r = rule(&costs);
    r.k.hold_costs = vec![HoldCost {
        streams: 1,
        depth: 1,
        ms: 2.0,
    }];
    r.observe_overhead(1, 1, 112.0, false, 0.0).unwrap();
    r.observe_overhead(4, 4, 18.0, false, 0.0).unwrap();
    let mut state: Option<State> = None;
    let mut w = who(&mut state, 20);
    w.granted = Some(1);
    w.gain = Some(0.3);
    let whos = [w];
    let mut out = [1i64; 1];
    r.pay_holds_for(&whos, false, &mut out, 4).unwrap();
    assert_eq!(1, out[0]);
}

/// Upstream: `shared_warm_price_test.zig:52  test "shared prices: a measured
/// different stream count cannot reprice a warm mixed round"`.
#[test]
fn a_measured_different_stream_count_cannot_reprice_a_warm_mixed_round() {
    let costs = table();
    let mut r = rule(&costs);
    r.observe_shared(2, 2, 1002.0, false, 0.0, true, false)
        .unwrap();
    let mut states: [Option<State>; 2] = std::array::from_fn(|_| None);
    let base = states.as_mut_ptr();
    let whos: [Who; 2] = std::array::from_fn(|i| Who {
        // Safety: each entry reaches its own disjoint state.
        state: unsafe { base.add(i) },
        ..who(unsafe { &mut *base.add(i) }, 20)
    });
    let mut out = [0i64; 2];
    r.budgets_for(&whos, pricing_support::no_copy_probe(), false, &mut out, 4)
        .unwrap();
    assert_eq!(1, r.shared_rounds);
    assert!(r.shared_price(4, false).is_none());
}

/// Upstream: `shared_warm_price_test.zig:68  fn reservation`.
fn reservation(granted: bool) {
    let held = [HoldCost {
        streams: 1,
        depth: 1,
        ms: 2.0,
    }];
    let costs = [Cost { width: 1, ms: 12.0 }, Cost { width: 8, ms: 26.0 }];
    let cfg = Config::new(
        &Model {
            exact_width: 8,
            mtp: true,
            drafts: 1,
            draft_prior: &[0.3],
            plain_guard: true,
            hidden_rows: true,
            allocate_shared_drafts: true,
            limit_shared_drafts: !granted,
            granted_depth: granted,
            draft_probabilities: granted,
            hold_costs: if granted { &held } else { &[] },
            window_costs: &costs,
            ..Model::default()
        },
        8,
        7,
    )
    .unwrap();
    let cfg: &'static Config = Box::leak(Box::new(cfg));
    let target: &'static mut Fake = Box::leak(Box::new(Fake::new()));
    let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
    let mut e = Engine::init(cfg, target, clock);
    e.rule
        .observe_overhead(1, 1, if granted { 112.0 } else { 20.0 }, false, 0.0)
        .unwrap();
    e.rule
        .observe_overhead(4, 4, 118.0, false, if granted { 100.0 } else { 0.0 })
        .unwrap();
    let mut streams: Vec<Box<Stream<'static>>> = (0..4)
        .map(|i| {
            Box::new(Stream::init(Spec {
                id: "mixed",
                prompt: &[1],
                drafts: i == 0,
                ..Spec::new("mixed", &[1], 64)
            }))
        })
        .collect();
    for (i, s) in streams.iter_mut().enumerate() {
        s.granted = if i == 0 { Some(1) } else { None };
        if i == 0 && granted {
            s.draft_chances.push(0.3);
        }
    }
    let plans: Vec<Plan<'static>> = streams
        .iter_mut()
        .map(|s| pricing_support::plan(&mut **s as *mut Stream<'static>, 1, Kind::None))
        .collect();
    let mut out = [0i64; 1];
    shared_drafts::budgets(&mut e, &plans, &[0], &mut out).unwrap();
    assert_eq!(1, out[0]);
}

/// Upstream: `shared_warm_price_test.zig:99  test "shared prices: an
/// unmeasured mixed reservation retains the original head depth limit"`.
#[test]
fn an_unmeasured_mixed_reservation_retains_the_original_head_depth_limit() {
    reservation(false);
}

/// Upstream: `shared_warm_price_test.zig:103  test "shared prices: an
/// unmeasured mixed reservation retains the original hold price"`.
#[test]
fn an_unmeasured_mixed_reservation_retains_the_original_hold_price() {
    reservation(true);
}
