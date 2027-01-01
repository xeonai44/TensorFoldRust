//! Depth rule walks: confidence floor rates, noisy rounds and probes, the
//! original rule regressions, and the lone window's kept probe.
//!
//! Mirrors `zig/src/core/lanes/depth_floor_test.zig` (40 lines, 2 walks),
//! `depth_noise_test.zig` (67 lines, 3 walks) and `depth_test.zig` (198 lines,
//! 8 walks). One `depth_test.zig` walk ("depth picks the most tokens a ms and
//! probes deeper") is already mirrored inline in `depth.rs`, so seven are
//! mirrored here. Test-only.
//!
//! Labelled adaptations: upstream's `Rule.gpa` field and its
//! `std.testing.FailingAllocator` sub-walk inside "a granted hold stays only
//! while..." are omitted because the port owns its tables (`Vec`/`Table`) and
//! allocator-failure-only walks are excluded; `Rule.k` is built from
//! `Constants::default()` updates and `hold_costs` is an owned `Vec`.

use crate::config::{Config, Model};
use crate::depth::{Constants, Probe, Rule, State, Who};
use crate::hold_price::HoldCost;
use crate::stream::{Spec, Stream};
use crate::table::Table;
use crate::windows::{self, Kind, Plan};
use std::ptr;

unsafe fn no_copy(_: *mut std::ffi::c_void, _: *mut Who) -> bool {
    false
}

unsafe fn yes_copy(_: *mut std::ffi::c_void, _: *mut Who) -> bool {
    true
}

fn probe_no() -> Probe {
    Probe {
        ptr: ptr::null_mut(),
        copy: no_copy,
    }
}

fn probe_yes() -> Probe {
    Probe {
        ptr: ptr::null_mut(),
        copy: yes_copy,
    }
}

fn who(state: *mut Option<State>, sampled: bool) -> Who {
    Who {
        state,
        sampled,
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

/// Mirrors `depth_floor_test.zig:11` test "depth floor: a greedy stream under a
/// floor drafts the most by default and its rates' depth with floor_rates".
#[test]
fn greedy_stream_under_a_floor_drafts_the_most_or_its_rates_depth() {
    let empty = Table::new();
    let prior = [0.5f64; 15];
    for keep in [false, true] {
        let mut rule = Rule::new(
            Constants {
                floor_rates: keep,
                ..Constants::default()
            },
            &prior,
            15,
            &empty,
            &empty,
            0.5,
            false,
            true,
            8,
        );
        rule.confidence_floor = Some(0.5);
        let mut states: [Option<State>; 2] = [None, None];
        let ptr0 = &mut states[0] as *mut Option<State>;
        let ptr1 = &mut states[1] as *mut Option<State>;
        let greedy = who(ptr0, false);
        let sampled = who(ptr1, true);
        let want: i64 = if keep { 1 } else { 15 };
        assert_eq!(rule.head_depth(&greedy, None, probe_no()).unwrap(), want);
        assert_eq!(rule.depth(greedy).unwrap(), want);
        assert_eq!(rule.head_depth(&sampled, None, probe_no()).unwrap(), 1);
    }
}

/// Mirrors `depth_floor_test.zig:32` test "depth floor: a model's floor_rates
/// reaches the depth rule's constants, off unless the model sets it".
#[test]
fn model_floor_rates_reaches_the_rules_constants() {
    let off = Config::new(
        &Model {
            exact_width: 16,
            mtp: true,
            speculate: true,
            drafts: 15,
            draft_confidence: Some(0.5),
            floor_rates: false,
            ..Model::default()
        },
        16,
        15,
    )
    .unwrap();
    assert!(!off.k.floor_rates);
    let on = Config::new(
        &Model {
            exact_width: 16,
            mtp: true,
            speculate: true,
            drafts: 15,
            draft_confidence: Some(0.5),
            floor_rates: true,
            ..Model::default()
        },
        16,
        15,
    )
    .unwrap();
    assert!(on.k.floor_rates);
}

/// Mirrors `depth_noise_test.zig:13` test "depth: a noisy round does not take a
/// stream off the depth it holds".
#[test]
fn a_noisy_round_does_not_take_a_stream_off_the_depth_it_holds() {
    let mut family = Table::new();
    for (rows, ms) in [16.0, 20.0, 24.0].into_iter().enumerate() {
        family.put(rows as i64 + 1, ms);
    }
    let shared = Table::new();
    let mut rule = Rule::new(
        Constants::default(),
        &[0.72, 0.54],
        2,
        &family,
        &shared,
        0.5,
        true,
        false,
        8,
    );
    let mut st: Option<State> = None;
    let ptr = &mut st as *mut Option<State>;
    let who = who(ptr, false);
    rule.observe_cost(1, 18.1, false, Some(who)).unwrap();
    rule.observe_cost(2, 20.8, false, Some(who)).unwrap();
    assert_eq!(rule.depth(who).unwrap(), 2);
    for _ in 0..12 {
        rule.observe_cost(2, 22.65, false, Some(who)).unwrap();
    }
    assert_eq!(rule.depth(who).unwrap(), 2);
    rule.observe_cost(2, 30.0, false, Some(who)).unwrap();
    assert_eq!(rule.depth(who).unwrap(), 1);
}

/// Mirrors `depth_noise_test.zig:35` test "depth: a probe asks one draft past
/// the depth a stream holds".
#[test]
fn a_probe_asks_one_draft_past_the_depth_a_stream_holds() {
    let mut family = Table::new();
    for (rows, ms) in [16.0, 20.0, 24.0, 30.0].into_iter().enumerate() {
        family.put(rows as i64 + 1, ms);
    }
    let shared = Table::new();
    let mut rule = Rule::new(
        Constants::default(),
        &[0.72, 0.54, 0.5],
        3,
        &family,
        &shared,
        0.5,
        true,
        false,
        8,
    );
    let mut st: Option<State> = None;
    let ptr = &mut st as *mut Option<State>;
    let who = who(ptr, false);
    rule.observe_cost(1, 18.1, false, Some(who)).unwrap();
    rule.observe_cost(2, 20.8, false, Some(who)).unwrap();
    rule.observe_cost(3, 25.0, false, Some(who)).unwrap();
    for _ in 1..8 {
        assert_eq!(rule.depth(who).unwrap(), 2);
    }
    assert_eq!(rule.depth(who).unwrap(), 3);
    assert_eq!(st.as_ref().unwrap().probe, Some(3));
}

/// Mirrors `depth_noise_test.zig:54` test "windows: a lone window keeps the
/// probe a depth rule asked for".
#[test]
fn a_lone_window_keeps_the_probe_a_depth_rule_asked_for() {
    let mut s = Stream::init(Spec::new("probe", &[1], 4));
    let stream = &mut s as *mut Stream;
    let probed = Plan {
        stream,
        position: 0,
        kind: Kind::Head,
        held: 2,
        cost_probe_rows: None,
        probe_rows: Some(2),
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
    };
    let mut counts = [1u32];
    windows::keep_probe(&probed, &mut counts);
    assert_eq!(counts[0], 2);
    counts[0] = 3;
    windows::keep_probe(&probed, &mut counts);
    assert_eq!(counts[0], 3);
    let priced = Plan {
        probe_rows: None,
        ..probed
    };
    counts[0] = 1;
    windows::keep_probe(&priced, &mut counts);
    assert_eq!(counts[0], 1);
}

/// Mirrors `depth_test.zig:11` test "a depth's acceptance estimate moves by the
/// configured weight of the newest round".
#[test]
fn depth_acceptance_estimate_moves_by_the_newest_rounds_weight() {
    let empty = Table::new();
    let mut rule = Rule::new(
        Constants {
            depth_rate: 0.08,
            ..Constants::default()
        },
        &[0.5, 0.5],
        2,
        &empty,
        &empty,
        0.5,
        true,
        false,
        8,
    );
    let mut st: Option<State> = None;
    let ptr = &mut st as *mut Option<State>;
    let who = who(ptr, false);
    rule.observe_depth(who, 2, 1).unwrap();
    let p = &st.as_ref().unwrap().p;
    assert!((p[0] - 0.54).abs() < 1e-12);
    assert!((p[1] - 0.46).abs() < 1e-12);
}

/// Mirrors `depth_test.zig:38` test "under a confidence floor a greedy stream
/// drafts the most, and a sampled one keeps its rates' depth".
#[test]
fn under_a_confidence_floor_greedy_drafts_the_most_and_sampled_keeps_its_rates() {
    let empty = Table::new();
    let mut rule = Rule::new(
        Constants::default(),
        &[0.5, 0.5, 0.5],
        3,
        &empty,
        &empty,
        0.5,
        false,
        true,
        8,
    );
    rule.confidence_floor = Some(0.5);
    let mut states: [Option<State>; 2] = [None, None];
    let ptr0 = &mut states[0] as *mut Option<State>;
    let ptr1 = &mut states[1] as *mut Option<State>;
    let greedy = who(ptr0, false);
    let sampled = who(ptr1, true);
    assert_eq!(rule.head_depth(&greedy, None, probe_no()).unwrap(), 3);
    assert_eq!(rule.head_depth(&sampled, None, probe_no()).unwrap(), 1);
}

/// Mirrors `depth_test.zig:58` test "a shared round's drafts come out the same
/// whichever depths its overhead was measured at".
#[test]
fn shared_round_drafts_match_whichever_depths_its_overhead_was_measured_at() {
    let mut shared = Table::new();
    for w in 1..=16 {
        shared.put(w, 10.0 + 2.0 * w as f64);
    }
    let empty = Table::new();
    let mut got = [[0i64; 2]; 2];
    for (index, measured) in [[1i64, 1], [3, 3]].into_iter().enumerate() {
        let mut rule = Rule::new(
            Constants::default(),
            &[0.9, 0.8, 0.7, 0.6],
            4,
            &empty,
            &shared,
            3.0,
            false,
            false,
            16,
        );
        let rows: u64 = (2 + measured[0] + measured[1]) as u64;
        let head = rule.head_ms(&measured);
        rule.observe_overhead(
            2,
            rows,
            shared.get(rows as i64).unwrap() + 3.0 + head,
            false,
            head,
        )
        .unwrap();
        let mut states: [Option<State>; 2] = [None, None];
        let ptr0 = &mut states[0] as *mut Option<State>;
        let ptr1 = &mut states[1] as *mut Option<State>;
        let whos = [who(ptr0, false), who(ptr1, false)];
        let mut out = [0i64; 2];
        rule.budgets(&whos, probe_no(), false, &mut out).unwrap();
        got[index] = out;
    }
    assert_eq!(got[0], got[1]);
}

/// Mirrors `depth_test.zig:87` test "granted depths in a shared round fit one
/// hold pass: every block is as deep as the deepest".
#[test]
fn granted_depths_in_a_shared_round_fit_one_hold_pass() {
    let empty = Table::new();
    let mut rule = Rule::new(
        Constants::default(),
        &[0.8],
        9,
        &empty,
        &empty,
        0.5,
        false,
        true,
        32,
    );
    rule.granted_depth = true;
    let mut states: [Option<State>; 8] = [const { None }; 8];
    let mut whos: Vec<Who> = Vec::new();
    for (i, slot) in states.iter_mut().enumerate() {
        let ptr = slot as *mut Option<State>;
        let mut w = who(ptr, false);
        w.granted = Some(i as u32);
        whos.push(w);
    }
    let mut out = [0i64; 8];
    rule.budgets(&whos, probe_no(), false, &mut out).unwrap();
    assert_eq!(out, [2, 2, 3, 4, 4, 4, 4, 4]);
    rule.budgets(&whos[..2], probe_no(), false, &mut out[..2])
        .unwrap();
    assert_eq!(&out[..2], &[2, 2]);
    for w in &mut whos[..2] {
        w.grant_short = true;
    }
    rule.budgets(&whos[..2], probe_no(), false, &mut out[..2])
        .unwrap();
    assert_eq!(&out[..2], &[2, 1]);
}

/// Mirrors `depth_test.zig:112` test "a copy ahead: one head draft beside it,
/// or none when the head's drafts cost a pass of their own".
#[test]
fn a_copy_ahead_takes_one_head_draft_or_none_with_copy_first() {
    let empty = Table::new();
    for first in [false, true] {
        let mut rule = Rule::new(
            Constants {
                copy_first: first,
                ..Constants::default()
            },
            &[0.8],
            9,
            &empty,
            &empty,
            0.5,
            false,
            true,
            32,
        );
        rule.granted_depth = true;
        let mut st: Option<State> = None;
        let ptr = &mut st as *mut Option<State>;
        let mut w = who(ptr, false);
        w.granted = Some(3);
        let want = i64::from(!first);
        assert_eq!(rule.head_depth(&w, None, probe_yes()).unwrap(), want);
        let mut out = [0i64; 1];
        rule.budgets(&[w], probe_yes(), false, &mut out).unwrap();
        assert_eq!(out[0], want);
    }
}

/// Mirrors `depth_test.zig:135` test "a granted hold stays only while its
/// stream's expected drafts pay for the verify rows and the hold pass".
/// Labelled adaptation: the upstream `FailingAllocator` sub-walk (its tables
/// allocate nothing on the hold pass) is excluded as allocator-failure-only.
#[test]
fn a_granted_hold_stays_only_while_its_drafts_pay() {
    let mut shared = Table::new();
    for w in 1..=32 {
        shared.put(w, 10.0 + w as f64);
    }
    let empty = Table::new();
    let granted = [Some(2u32), Some(2), Some(0), Some(1)];
    let gains = [Some(1.8f64), Some(0.2), None, Some(0.9)];
    let mut states: [Option<State>; 4] = [const { None }; 4];
    let mut whos: Vec<Who> = Vec::new();
    for i in 0..4 {
        let ptr = &mut states[i] as *mut Option<State>;
        let mut w = who(ptr, false);
        w.granted = granted[i];
        w.gain = gains[i];
        whos.push(w);
    }
    let mut rule = Rule::new(
        Constants {
            hold_costs: vec![
                HoldCost {
                    streams: 1,
                    depth: 1,
                    ms: 1.0,
                },
                HoldCost {
                    streams: 8,
                    depth: 1,
                    ms: 4.5,
                },
            ],
            ..Constants::default()
        },
        &[0.8],
        9,
        &empty,
        &shared,
        0.5,
        true,
        true,
        32,
    );
    rule.granted_depth = true;
    let mut out = [4i64, 4, 0, 3];
    rule.pay_holds(&whos, false, &mut out).unwrap();
    assert_eq!(out, [4, 0, 0, 3]);
    rule.k.hold_costs = vec![HoldCost {
        streams: 1,
        depth: 1,
        ms: 20.0,
    }];
    out = [4, 4, 0, 3];
    rule.pay_holds(&whos, false, &mut out).unwrap();
    assert_eq!(out, [0, 0, 0, 0]);
    whos[2].granted = Some(0);
    out = [4, 4, 2, 3];
    rule.pay_holds(&whos, false, &mut out).unwrap();
    assert_eq!(out, [0, 0, 2, 0]);
}

/// Mirrors `depth_test.zig:172` test "fixed_draft_block prices full block head
/// cost in lone roundCost".
#[test]
fn fixed_draft_block_prices_full_block_head_cost_in_lone_round_cost() {
    let mut family = Table::new();
    family.put(1, 20.0);
    family.put(2, 22.0);
    family.put(8, 30.0);
    let shared = Table::new();
    let mut rule = Rule::new(
        Constants {
            fixed_draft_block: true,
            ..Constants::default()
        },
        &[0.8],
        7,
        &family,
        &shared,
        1.0,
        true,
        false,
        8,
    );
    assert!((rule.round_cost(0, None).unwrap().unwrap() - 20.0).abs() < 1e-9);
    assert!((rule.round_cost(1, None).unwrap().unwrap() - 29.0).abs() < 1e-9);
    rule.observe_cost(1, 29.0, false, None).unwrap();
    assert!((rule.round_cost(7, None).unwrap().unwrap() - 37.0).abs() < 1e-9);
}
