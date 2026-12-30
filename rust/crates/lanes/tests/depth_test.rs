//! The original depth rule regressions.
//!
//! Port of `zig/src/core/lanes/depth_test.zig` (198 lines). The walks that
//! drive the failing allocator are not mirrored (Rust's `Vec` aborts), and the
//! per-stream state lives in one array reached through raw pointers, as
//! upstream reaches it.

use std::ffi::c_void;

use tensorfold_lanes::depth::{Constants, Probe, Rule, State, Who};
use tensorfold_lanes::hold_price::HoldCost;
use tensorfold_lanes::table::Table;

/// A probe that never finds a copy ahead.
unsafe fn no_copy(_: *mut c_void, _: *mut Who) -> bool {
    false
}

/// A probe that always finds a copy ahead.
unsafe fn yes_copy(_: *mut c_void, _: *mut Who) -> bool {
    true
}

/// A stream's `Who`, unset but for the given state.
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

/// Upstream: `depth_test.zig:11  test "a depth's acceptance estimate moves by
/// the configured weight of the newest round"`.
#[test]
fn a_depths_acceptance_estimate_moves_by_the_configured_weight_of_the_newest_round() {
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
    let w = who(&mut st);
    // the first draft landed, the second did not
    rule.observe_depth(w, 2, 1).unwrap();
    let st = st.as_ref().unwrap();
    assert!((st.p[0] - 0.54).abs() <= 1e-12);
    assert!((st.p[1] - 0.46).abs() <= 1e-12);
}

/// Upstream: `depth_test.zig:24  test "depth picks the most tokens a ms and
/// probes deeper"`.
#[test]
fn depth_picks_the_most_tokens_a_ms_and_probes_deeper() {
    let mut fc = Table::new();
    for w in 1..5 {
        fc.put(w, 5.0 + w as f64);
    }
    let shared = Table::new();
    let mut rule = Rule::new(
        Constants::default(),
        &[0.9, 0.9, 0.9],
        3,
        &fc,
        &shared,
        0.5,
        false,
        false,
        8,
    );
    let mut st: Option<State> = None;
    let w = who(&mut st);
    assert_eq!(rule.depth(w).unwrap(), 3);
}

/// Upstream: `depth_test.zig:58  test "a shared round's drafts come out the
/// same whichever depths its overhead was measured at"`.
#[test]
fn a_shared_rounds_drafts_come_out_the_same_whichever_depths_its_overhead_was_measured_at() {
    let mut shared = Table::new();
    for w in 1..17 {
        shared.put(w, 10.0 + 2.0 * w as f64);
    }
    let empty = Table::new();
    let mut unused: u8 = 0;
    let probe = Probe {
        ptr: &mut unused as *mut u8 as *mut c_void,
        copy: no_copy,
    };
    let mut got = [[0i64; 2]; 2];
    for (measured, out) in [[1i64, 1], [3, 3]].into_iter().zip(got.iter_mut()) {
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
        // two streams' round: their pending rows and the drafts verified, 3 ms
        // of its own, then each drafted step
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
        let base = states.as_mut_ptr();
        let whos: [Who; 2] = std::array::from_fn(|i| Who {
            // Safety: each entry reaches its own disjoint state.
            state: unsafe { base.add(i) },
            ..who(unsafe { &mut *base.add(i) })
        });
        rule.budgets(&whos, probe, false, out).unwrap();
    }
    assert_eq!(got[0], got[1]);
}

/// Upstream: `depth_test.zig:87  test "granted depths in a shared round fit
/// one hold pass: every block is as deep as the deepest"`.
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
    let mut states: [Option<State>; 8] = std::array::from_fn(|_| None);
    let base = states.as_mut_ptr();
    let mut whos: [Who; 8] = std::array::from_fn(|i| Who {
        // Safety: each entry reaches its own disjoint state.
        state: unsafe { base.add(i) },
        granted: Some(i as u32),
        ..who(unsafe { &mut *base.add(i) })
    });
    let mut unused: u8 = 0;
    let probe = Probe {
        ptr: &mut unused as *mut u8 as *mut c_void,
        copy: no_copy,
    };
    let mut out = [0i64; 8];
    rule.budgets(&whos, probe, false, &mut out).unwrap();
    // a grant of none probes two; grants 1..7 that took every held draft, plus
    // one; cut to 32 rows over eight blocks
    assert_eq!(out, [2, 2, 3, 4, 4, 4, 4, 4]);
    rule.budgets(&whos[..2], probe, false, &mut out[..2])
        .unwrap();
    assert_eq!(&out[..2], &[2, 2]); // two blocks fit whole
    for w in whos[..2].iter_mut() {
        w.grant_short = true;
    }
    rule.budgets(&whos[..2], probe, false, &mut out[..2])
        .unwrap();
    assert_eq!(&out[..2], &[2, 1]); // a grant short of the held drafts: no slack
}

/// Upstream: `depth_test.zig:112  test "a copy ahead: one head draft beside
/// it, or none when the head's drafts cost a pass of their own"`.
#[test]
fn a_copy_ahead_one_head_draft_beside_it() {
    let empty = Table::new();
    let mut unused: u8 = 0;
    let probe = Probe {
        ptr: &mut unused as *mut u8 as *mut c_void,
        copy: yes_copy,
    };
    let mut st: Option<State> = None;
    let w = Who {
        granted: Some(3),
        ..who(&mut st)
    };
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
        assert_eq!(rule.head_depth(&w, None, probe).unwrap(), i64::from(!first));
        let mut out = [0i64; 1];
        rule.budgets(&[w], probe, false, &mut out).unwrap();
        assert_eq!(out[0], i64::from(!first));
    }
}

/// The hold costs the walks price: cheap and dear passes.
const CHEAP: [HoldCost; 2] = [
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
];
const DEAR: [HoldCost; 1] = [HoldCost {
    streams: 1,
    depth: 1,
    ms: 20.0,
}];

/// Upstream: `depth_test.zig:135  test "a granted hold stays only while its
/// stream's expected drafts pay for the verify rows and the hold pass"`. The
/// failing-allocator half is not mirrored.
#[test]
fn a_granted_hold_stays_only_while_its_streams_expected_drafts_pay() {
    let mut shared = Table::new();
    for w in 1..33 {
        shared.put(w, 10.0 + w as f64);
    }
    let empty = Table::new();
    let mut states: [Option<State>; 4] = std::array::from_fn(|_| None);
    let base = states.as_mut_ptr();
    let granted = [Some(2u32), Some(2), Some(0), Some(1)];
    let gains = [Some(1.8f64), Some(0.2), None, Some(0.9)];
    let mut whos: [Who; 4] = std::array::from_fn(|i| Who {
        // Safety: each entry reaches its own disjoint state.
        state: unsafe { base.add(i) },
        granted: granted[i],
        gain: gains[i],
        ..who(unsafe { &mut *base.add(i) })
    });
    let mut rule = Rule::new(
        Constants {
            hold_costs: CHEAP.to_vec(),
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
    // 8 ms overhead: plain 4 / 22; stream 0 then 3 raise the rate
    // (5.8 / 25, 6.7 / 26.5), stream 1 would lower it
    let mut out = [4i64, 4, 0, 3];
    rule.pay_holds(&whos, false, &mut out).unwrap();
    assert_eq!(out, [4, 0, 0, 3]);
    rule.k.hold_costs = DEAR.to_vec();
    out = [4, 4, 0, 3];
    rule.pay_holds(&whos, false, &mut out).unwrap();
    assert_eq!(out, [0, 0, 0, 0]); // no gain pays a 20 ms pass
    whos[2].granted = Some(0);
    out = [4, 4, 2, 3];
    rule.pay_holds(&whos, false, &mut out).unwrap();
    assert_eq!(out, [0, 0, 2, 0]); // a probe after a grant of none keeps its hold
}
