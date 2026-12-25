//! A shared override reaches both budgeting and overhead subtraction without
//! changing lone depth prices.
//!
//! Port of `zig/src/core/lanes/shared_step_test.zig` (39 lines).

use core::ffi::c_void;

use tensorfold_lanes::backend::FixedClock;
use tensorfold_lanes::config::{Config, Cost, Model};
use tensorfold_lanes::depth::{Probe, Who};
use tensorfold_lanes::engine::Engine;
use tensorfold_lanes::fake::Fake;

/// The copy-ahead check of this walk: never a copy.
fn no_copy(_: *mut c_void, _: *mut Who) -> bool {
    false
}

/// Upstream: `shared_step_test.zig:15  test "shared head price: a model
/// override reaches shared budgets and overhead, lone rounds keep their
/// measured step"`.
#[test]
fn a_model_override_reaches_shared_budgets_and_overhead_lone_rounds_keep_their_measured_step() {
    let costs: Vec<Cost> = (1..=8).map(|width| Cost { width, ms: 10.0 }).collect();
    for over in [false, true] {
        let cfg = Config::new(
            &Model {
                exact_width: 8,
                mtp: true,
                speculate: true,
                drafts: 3,
                draft_prior: &[1.0],
                mtp_step_ms: 100.0,
                shared_step_ms: if over { Some(0.0) } else { None },
                window_costs: &costs,
                ..Model::default()
            },
            8,
            7,
        )
        .unwrap();
        let mut target = Fake::new();
        let mut clock = FixedClock::default();
        let mut e = Engine::init(&cfg, &mut target, &mut clock);
        assert_eq!(e.rule.round_cost(1, None).unwrap(), Some(110.0));
        assert_eq!(e.rule.head_ms(&[2, 3]), if over { 0.0 } else { 500.0 });
        let mut states: [Option<tensorfold_lanes::depth::State>; 2] = [None, None];
        let who = [
            Who {
                state: &mut states[0],
                sampled: false,
                draft_room: 64,
                finished: false,
                forced: false,
                granted: None,
                gain: None,
                grant_short: false,
                lone: false,
                stream: None,
            },
            Who {
                state: &mut states[1],
                sampled: false,
                draft_room: 64,
                finished: false,
                forced: false,
                granted: None,
                gain: None,
                grant_short: false,
                lone: false,
                stream: None,
            },
        ];
        let mut out = [0i64; 2];
        let mut unused: u8 = 0;
        let probe = Probe {
            ptr: &mut unused as *mut u8 as *mut c_void,
            copy: no_copy,
        };
        e.rule.budgets(&who, probe, false, &mut out).unwrap();
        let want = if over { [3, 3] } else { [1, 1] };
        assert_eq!(out, want);
    }
}
