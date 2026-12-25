//! A greedy stream under a confidence floor drafts the most, unless its model
//! sets Constants.floor_rates.
//!
//! Port of `zig/src/core/lanes/depth_floor_test.zig` (40 lines). Upstream's
//! second walk drives `Config.init` with `floor_rates`/`draft_confidence`,
//! fields the ported `Model` does not carry yet, so only the first walk is
//! mirrored.

use std::ffi::c_void;

use tensorfold_lanes::depth::{Constants, Probe, Rule, State, Who};
use tensorfold_lanes::table::Table;

/// A probe that never finds a copy ahead.
unsafe fn no_copy(_: *mut c_void, _: *mut Who) -> bool {
    false
}

/// Upstream: `depth_floor_test.zig:11  test "depth floor: a greedy stream
/// under a floor drafts the most by default and its rates' depth with
/// floor_rates"`.
#[test]
fn a_greedy_stream_under_a_floor_drafts_the_most_by_default_and_its_rates_depth_with_floor_rates() {
    let empty = Table::new();
    let mut unused: u8 = 0;
    let probe = Probe {
        ptr: &mut unused as *mut u8 as *mut c_void,
        copy: no_copy,
    };
    let prior = [0.5f64; 15];
    for keep in [false, true] {
        // fifteen drafts a chain, a first rate of 0.5 and no family costs: the
        // rates' depth is one draft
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
        let greedy = Who {
            state: &mut states[0],
            sampled: false,
            draft_room: 100,
            finished: false,
            forced: false,
            granted: None,
            gain: None,
            grant_short: false,
            lone: false,
            stream: None,
        };
        let sampled = Who {
            state: &mut states[1],
            sampled: true,
            draft_room: 100,
            finished: false,
            forced: false,
            granted: None,
            gain: None,
            grant_short: false,
            lone: false,
            stream: None,
        };
        let want: i64 = if keep { 1 } else { 15 };
        assert_eq!(rule.head_depth(&greedy, None, probe).unwrap(), want);
        assert_eq!(rule.depth(greedy).unwrap(), want);
        // sampled, either way
        assert_eq!(rule.head_depth(&sampled, None, probe).unwrap(), 1);
    }
}
