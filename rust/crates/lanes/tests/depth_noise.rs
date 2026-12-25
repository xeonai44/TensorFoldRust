//! The depth rule against a round's noise, and the probe a lone window must
//! keep for it to recover.
//!
//! Port of `zig/src/core/lanes/depth_noise_test.zig` (67 lines). The first two
//! walks need `State.probe`/`State.last` and the round-cost observer, which
//! the port has not reached yet; the third is mirrored here.

use tensorfold_lanes::stream::{Spec, Stream};
use tensorfold_lanes::windows::{self as win, Kind, Plan};

/// Upstream: `depth_noise_test.zig:54  test "windows: a lone window keeps the
/// probe a depth rule asked for"`.
#[test]
fn a_lone_window_keeps_the_probe_a_depth_rule_asked_for() {
    let mut s = Stream::init(Spec::new("s", &[], 1));
    let probed = Plan {
        stream: &mut s,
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
        copy_trusted: true,
        deferred_copy: &[],
        grammar_from: 0,
        graft_recalled: &[],
    };
    let mut counts = [1u32];
    win::keep_probe(&probed, &mut counts);
    assert_eq!(counts[0], 2);
    counts[0] = 3;
    // an allocator already deeper than the probe keeps its own choice
    win::keep_probe(&probed, &mut counts);
    assert_eq!(counts[0], 3);
    let priced = Plan {
        cost_probe_rows: None,
        probe_rows: None,
        ..probed
    };
    counts[0] = 1;
    win::keep_probe(&priced, &mut counts);
    assert_eq!(counts[0], 1);
}

/// The depth rule against a round's noise: a noisy round does not take a
/// stream off the depth it holds.
///
/// Upstream: `depth_noise_test.zig:13  test "depth: a noisy round does not
/// take a stream off the depth it holds"`.
#[test]
fn a_noisy_round_does_not_take_a_stream_off_the_depth_it_holds() {
    use tensorfold_lanes::depth::Constants;
    use tensorfold_lanes::depth::{Rule, State, Who};
    use tensorfold_lanes::table::Table;

    let mut family = Table::new();
    for (rows, ms) in [(1i64, 16.0f64), (2, 20.0), (3, 24.0)] {
        family.put(rows, ms); // forward ms by rows
    }
    let shared = Table::new();
    let mut r = Rule::new(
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
    let who = Who {
        state: &mut st,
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
    r.observe_cost(1, 18.1, false, Some(who)).unwrap();
    r.observe_cost(2, 20.8, false, Some(who)).unwrap();
    // 1.72/18.1 against 2.1088/20.8: two drafts lead
    assert_eq!(r.depth(who).unwrap(), 2);
    // a round inflated by the probe that followed it: two drafts now trail
    // one, but by less than the margin
    for _ in 0..12 {
        r.observe_cost(2, 22.65, false, Some(who)).unwrap();
    }
    assert_eq!(r.depth(who).unwrap(), 2);
    // a depth that keeps losing by more than the margin still gives way
    r.observe_cost(2, 30.0, false, Some(who)).unwrap();
    assert_eq!(r.depth(who).unwrap(), 1);
}

/// A probe asks one draft past the depth a stream holds.
///
/// Upstream: `depth_noise_test.zig:35  test "depth: a probe asks one draft
/// past the depth a stream holds"`.
#[test]
fn a_probe_asks_one_draft_past_the_depth_a_stream_holds() {
    use tensorfold_lanes::depth::Constants;
    use tensorfold_lanes::depth::{Rule, State, Who};
    use tensorfold_lanes::table::Table;

    let mut family = Table::new();
    for (rows, ms) in [(1i64, 16.0f64), (2, 20.0), (3, 24.0), (4, 30.0)] {
        family.put(rows, ms);
    }
    let shared = Table::new();
    let mut r = Rule::new(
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
    let who = Who {
        state: &mut st,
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
    r.observe_cost(1, 18.1, false, Some(who)).unwrap();
    r.observe_cost(2, 20.8, false, Some(who)).unwrap();
    r.observe_cost(3, 25.0, false, Some(who)).unwrap();
    for _ in 1..8 {
        assert_eq!(r.depth(who).unwrap(), 2);
    }
    // every eighth round probes one deeper
    assert_eq!(r.depth(who).unwrap(), 3);
    assert_eq!(st.unwrap().probe, Some(3));
}
