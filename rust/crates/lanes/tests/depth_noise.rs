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
        probe_rows: Some(2),
        tokens: &[],
        forced: &[],
        parents: None,
        branch_from: 0,
        tried: false,
        lanes: None,
    };
    let mut counts = [1u32];
    win::keep_probe(&probed, &mut counts);
    assert_eq!(counts[0], 2);
    counts[0] = 3;
    // an allocator already deeper than the probe keeps its own choice
    win::keep_probe(&probed, &mut counts);
    assert_eq!(counts[0], 3);
    let priced = Plan {
        probe_rows: None,
        ..probed
    };
    counts[0] = 1;
    win::keep_probe(&priced, &mut counts);
    assert_eq!(counts[0], 1);
}
