//! canon.partition over equal ranks cuts GLM-5.3-Flash's split axes as the
//! Python family's split_units does.
//!
//! Port of `zig/src/cluster/canon_glm_test.zig` (40 lines).

use tensorfold_cluster::canon;

/// An axis in whole units (heads one by one; MLP widths and vocabulary in
/// 64s), the Python family's [first, end).
struct Case {
    what: &'static str,
    units: u32,
    shares: &'static [(u32, u32)],
}

/// Printed by release/2.7.0's split_units for TP=2 and TP=3.
const CASES: &[Case] = &[
    Case {
        what: "KDA heads, TP=2",
        units: 64,
        shares: &[(0, 32), (32, 64)],
    },
    Case {
        what: "KDA heads, TP=3",
        units: 64,
        shares: &[(0, 22), (22, 43), (43, 64)],
    },
    Case {
        what: "routed expert width / 64, TP=2",
        units: 32,
        shares: &[(0, 16), (16, 32)],
    },
    Case {
        what: "routed expert width / 64, TP=3",
        units: 32,
        shares: &[(0, 11), (11, 22), (22, 32)],
    },
    Case {
        what: "dense MLP width / 64, TP=2",
        units: 192,
        shares: &[(0, 96), (96, 192)],
    },
    Case {
        what: "dense MLP width / 64, TP=3",
        units: 192,
        shares: &[(0, 64), (64, 128), (128, 192)],
    },
    Case {
        what: "vocabulary / 64, TP=2",
        units: 2420,
        shares: &[(0, 1210), (1210, 2420)],
    },
    Case {
        what: "vocabulary / 64, TP=3",
        units: 2420,
        shares: &[(0, 807), (807, 1614), (1614, 2420)],
    },
];

/// Upstream: `canon_glm_test.zig:21  test "equal ranks get the Python
/// family's shares of every GLM axis: units / world, the remainder to the
/// lowest ranks"`.
#[test]
fn equal_ranks_get_the_python_familys_shares_of_every_glm_axis() {
    let ones = [1u64, 1, 1];
    for c in CASES {
        let mut out = [canon::Range::default(); 3];
        let world = c.shares.len();
        canon::partition(c.units, &ones[..world], &mut out[..world]);
        for (rank, (want, got)) in c.shares.iter().zip(&out[..world]).enumerate() {
            assert!(
                got.begin == want.0 && got.end == want.1,
                "{}: rank {rank} got [{}, {}), Python [{}, {})",
                c.what,
                got.begin,
                got.end,
                want.0,
                want.1
            );
        }
    }
}

/// Upstream: `canon_glm_test.zig:36  test "a rank left empty: the Python
/// family refuses the split, partition gives it nothing, so a share plan must
/// check"`.
#[test]
fn a_rank_left_empty_gets_nothing_so_a_share_plan_must_check() {
    let mut out = [canon::Range::default(); 3];
    canon::partition(2, &[1, 1, 1], &mut out);
    assert_eq!(out[2].len(), 0);
}
