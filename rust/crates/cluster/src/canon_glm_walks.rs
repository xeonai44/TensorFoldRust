//! Host walks for the Python GLM family's equal-rank partition shares.
//!
//! Mirrors `zig/src/cluster/canon_glm_test.zig` over the already-ported
//! [`crate::canon::partition`]. The cases are the `split_units` printed by
//! release/2.7.0 for TP=2 and TP=3.

use crate::canon::{Range, partition};

/// An axis in whole units (heads one by one; MLP widths and vocabulary in
/// 64s), the Python family's `[first, end)` (`canon_glm_test.zig:6 Case`).
struct Case {
    what: &'static str,
    units: u32,
    shares: &'static [(u32, u32)],
}

const CASES: [Case; 8] = [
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

/// Mirrors `canon_glm_test.zig:24` "equal ranks get the Python family's
/// shares of every GLM axis: units / world, the remainder to the lowest
/// ranks".
#[test]
fn equal_ranks_get_the_python_familys_shares_of_every_glm_axis() {
    let ones = [1u64, 1, 1];
    for c in &CASES {
        let world = c.shares.len();
        let mut out = [Range::default(); 3];
        partition(c.units, &ones[..world], &mut out[..world]);
        for (rank, (want, got)) in c.shares.iter().zip(out[..world].iter()).enumerate() {
            assert_eq!(
                (got.begin, got.end),
                *want,
                "{}: rank {rank} got [{}, {})",
                c.what,
                got.begin,
                got.end
            );
        }
    }
}

/// Mirrors `canon_glm_test.zig:41` "a rank left empty: the Python family
/// refuses the split, partition gives it nothing, so a share plan must
/// check".
#[test]
fn a_rank_left_empty_partition_gives_it_nothing() {
    let mut out = [Range::default(); 3];
    partition(2, &[1, 1, 1], &mut out);
    assert_eq!(out[2].len(), 0);
}
