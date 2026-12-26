//! Host pieces of Kolibri-1's decode round graphs: the round cache key and the
//! addresses a round graph holds (its fingerprint).
//!
//! Port of the host half of `zig/src/families/kolibri1/rounds.zig`
//! (`Key`, `Rounds.drop`, `fingerprint`). The CUDA graph cache, staged forward
//! bodies and body launches need a driver and are not part of this slice.

use crate::indexed;

/// A round's launches past its staged inputs: its rows, streams, tree
/// attention's key groups and index split.
///
/// Upstream: `rounds.zig:11  pub const Key`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Key {
    pub rows: u32,
    pub streams: u32,
    pub groups: u32,
    pub split: indexed::Mode,
}

/// The model addresses a round's graph holds: a drafter's tap copies (their
/// rows, their count) among them.
///
/// Upstream: `rounds.zig:45  pub fn fingerprint` over `gc.fingerprintOf`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fingerprint<'a> {
    pub out: u64,
    pub origin: u64,
    pub table: u64,
    pub x: u64,
    pub tap_rows: u64,
    pub taps: &'a [u32],
}

/// The addresses a round's graph holds.
///
/// Upstream: `rounds.zig:45  pub fn fingerprint`.
#[must_use]
pub fn fingerprint(m: &Fingerprint<'_>) -> u64 {
    tensorfold_cuda::graph_cache::fingerprint_of(&[
        m.out,
        m.origin,
        m.table,
        m.x,
        m.tap_rows,
        m.taps.len() as u64,
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tree;

    /// Upstream: `rounds.zig:66  test "kolibri rounds: a plan's offsets follow its rows and streams alone, which a round's key holds"`.
    #[test]
    fn kolibri_rounds_a_plans_offsets_follow_its_rows_and_streams_alone_which_a_rounds_key_holds() {
        let a = tree::build(&[
            tree::Window {
                rows: 3,
                committed: 700,
            },
            tree::Window {
                rows: 1,
                committed: 5,
            },
        ])
        .unwrap();
        let b = tree::build(&[
            tree::Window {
                rows: 2,
                committed: 9,
            },
            tree::Window {
                rows: 2,
                committed: 4000,
            },
        ])
        .unwrap();
        assert_eq!(a.streams_at(), b.streams_at());
        assert_eq!(a.parents_at(), b.parents_at());
        let c = tree::build(&[
            tree::Window {
                rows: 2,
                committed: 9,
            },
            tree::Window {
                rows: 1,
                committed: 9,
            },
            tree::Window {
                rows: 1,
                committed: 9,
            },
        ])
        .unwrap();
        assert!(c.parents_at() != a.parents_at()); // a third stream moves the parents: the key holds streams
    }

    /// Upstream: `rounds.zig:79  test "kolibri rounds: naming a drafter's taps changes the fingerprint, so no round graph without tap copies replays"`.
    #[test]
    fn kolibri_rounds_naming_a_drafters_taps_changes_the_fingerprint_so_no_round_graph_without_tap_copies_replays()
    {
        let mut m = Fingerprint {
            out: 0x4000,
            origin: 0x1000,
            table: 0x2000,
            x: 0x3000,
            tap_rows: 0,
            taps: &[],
        };
        let before = fingerprint(&m);
        m.tap_rows = 0x5000;
        m.taps = &[1, 3];
        assert!(fingerprint(&m) != before);
    }

    /// Port-added: the round key carries the indexed split mode.
    #[test]
    fn port_added_round_key_distinguishes_split_modes() {
        let dense = Key {
            rows: 4,
            streams: 1,
            groups: 2,
            split: indexed::Mode::Dense,
        };
        let past = Key {
            split: indexed::Mode::Past,
            ..dense
        };
        assert_ne!(dense, past);
        assert_eq!(dense.rows + dense.streams + dense.groups, 7);
    }
}
