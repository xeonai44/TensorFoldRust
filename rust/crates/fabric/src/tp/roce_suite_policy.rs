//! Only a verified four-rank verbs relay without an opposite link omits
//! NCCL's point-to-point references.
//!
//! Port of `zig/src/fabric/tp/roce_suite_policy.zig` (45 lines). The port
//! reads host facts rather than a live `Roce` (the verbs/shm wire and fake
//! fabric are not ported), so `omit_p2p` takes the relay flag, world, rank,
//! wire kind and the opposite rank's HCA rkeys directly.

/// The wire kind of the relay (`roce_multi.zig:67 WireKind`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WireKind {
    Verbs,
    Shm,
}

/// Host facts of one rank's relay (`Roce` fields read by `omitP2p`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RelayFacts<'a> {
    pub relay: bool,
    pub world: u32,
    pub me: u32,
    pub wire: WireKind,
    /// `wire.verbs.peer_rkey[(me + 2) % 4]`: the rkeys of the opposite rank's
    /// HCA stripes (zero when no opposite link was connected).
    pub opposite_keys: &'a [u32],
}

/// Only an enabled four-rank verbs relay whose opposite rank holds no rkey
/// omits point-to-point references.
///
/// Upstream: `roce_suite_policy.zig:5  pub fn omitP2p`.
pub fn omit_p2p(r: &RelayFacts<'_>) -> bool {
    if !r.relay || r.world != 4 || r.me >= 4 || r.wire != WireKind::Verbs {
        return false;
    }
    if r.opposite_keys.iter().any(|key| *key != 0) {
        return false;
    }
    true
}

/// The point-to-point partner: `rank ^ 1` when inside the world and not
/// omitted.
///
/// Upstream: `roce_suite_policy.zig:11  pub fn partner`.
pub fn partner(rank: u32, world: u32, omit: bool) -> Option<u32> {
    let peer = rank ^ 1;
    if !omit && peer < world {
        Some(peer)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `roce_suite_policy.zig:16  test "relay suite: only the real
    /// ring topology omits point-to-point references"`. Labelled adaptation:
    /// the fake verbs fabric's ring records are replaced by the host facts it
    /// produces (opposite rank unconnected => both rkeys zero).
    #[test]
    fn relay_suite_only_the_real_ring_topology_omits_point_to_point_references() {
        for rank in 0..4u32 {
            let zero = [0u32, 0];
            let mut facts = RelayFacts {
                relay: true,
                world: 4,
                me: rank,
                wire: WireKind::Verbs,
                opposite_keys: &zero,
            };
            assert!(omit_p2p(&facts));
            assert_eq!(partner(facts.me, facts.world, omit_p2p(&facts)), None);
            facts.relay = false;
            assert!(!omit_p2p(&facts));
            assert_eq!(
                partner(facts.me, facts.world, omit_p2p(&facts)),
                Some(rank ^ 1)
            );
            facts.relay = true;
            facts.world = 3;
            assert!(!omit_p2p(&facts));
            facts.world = 4;
            let linked = [1u32, 0];
            facts.opposite_keys = &linked;
            assert!(!omit_p2p(&facts));
            let linked_second = [0u32, 1];
            facts.opposite_keys = &linked_second;
            assert!(!omit_p2p(&facts));
            facts.opposite_keys = &zero;
            assert!(omit_p2p(&facts));
            facts.wire = WireKind::Shm;
            assert!(!omit_p2p(&facts));
        }
        assert_eq!(partner(2, 3, false), None);
    }

    /// Port-added: rank/world bounds, the omit override and non-four-worlds
    /// refuse the omission.
    #[test]
    fn relay_partner_bounds_and_omit_refusals() {
        for rank in 0..4u32 {
            assert_eq!(partner(rank, 4, false), Some(rank ^ 1));
            assert_eq!(partner(rank, 4, true), None);
        }
        assert_eq!(partner(0, 1, false), None);
        assert_eq!(partner(0, 2, false), Some(1));
        assert_eq!(partner(1, 2, false), Some(0));
        assert_eq!(partner(3, 4, false), Some(2));
        assert_eq!(partner(4, 4, false), None);
        let zero = [0u32, 0];
        assert!(!omit_p2p(&RelayFacts {
            relay: true,
            world: 4,
            me: 4,
            wire: WireKind::Verbs,
            opposite_keys: &zero,
        }));
        assert!(!omit_p2p(&RelayFacts {
            relay: true,
            world: 2,
            me: 0,
            wire: WireKind::Verbs,
            opposite_keys: &zero,
        }));
        assert!(!omit_p2p(&RelayFacts {
            relay: false,
            world: 4,
            me: 0,
            wire: WireKind::Verbs,
            opposite_keys: &zero,
        }));
    }
}
