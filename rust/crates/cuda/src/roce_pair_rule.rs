//! The /24 rule both RoCE paths pair HCAs by (`roce_pairs.zig` here,
//! `fabric/tp/roce_multi_pairs.zig`): std only.
//!
//! Port of `zig/src/cuda/roce_pair_rule.zig` (106 lines).

/// Two RoCE v2 GIDs (`::ffff:a.b.c.d`) on one IPv4 /24.
///
/// Upstream: `roce_pair_rule.zig:5  pub fn sameNet`.
pub fn same_net(a: [u8; 16], b: [u8; 16]) -> bool {
    a[12..15] == b[12..15]
}

/// A plan record that cannot be built.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BadRecord;

impl std::fmt::Display for BadRecord {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("bad record")
    }
}

impl std::error::Error for BadRecord {}

/// One peer's stripes: stripe `s` leaves on our HCA `mine[s]` and lands on
/// the peer's HCA `theirs[s]`.
///
/// Upstream: `roce_pair_rule.zig:13  pub const Pairs`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pairs<const MAX_HCAS: usize> {
    pub n: u32,
    pub mine: [u32; MAX_HCAS],
    pub theirs: [u32; MAX_HCAS],
}

impl<const MAX_HCAS: usize> Default for Pairs<MAX_HCAS> {
    fn default() -> Pairs<MAX_HCAS> {
        Pairs {
            n: 0,
            mine: [0; MAX_HCAS],
            theirs: [0; MAX_HCAS],
        }
    }
}

/// Every peer's pairs by rank (this rank's unused), each with `stripes` of
/// them: the kernel's flags a peer.
///
/// Upstream: `roce_pair_rule.zig:20  pub const Plan`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan<const MAX_PEERS: usize, const MAX_HCAS: usize> {
    pub stripes: u32,
    pub pairs: [Pairs<MAX_HCAS>; MAX_PEERS],
}

impl<const MAX_PEERS: usize, const MAX_HCAS: usize> Default for Plan<MAX_PEERS, MAX_HCAS> {
    fn default() -> Plan<MAX_PEERS, MAX_HCAS> {
        Plan {
            stripes: 0,
            pairs: std::array::from_fn(|_| Pairs::default()),
        }
    }
}

/// Our k-th HCA on a /24 pairs with the peer's k-th on it; one past the
/// peer's count there misses that peer.
///
/// Upstream: `roce_pair_rule.zig:26  pub fn pairsOf`.
pub fn pairs_of<const MAX_HCAS: usize>(mine: &[[u8; 16]], theirs: &[[u8; 16]]) -> Pairs<MAX_HCAS> {
    let mut out = Pairs::default();
    for (i, g) in mine.iter().enumerate() {
        let mut k: usize = 0;
        for h in &mine[..i] {
            k += usize::from(same_net(*h, *g));
        }
        for (j, h) in theirs.iter().enumerate() {
            if same_net(*h, *g) {
                if k == 0 {
                    out.mine[out.n as usize] = i as u32;
                    out.theirs[out.n as usize] = j as u32;
                    out.n += 1;
                    break;
                }
                k -= 1;
            }
        }
    }
    out
}

/// The peers' pairs as a plan (`per[me]` unused): equal stripes to every
/// peer, at least one, each HCA used.
///
/// Upstream: `roce_pair_rule.zig:45  pub fn plan`.
///
/// # Errors
/// [`BadRecord`] for too many peers, no HCA or too many, an unequal or zero
/// stripe count, or an HCA no peer is reached through.
pub fn plan<const MAX_HCAS: usize, const MAX_PEERS: usize>(
    per: &[Pairs<MAX_HCAS>],
    me: usize,
    n_hca: u32,
) -> Result<Plan<MAX_PEERS, MAX_HCAS>, BadRecord> {
    if per.len() > MAX_PEERS || n_hca == 0 || n_hca as usize > MAX_HCAS {
        return Err(BadRecord);
    }
    let mut out = Plan::default();
    let mut used = [false; MAX_HCAS];
    for (r, pp) in per.iter().enumerate() {
        if r == me {
            continue;
        }
        if pp.n == 0 || (out.stripes != 0 && pp.n != out.stripes) {
            return Err(BadRecord);
        }
        out.stripes = pp.n;
        out.pairs[r] = *pp;
        for &i in &pp.mine[..pp.n as usize] {
            used[i as usize] = true;
        }
    }
    // An HCA no peer is reached through is a cable nobody chose: refused, so
    // the caller keeps its fallback.
    for &u in &used[..n_hca as usize] {
        if !u {
            return Err(BadRecord);
        }
    }
    if out.stripes == 0 {
        return Err(BadRecord);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gid(a: u8, b: u8, c: u8, d: u8) -> [u8; 16] {
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, a, b, c, d]
    }

    /// Mirrors roce_pair_rule.zig:71: a switch pairs the same-numbered HCAs,
    /// two rails pair by /24, a ring of three gives each peer its own link.
    #[test]
    fn a_switch_pairs_same_numbered_hcas_and_a_ring_gives_each_peer_its_link() {
        let sw = pairs_of::<2>(
            &[gid(10, 0, 0, 1), gid(10, 0, 0, 2)],
            &[gid(10, 0, 0, 3), gid(10, 0, 0, 4)],
        );
        assert_eq!(sw.n, 2);
        assert_eq!(sw.theirs, [0, 1]);

        let ours = [gid(198, 51, 100, 10), gid(198, 51, 101, 10)];
        // Listed the other way round.
        let rails = pairs_of::<2>(&ours, &[gid(198, 51, 101, 11), gid(198, 51, 100, 11)]);
        assert_eq!(rails.mine, [0, 1]);
        assert_eq!(rails.theirs, [1, 0]);

        // Rank r's HCA 0 is cabled to rank r + 1's HCA 1, one /24 a link.
        let ring = [
            [gid(10, 41, 0, 1), gid(10, 41, 2, 2)],
            [gid(10, 41, 1, 1), gid(10, 41, 0, 2)],
            [gid(10, 41, 2, 1), gid(10, 41, 1, 2)],
        ];
        let per: Vec<Pairs<2>> = (0..3).map(|p| pairs_of::<2>(&ring[0], &ring[p])).collect();
        assert_eq!(
            per[1],
            Pairs {
                n: 1,
                mine: [0, 0],
                theirs: [1, 0]
            }
        );
        assert_eq!(
            per[2],
            Pairs {
                n: 1,
                mine: [1, 0],
                theirs: [0, 0]
            }
        );
        let p = plan::<2, 8>(&per, 0, 2).expect("plan");
        assert_eq!(p.stripes, 1);
        assert_eq!(p.pairs[2], per[2]);
        // The other side's view of each link comes back to the same two HCAs.
        assert_eq!(
            pairs_of::<2>(&ring[1], &ring[0]),
            Pairs {
                n: 1,
                mine: [1, 0],
                theirs: [0, 0]
            }
        );
    }

    /// Mirrors roce_pair_rule.zig:96: the plan refuses unequal stripes, a
    /// peer out of reach, an HCA reaching nobody and no HCA at all.
    #[test]
    fn the_plan_refuses_unequal_stripes_unreachable_hcas_and_no_hcas() {
        let one = Pairs::<2> {
            n: 1,
            mine: [0, 0],
            theirs: [0, 0],
        };
        let two = Pairs::<2> {
            n: 2,
            mine: [0, 1],
            theirs: [0, 1],
        };
        let second = Pairs::<2> {
            n: 1,
            mine: [1, 0],
            theirs: [0, 0],
        };
        assert_eq!(
            plan::<2, 8>(&[Pairs::default(), two, one], 0, 2),
            Err(BadRecord)
        );
        // A ring of four: no rank 2.
        assert_eq!(
            plan::<2, 8>(&[Pairs::default(), one, Pairs::default(), second], 0, 2),
            Err(BadRecord)
        );
        // HCA 1 cabled to nobody's.
        assert_eq!(
            plan::<2, 8>(&[Pairs::default(), one, one], 0, 2),
            Err(BadRecord)
        );
        assert_eq!(
            plan::<2, 8>(&[Pairs::default(), one, second], 0, 0),
            Err(BadRecord)
        );
        assert_eq!(
            plan::<2, 8>(&[two, Pairs::default(), two], 1, 2)
                .expect("plan")
                .stripes,
            2
        );
        assert_eq!(
            plan::<2, 8>(&[Pairs::default(), one, second], 0, 2)
                .expect("plan")
                .stripes,
            1
        );
    }
}
