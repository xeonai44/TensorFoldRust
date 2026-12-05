//! Bringing a cluster up: every node's membership over its links until
//! one settled view agrees on the plan's digest.
//!
//! Port of `zig/src/cluster/bringup.zig` (69 lines).

use crate::fake_net::Net;
use crate::membership;
use crate::node;
use crate::topology;

/// The bring-up's result (upstream bringup.zig:8 Report).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Report {
    pub nodes: u32,
    pub leader: node::NodeId,
    pub epoch: u64,
    pub plan: u64,
    /// Simulated time from the first hello to every node agreeing on the
    /// plan.
    pub agreed_ms: u64,
}

/// The bring-up's failures (upstream bringup.zig:17 Error).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BringupError {
    NeverSettled,
    NeverAgreed,
}

/// Every node in this process on the in-memory network, cabled as the
/// inventories' edges say (fake hosts, tests) (upstream bringup.zig:20
/// simulate).
pub fn simulate(
    invs: &[node::Inventory],
    edges: &[topology::Edge],
    plan_digest: u64,
) -> Result<Report, BringupError> {
    let n = invs.len() as u8;
    let net = Net::init(n, node::MAX_PORTS as u8);
    for e in edges {
        if e.up {
            net.cable(e.a as u8, e.a_port, e.b as u8, e.b_port);
        }
    }
    let mut ms: Vec<membership::Membership> = invs
        .iter()
        .map(|inv| membership::Membership::new(membership::Config::default(), inv.clone(), 1))
        .collect();
    let mut now = 0u64;
    let step = 10 * 1_000_000;
    let mut planned = false;
    while now < 30 * 1_000_000_000 {
        now += step;
        for (i, m) in ms.iter_mut().enumerate() {
            let mut t = net.transport(i as u8);
            m.step(now, &mut t, None).unwrap();
        }
        let settled = ms
            .iter()
            .all(|m| m.settled() && m.ids.len() == n as usize);
        if !settled {
            continue;
        }
        if !planned {
            for m in &mut ms {
                m.set_plan(plan_digest);
            }
            planned = true;
            continue;
        }
        if ms.iter().all(|m| m.agreed(plan_digest)) {
            return Ok(Report {
                nodes: n as u32,
                leader: ms[0].leader,
                epoch: ms[0].me.epoch,
                plan: plan_digest,
                agreed_ms: now / 1_000_000,
            });
        }
    }
    if planned {
        Err(BringupError::NeverAgreed)
    } else {
        Err(BringupError::NeverSettled)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::probe;
    use crate::probe_fixtures;

    #[test]
    fn four_fake_studios_in_a_mesh_settle_and_agree_on_a_plan_a_split_pair_never_does() {
        // upstream bringup.zig:49's test
        let mesh = [
            probe_fixtures::Cable { a: 0, a_bus: 1, b: 3, b_bus: 1 },
            probe_fixtures::Cable { a: 0, a_bus: 2, b: 2, b_bus: 2 },
            probe_fixtures::Cable { a: 0, a_bus: 3, b: 1, b_bus: 3 },
            probe_fixtures::Cable { a: 1, a_bus: 1, b: 2, b_bus: 1 },
            probe_fixtures::Cable { a: 1, a_bus: 2, b: 3, b_bus: 2 },
            probe_fixtures::Cable { a: 2, a_bus: 3, b: 3, b_bus: 3 },
        ];
        let invs: Vec<node::Inventory> = (0..4u8)
            .map(|i| {
                let t = probe_fixtures::render(i, 4, &mesh);
                probe::inventory(&probe_fixtures::texts(
                    "n",
                    probe_fixtures::SYSCTL_A,
                    t.0.as_bytes(),
                    t.1.as_bytes(),
                ))
            })
            .collect();
        let es = topology::edges(&invs);
        let r = simulate(&invs, &es, 0xabc).unwrap();
        assert_eq!(r.nodes, 4);
        assert!(r.agreed_ms < 2000);
        let lowest = invs.iter().map(|inv| inv.id).min().unwrap();
        assert_eq!(lowest, r.leader);
        assert_eq!(
            simulate(&invs, &es[..1], 0xabc),
            Err(BringupError::NeverSettled)
        );
    }
}
