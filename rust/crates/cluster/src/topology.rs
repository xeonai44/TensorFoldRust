//! The cluster's wiring from every node's ports: which port reaches
//! which node, at what rate, and the graph's shape.
//!
//! Port of `zig/src/cluster/topology.zig` (167 lines). The adjacency
//! rides the fixed 64-rank bit grid where upstream's does.

#[cfg(test)]
use crate::probe;
#[cfg(test)]
use crate::probe_fixtures;
use crate::node;

/// One cable: node `a`'s port to node `b`'s port (indices into the node
/// list and their port lists) (upstream topology.zig:6 Edge).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Edge {
    pub a: u16,
    pub a_port: u8,
    pub b: u16,
    pub b_port: u8,
    pub gbps: u32,
    pub kind: node::LinkKind,
    pub up: bool,
}

/// Every cable whose two ends both report it: a port's peer GID equals
/// the other node's port GID, both ways (upstream topology.zig:17
/// edges).
pub fn edges(nodes: &[node::Inventory]) -> Vec<Edge> {
    let mut out = Vec::new();
    for (i, n) in nodes.iter().enumerate() {
        for (pi, p) in n.ports().iter().enumerate() {
            if p.peer_gid == node::NO_GID {
                continue;
            }
            for (j, m) in nodes[i + 1..].iter().enumerate() {
                let Some(q) = m.port_by_gid(&p.peer_gid) else {
                    continue;
                };
                let back = &m.ports()[q as usize];
                if back.peer_gid != p.gid {
                    continue;
                }
                out.push(Edge {
                    a: i as u16,
                    a_port: pi as u8,
                    b: (i + 1 + j) as u16,
                    b_port: q,
                    gbps: p.gbps.min(back.gbps),
                    kind: p.kind,
                    up: p.up && back.up,
                });
            }
        }
    }
    out
}

/// The graph's shapes (upstream topology.zig:42 Shape).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    Single,
    Pair,
    Chain,
    Ring,
    Star,
    Mesh,
    Partial,
    Split,
}

/// The graph of up edges over `n` nodes; several cables between one pair
/// count once (upstream topology.zig:45 shape).
pub fn shape(n: usize, es: &[Edge]) -> Shape {
    if n <= 1 {
        return Shape::Single;
    }
    const ADJ_MAX: usize = 64;
    if n > ADJ_MAX {
        return Shape::Partial;
    }
    let mut adj = [[false; ADJ_MAX]; ADJ_MAX];
    for e in es {
        if !e.up {
            continue;
        }
        adj[e.a as usize][e.b as usize] = true;
        adj[e.b as usize][e.a as usize] = true;
    }
    let mut pairs = 0usize;
    let mut max_deg = 0usize;
    let mut deg2 = 0usize;
    for row in adj[..n].iter() {
        let mut d = 0usize;
        for v in row[..n].iter() {
            d += *v as usize;
        }
        pairs += d;
        max_deg = max_deg.max(d);
        deg2 += (d == 2) as usize;
    }
    pairs /= 2;
    if !connected(n, &adj) {
        return Shape::Split;
    }
    if pairs == n * (n - 1) / 2 {
        return if n == 2 { Shape::Pair } else { Shape::Mesh };
    }
    if deg2 == n && pairs == n {
        return Shape::Ring;
    }
    if pairs == n - 1 && max_deg <= 2 {
        return Shape::Chain;
    }
    if pairs == n - 1 && max_deg == n - 1 {
        return Shape::Star;
    }
    Shape::Partial
}

fn connected(n: usize, adj: &[[bool; 64]; 64]) -> bool {
    let mut seen = [false; 64];
    let mut stack = [0usize; 64];
    let mut top = 1usize;
    stack[0] = 0;
    seen[0] = true;
    let mut count = 1usize;
    while top > 0 {
        top -= 1;
        let v = stack[top];
        for w in 0..n {
            if !adj[v][w] || seen[w] {
                continue;
            }
            seen[w] = true;
            stack[top] = w;
            top += 1;
            count += 1;
        }
    }
    count == n
}

/// Total up bandwidth between nodes `a` and `b` in Gb/s (0 when no cable
/// joins them) (upstream topology.zig:95 pairGbps).
pub fn pair_gbps(es: &[Edge], a: u16, b: u16) -> u32 {
    es.iter()
        .filter(|e| e.up && ((e.a == a && e.b == b) || (e.a == b && e.b == a)))
        .map(|e| e.gbps)
        .sum()
}

/// The inventories of `n` fake Macs wired by `cables` (upstream
/// topology.zig:107 wired).
#[cfg(test)]
fn wired(n: u8, cables: &[probe_fixtures::Cable]) -> Vec<node::Inventory> {
    (0..n)
        .map(|i| {
            let t = probe_fixtures::render(i, 6, cables);
            probe::inventory(&probe_fixtures::texts(
                "n",
                probe_fixtures::SYSCTL_A,
                t.0.as_bytes(),
                t.1.as_bytes(),
            ))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_macs_with_six_cables_form_a_mesh_three_cables_a_chain_or_a_star_a_cut_makes_a_split() {
        // upstream topology.zig:116's test
        let mesh = [
            probe_fixtures::Cable { a: 0, a_bus: 1, b: 3, b_bus: 1 },
            probe_fixtures::Cable { a: 0, a_bus: 2, b: 2, b_bus: 2 },
            probe_fixtures::Cable { a: 0, a_bus: 3, b: 1, b_bus: 3 },
            probe_fixtures::Cable { a: 1, a_bus: 1, b: 2, b_bus: 1 },
            probe_fixtures::Cable { a: 1, a_bus: 2, b: 3, b_bus: 2 },
            probe_fixtures::Cable { a: 2, a_bus: 3, b: 3, b_bus: 3 },
        ];
        let nodes = wired(4, &mesh);
        let es = edges(&nodes);
        assert_eq!(es.len(), 6);
        assert_eq!(shape(4, &es), Shape::Mesh);
        assert_eq!(pair_gbps(&es, 2, 0), 80);
        for e in &es {
            assert!(e.up && e.gbps == 80 && e.kind == node::LinkKind::Tb5);
        }
        let chain = wired(4, &[mesh[2], mesh[3], mesh[5]]);
        assert_eq!(shape(4, &edges(&chain)), Shape::Chain);
        let star = wired(4, &mesh[..3]);
        assert_eq!(shape(4, &edges(&star)), Shape::Star);
        let split = wired(4, &[mesh[0], mesh[3]]);
        assert_eq!(shape(4, &edges(&split)), Shape::Split);
        assert_eq!(
            shape(
                2,
                &[Edge {
                    a: 0,
                    a_port: 0,
                    b: 1,
                    b_port: 0,
                    gbps: 80,
                    kind: node::LinkKind::Tb5,
                    up: true,
                }]
            ),
            Shape::Pair
        );
    }

    #[test]
    fn the_lent_clusters_real_probes_form_a_full_mesh_at_80() {
        // upstream topology.zig:136's test, gated on TF_CLUSTER_PROBES
        let Ok(root) = std::env::var("TF_CLUSTER_PROBES") else {
            return;
        };
        let mut nodes: Vec<node::Inventory> = Vec::new();
        for name in ["node-a", "node-b", "node-c", "node-d"] {
            let read = |file: &str| -> std::io::Result<Vec<u8>> {
                std::fs::read(format!("{root}/{name}/{file}"))
            };
            let Ok(sysctl) = read("sysctl.txt") else {
                return;
            };
            let Ok(displays) = read("displays.txt") else {
                return;
            };
            let Ok(thunderbolt) = read("thunderbolt.txt") else {
                return;
            };
            let Ok(devinfo) = read("ibv_devinfo.txt") else {
                return;
            };
            let Ok(df) = read("df.txt") else {
                return;
            };
            nodes.push(probe::inventory(&probe::Texts {
                name,
                sysctl: &sysctl,
                displays: &displays,
                thunderbolt: &thunderbolt,
                devinfo: &devinfo,
                df: &df,
                mount: "/System/Volumes/Data",
            }));
        }
        let es = edges(&nodes);
        assert_eq!(shape(4, &es), Shape::Mesh);
        assert_eq!(es.len(), 6);
        for e in &es {
            assert!(e.up && e.gbps == 80);
        }
        for n in &nodes {
            assert_eq!(n.memory, 512 * node::GIB);
            assert_eq!(n.gpu_cores, 80);
            assert_eq!(n.ports().len(), 6);
        }
    }
}
