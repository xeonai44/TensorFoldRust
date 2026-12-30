//! Frozen preceding-release planner and traversal, for CPU equivalence only.
//!
//! Port of `zig/src/core/lanes/plan_before_test.zig` (105 lines): `own`,
//! `Candidate`, `bestShape`, `levels`, `chainExpected` and `pick`. Allocators
//! and `deinit` become owned `Vec`s (Rust drops losing shapes automatically).

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use tensorfold_lanes::plan_lanes::{CHAIN_GRAFTS, Costs, Grafts, Pick, SIZES};
use tensorfold_lanes::shape::{self, MAX_DEPTH, Odds, RANKS, Shape};

fn own(c: &Costs<'_>, choice: usize) -> f64 {
    match c.measured {
        Some(m) => m[choice].median(),
        None => 0.0,
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Candidate {
    parent: i32,
    depth: u8,
    rank: u8,
    reach: u64,
    value: u64,
}

/// Prior best-first traversal, ordered by each lane's chance of being reached
/// and taken. Upstream: `plan_before_test.zig:26  pub fn bestShape`.
pub fn best_shape(o: Odds, lanes: usize, depth_cap: usize) -> Shape {
    let mut parents: Vec<i32> = Vec::new();
    let mut rs: Vec<u8> = Vec::new();
    let mut ds: Vec<u8> = Vec::new();
    // Same insertion-order tie rule as `shape::best` (shape.rs's documented
    // priority-queue order): highest value, ties to the earlier push.
    let mut queue: BinaryHeap<(u64, Reverse<u64>, Candidate)> = BinaryHeap::new();
    let cap = depth_cap.min(MAX_DEPTH);
    let mut expected: f64 = 0.0;
    let mut seq: u64 = 0;
    if lanes > 0 && cap > 0 {
        let first = Candidate {
            parent: -1,
            depth: 0,
            rank: 0,
            reach: 1.0f64.to_bits(),
            value: o.chance(0, 0).to_bits(),
        };
        queue.push((first.value, Reverse(seq), first));
        seq += 1;
    }
    while parents.len() < lanes {
        let Some((_, _, c)) = queue.pop() else {
            break;
        };
        let lane = parents.len() as i32;
        parents.push(c.parent);
        rs.push(c.rank);
        ds.push(c.depth);
        expected += f64::from_bits(c.value);
        if (c.rank as usize) + 1 < RANKS {
            let next = Candidate {
                parent: c.parent,
                depth: c.depth,
                rank: c.rank + 1,
                reach: c.reach,
                value: (f64::from_bits(c.reach) * o.chance(c.depth as usize, c.rank as usize + 1))
                    .to_bits(),
            };
            queue.push((next.value, Reverse(seq), next));
            seq += 1;
        }
        if (c.depth as usize) + 1 < cap {
            let next = Candidate {
                parent: lane,
                depth: c.depth + 1,
                rank: 0,
                reach: c.value,
                value: (f64::from_bits(c.value) * o.chance(c.depth as usize + 1, 0)).to_bits(),
            };
            queue.push((next.value, Reverse(seq), next));
            seq += 1;
        }
    }
    Shape {
        parents,
        ranks: rs,
        depths: ds,
        expected,
    }
}

fn levels(s: &Shape) -> usize {
    let most = s.depths.iter().copied().max().unwrap_or(0);
    if s.depths.is_empty() {
        0
    } else {
        most as usize + 1
    }
}

/// The head's chain of `depth` drafts: tokens it is expected to land (the
/// bonus token not counted).
fn chain_expected(o: &Odds, depth: usize) -> f64 {
    let mut total: f64 = 0.0;
    let mut reach: f64 = 1.0;
    for d in 0..depth {
        reach *= o.chance(d.min(shape::MAX_DEPTH - 1), 0);
        total += reach;
    }
    total
}

/// Preceding release pick. Upstream: `plan_before_test.zig:68  pub fn pick`.
pub fn pick(
    o: Odds,
    c: &Costs<'_>,
    cap: u32,
    depth_cap: usize,
    grafts: Option<Grafts>,
    wider: bool,
) -> Pick {
    let mut best = Pick::default();
    let mut best_rate: f64 = -1.0;
    for (i, &n) in SIZES.iter().enumerate() {
        if n > cap {
            break;
        }
        let t = best_shape(o, n as usize, depth_cap);
        let priced = if t.is_chain() {
            c.round(1 + t.parents.len(), levels(&t))
        } else {
            c.tree_round(1 + t.parents.len(), levels(&t))
        };
        let cost = match priced {
            Some(p) => p + own(c, i),
            None => continue,
        };
        let rate = (1.0 + t.expected) / cost;
        if rate > best_rate {
            let expected = 1.0 + t.expected;
            best = Pick {
                choice: i,
                tree: Some(t),
                depth: 0,
                grafts: 0,
                expected,
            };
            best_rate = rate;
        }
    }
    if let Some(g) = grafts {
        if g.rows > 0 {
            for d in 1..=(4.min(cap as usize)) {
                let rows = (g.rows as usize).min((cap as usize).saturating_sub(d)) as u32;
                let cost = match c.round(1 + d + rows as usize, d) {
                    Some(v) => v + own(c, CHAIN_GRAFTS),
                    None => continue,
                };
                let expected = 1.0 + chain_expected(&o, d.min(depth_cap)) + g.hit * rows as f64;
                if expected / cost > best_rate {
                    best = Pick {
                        choice: CHAIN_GRAFTS,
                        tree: None,
                        depth: d as u32,
                        grafts: rows,
                        expected,
                    };
                    best_rate = expected / cost;
                }
            }
        }
    }
    if wider && best.choice + 1 < SIZES.len() && SIZES[best.choice + 1] <= cap {
        let t = best_shape(o, SIZES[best.choice + 1] as usize, depth_cap);
        let expected = 1.0 + t.expected;
        best = Pick {
            choice: best.choice + 1,
            tree: Some(t),
            depth: 0,
            grafts: 0,
            expected,
        };
    }
    best
}
