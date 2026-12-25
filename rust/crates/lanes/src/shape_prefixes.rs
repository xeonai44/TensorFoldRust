//! Bounded draft-tree prefixes share one traversal and copy only the selected
//! shape to its owner's allocator.
//!
//! Port of `zig/src/core/lanes/shape_prefixes.zig` (47 lines).

use crate::shape::{Cursor, Lane, Odds, Shape};

/// A borrowed prefix view of the selected lanes, matching upstream's `view`'s
/// slices (the port's [`Shape`] owns its vectors, so `copy` allocates them).
///
/// Upstream: `shape_prefixes.zig:24  pub fn view`.
pub struct View<'a> {
    pub parents: &'a [i32],
    pub ranks: &'a [u8],
    pub depths: &'a [u8],
    pub expected: f64,
}

/// One best-first traversal's bounded output, independent of the requested
/// prefix width.
///
/// Upstream: `shape_prefixes.zig:6  pub fn Prefixes(comptime capacity: usize)`.
pub struct Prefixes<const CAPACITY: usize> {
    pub parents: [i32; CAPACITY],
    pub ranks: [u8; CAPACITY],
    pub depths: [u8; CAPACITY],
    pub sums: [f64; CAPACITY],
    pub count: usize,
}

impl<const CAPACITY: usize> Default for Prefixes<CAPACITY> {
    fn default() -> Self {
        Prefixes {
            parents: [0; CAPACITY],
            ranks: [0; CAPACITY],
            depths: [0; CAPACITY],
            sums: [0.0; CAPACITY],
            count: 0,
        }
    }
}

impl<const CAPACITY: usize> Prefixes<CAPACITY> {
    /// The first `lanes` lanes of one traversal of `odds` capped at `depth_cap`.
    ///
    /// Upstream: `shape_prefixes.zig:17  pub fn init`.
    pub fn init(odds: Odds, lanes: usize, depth_cap: usize) -> Self {
        assert!(lanes <= CAPACITY);
        let mut out = Prefixes::default();
        let mut cursor = Cursor::init(odds, if lanes > 0 { depth_cap } else { 0 });
        while out.count < lanes {
            let Some(lane) = cursor.next() else { break };
            let i = out.count;
            out.parents[i] = lane.parent;
            out.ranks[i] = lane.rank;
            out.depths[i] = lane.depth;
            out.sums[i] = cursor.expected();
            out.count += 1;
        }
        out
    }

    /// The selected shape as borrowed slices.
    ///
    /// Upstream: `shape_prefixes.zig:35  pub fn view`.
    pub fn view(&self, lanes: usize) -> View<'_> {
        let n = lanes.min(self.count);
        View {
            parents: &self.parents[..n],
            ranks: &self.ranks[..n],
            depths: &self.depths[..n],
            expected: if n == 0 { 0.0 } else { self.sums[n - 1] },
        }
    }

    /// The selected shape owned by the caller.
    ///
    /// Upstream: `shape_prefixes.zig:40  pub fn copy`.
    pub fn copy(&self, lanes: usize) -> Shape {
        let s = self.view(lanes);
        Shape {
            parents: s.parents.to_vec(),
            ranks: s.ranks.to_vec(),
            depths: s.depths.to_vec(),
            expected: s.expected,
        }
    }

    /// One lane's prefix entry, as upstream's `Cursor.Lane` exposes.
    pub fn lane(&self, index: usize) -> Option<Lane> {
        if index >= self.count {
            return None;
        }
        Some(Lane {
            parent: self.parents[index],
            rank: self.ranks[index],
            depth: self.depths[index],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shape::{best, MAX_DEPTH, RANKS};

    /// Port-added: prefix entries and sums match `shape::best` and the owning
    /// copy for every width (upstream shape_prefixes.zig:17-46 has no inline
    /// test).
    #[test]
    fn prefixes_view_and_copy_match_best_at_every_width() {
        let o = Odds::new([0.75, 0.08, 0.02, 0.01], 3.0);
        let p: Prefixes<16> = Prefixes::init(o, 10, MAX_DEPTH);
        for lanes in 0..=p.count {
            let v = p.view(lanes);
            let c = p.copy(lanes);
            let want = best(&o, lanes, MAX_DEPTH);
            assert_eq!(want.parents, v.parents);
            assert_eq!(want.ranks, v.ranks);
            assert_eq!(want.depths, v.depths);
            assert_eq!(want.parents, c.parents);
            assert_eq!(want.ranks, c.ranks);
            assert_eq!(want.depths, c.depths);
            assert_eq!(want.expected.to_bits(), v.expected.to_bits());
            assert_eq!(want.expected.to_bits(), c.expected.to_bits());
        }
    }

    /// Port-added: zero lanes yields an empty shape and a depth cap clamps the
    /// lanes; sums are one per lane.
    #[test]
    fn prefixes_zero_lanes_and_depth_cap() {
        let o = Odds::new([0.5, 0.25, 0.0, 0.0], 1.0);
        let empty: Prefixes<4> = Prefixes::init(o, 0, 4);
        assert_eq!(empty.count, 0);
        assert_eq!(empty.view(4).expected, 0.0);
        let shallow: Prefixes<8> = Prefixes::init(o, 8, 1);
        assert!(shallow.count <= RANKS);
        assert_eq!(shallow.count, 4);
        let mut sum = 0.0;
        for i in 0..shallow.count {
            assert_eq!(shallow.depths[i], 0);
            assert_eq!(shallow.lane(i).unwrap().depth, 0);
            sum += shallow.sums[i];
        }
        assert!(sum > 0.0);
        let view = shallow.view(shallow.count);
        assert_eq!(view.expected, shallow.sums[shallow.count - 1]);
        assert!(shallow.lane(shallow.count).is_none());
    }
}
