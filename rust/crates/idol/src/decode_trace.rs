//! Optional per-level decode topology, independent of the device decoder.
//!
//! Port of `zig/src/families/idol/decode_trace.zig` (46 lines). Upstream's
//! `FailingAllocator` test proves a failed `capture` leaves the level empty and
//! balances allocations across its three allocations; safe Rust's `Vec` has no
//! injectable failing-allocator seam (allocation aborts), so the mirrored test
//! below is a port-added adaptation that checks the observable capture contract
//! and the gap is documented here.

use crate::decoder_config as dc;
use crate::octree::Level;

const MAX_LEVEL: usize = dc::MAX_LEVEL as usize;

/// Each level's parents and their counts, kept when a caller asks (for
/// comparing a run's topology).
///
/// Upstream: `decode_trace.zig:7  pub const Trace`.
#[derive(Clone, Debug, PartialEq)]
pub struct Trace {
    pub parents: [Vec<[u32; 3]>; MAX_LEVEL],
    pub counts: [Vec<u32>; MAX_LEVEL],
    pub probs: [Vec<f32>; MAX_LEVEL],
}

impl Default for Trace {
    fn default() -> Self {
        Trace {
            parents: std::array::from_fn(|_| Vec::new()),
            counts: std::array::from_fn(|_| Vec::new()),
            probs: std::array::from_fn(|_| Vec::new()),
        }
    }
}

impl Trace {
    /// Free every captured level and reset the trace.
    ///
    /// Upstream: `decode_trace.zig:12  pub fn deinit`.
    pub fn deinit(&mut self) {
        *self = Trace::default();
    }
}

/// Keep `level`'s parents and counts and its probabilities at `index`.
///
/// Upstream: `decode_trace.zig:22  pub fn capture` (upstream returns
/// `!void` for its three allocations; safe Rust clones allocate infallibly).
pub fn capture(t: &mut Trace, index: usize, level: &Level, probs: &[f32]) {
    let parents = level.coords.clone();
    let counts = level.counts.clone();
    let probs_copy = probs.to_vec();
    t.parents[index] = parents;
    t.counts[index] = counts;
    t.probs[index] = probs_copy;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors decode_trace.zig:33 (`port-added` adaptation: safe Rust has no
    /// FailingAllocator seam): capture leaves uncaptured levels empty, keeps
    /// independent copies of the source, and replaces a level on recapture.
    #[test]
    fn trace_capture_leaves_uncaptured_levels_empty_and_stores_independent_copies() {
        let mut level = Level {
            coords: vec![[0, 0, 0]],
            counts: vec![1],
        };
        let mut probs = [1.0f32];
        let mut trace = Trace::default();
        capture(&mut trace, 0, &level, &probs);
        assert_eq!(vec![[0u32, 0, 0]], trace.parents[0]);
        assert_eq!(vec![1u32], trace.counts[0]);
        assert_eq!(vec![1.0f32], trace.probs[0]);
        for l in 1..MAX_LEVEL {
            assert!(trace.parents[l].is_empty());
            assert!(trace.counts[l].is_empty());
            assert!(trace.probs[l].is_empty());
        }
        // mutating the source and probs after capture does not leak into the trace
        level.coords.push([1, 0, 0]);
        level.counts[0] = 9;
        probs[0] = 0.25;
        assert_eq!(vec![[0u32, 0, 0]], trace.parents[0]);
        assert_eq!(vec![1u32], trace.counts[0]);
        assert_eq!(vec![1.0f32], trace.probs[0]);
        // recapturing replaces the level
        capture(&mut trace, 0, &level, &probs);
        assert_eq!(2, trace.parents[0].len());
        assert_eq!(vec![9u32], trace.counts[0]);
        assert_eq!(vec![0.25f32], trace.probs[0]);
        trace.deinit();
        assert!(trace.parents[0].is_empty());
        assert!(trace.counts[0].is_empty());
        assert!(trace.probs[0].is_empty());
    }
}
