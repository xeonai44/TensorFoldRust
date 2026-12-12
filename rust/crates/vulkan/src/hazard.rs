//! Byte ranges that dispatches in the open command buffer have read or
//! written since the last barrier.
//!
//! Port of `zig/src/vulkan/hazard.zig` (82 lines).

/// A byte range of one buffer, by handle.
///
/// Upstream: `hazard.zig:5  pub const Range`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Range {
    pub buffer: usize,
    pub start: u64,
    pub end: u64,
}

const MAX_WRITTEN: usize = 256;
const MAX_READ: usize = 1024;

/// The ranges dispatches in the open command buffer have touched since the
/// last barrier.
///
/// Upstream: `hazard.zig:10  pub const Hazards`.
pub struct Hazards {
    written: [Range; MAX_WRITTEN],
    read: [Range; MAX_READ],
    n_written: usize,
    n_read: usize,
    /// A list ran out of room: the next dispatch waits, which covers
    /// everything not tracked.
    pub full: bool,
}

impl Default for Hazards {
    fn default() -> Hazards {
        Hazards {
            written: [Range::default(); MAX_WRITTEN],
            read: [Range::default(); MAX_READ],
            n_written: 0,
            n_read: 0,
            full: false,
        }
    }
}

impl Hazards {
    /// Forgets every tracked range, as a barrier does.
    ///
    /// Upstream: `hazard.zig:18  pub fn clear`.
    pub fn clear(&mut self) {
        self.n_written = 0;
        self.n_read = 0;
        self.full = false;
    }

    /// Whether nothing is tracked.
    ///
    /// Upstream: `hazard.zig:24  pub fn empty`.
    pub fn empty(&self) -> bool {
        self.n_written == 0 && self.n_read == 0 && !self.full
    }

    /// Whether a dispatch that reads `reads` and writes `writes` must wait for
    /// the dispatches tracked so far.
    ///
    /// Upstream: `hazard.zig:29  pub fn conflicts`.
    pub fn conflicts(&self, reads: &[Range], writes: &[Range]) -> bool {
        if self.full {
            return true;
        }
        if reads
            .iter()
            .any(|&r| hits(&self.written[..self.n_written], r))
        {
            return true;
        }
        writes.iter().any(|&w| {
            hits(&self.written[..self.n_written], w) || hits(&self.read[..self.n_read], w)
        })
    }

    /// Tracks a dispatch that has been recorded without a barrier after it.
    ///
    /// Upstream: `hazard.zig:37  pub fn add`.
    pub fn add(&mut self, reads: &[Range], writes: &[Range]) {
        if self.n_read + reads.len() > MAX_READ || self.n_written + writes.len() > MAX_WRITTEN {
            self.full = true;
            return;
        }
        self.read[self.n_read..][..reads.len()].copy_from_slice(reads);
        self.n_read += reads.len();
        self.written[self.n_written..][..writes.len()].copy_from_slice(writes);
        self.n_written += writes.len();
    }
}

fn hits(tracked: &[Range], r: Range) -> bool {
    tracked
        .iter()
        .any(|t| t.buffer == r.buffer && t.start < r.end && r.start < t.end)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn span(buffer: usize, start: u64, end: u64) -> Range {
        Range { buffer, start, end }
    }

    /// Mirrors hazard.zig:60: a read of earlier writes, or a write over
    /// earlier reads or writes, waits; reads beside reads and other ranges do
    /// not.
    #[test]
    fn overlaps_wait_and_disjoint_ranges_do_not() {
        let mut h = Hazards::default();
        h.add(&[span(1, 0, 64)], &[span(2, 0, 32)]);
        assert!(h.conflicts(&[span(2, 16, 48)], &[]));
        assert!(h.conflicts(&[], &[span(2, 31, 40)]));
        assert!(h.conflicts(&[], &[span(1, 63, 80)]));
        assert!(!h.conflicts(&[span(1, 0, 64)], &[span(3, 0, 8)]));
        assert!(!h.conflicts(&[span(2, 32, 64)], &[span(1, 64, 128)]));
        assert!(!h.conflicts(&[span(4, 0, 64)], &[span(5, 0, 32)]));
    }

    /// Mirrors hazard.zig:71: a barrier clears the tracked ranges, and a full
    /// list makes the next dispatch wait.
    #[test]
    fn a_barrier_clears_and_a_full_list_waits() {
        let mut h = Hazards::default();
        h.add(&[], &[span(1, 0, 8)]);
        assert!(h.conflicts(&[span(1, 0, 8)], &[]));
        h.clear();
        assert!(!h.conflicts(&[span(1, 0, 8)], &[]));
        for i in 0..300u64 {
            h.add(&[], &[span(1, i * 8, i * 8 + 8)]);
        }
        assert!(h.conflicts(&[span(9, 0, 8)], &[]));
        h.clear();
        assert!(!h.conflicts(&[span(9, 0, 8)], &[]));
    }
}
