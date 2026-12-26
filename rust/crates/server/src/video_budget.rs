//! A byte budget for the video store's one in-progress clip.
//!
//! Port of `zig/src/server/video_budget.zig` (59 lines): the budget
//! arithmetic of its child allocator. Rust's allocator trait is nightly-only,
//! so the port keeps the checks (take, resize, free) and leaves the child
//! allocation to Rust's own.

/// A byte budget, the fields of the allocator's context
/// (video_budget.zig:5 Budget).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Budget {
    pub limit: usize,
    pub used: usize,
    pub exceeded: bool,
}

impl Budget {
    pub fn new(limit: usize) -> Budget {
        Budget {
            limit,
            used: 0,
            exceeded: false,
        }
    }

    /// The bytes still available (never underflowing past a spent budget).
    fn room(&self) -> usize {
        self.limit - self.used.min(self.limit)
    }

    /// Whether `len` more bytes fit, marking the budget exceeded when they do
    /// not (the alloc check).
    pub fn take(&mut self, len: usize) -> bool {
        if len > self.room() {
            self.exceeded = true;
            return false;
        }
        self.used += len;
        true
    }

    /// Whether a block of `old_len` can become `new_len` (the resize and
    /// remap check), marking the budget exceeded when a growth does not fit.
    pub fn resize(&mut self, old_len: usize, new_len: usize) -> bool {
        if new_len > old_len && new_len - old_len > self.room() {
            self.exceeded = true;
            return false;
        }
        self.used = self.used - old_len + new_len;
        true
    }

    /// Gives a block back (the free).
    pub fn free(&mut self, len: usize) {
        self.used -= len;
    }
}


/// A clip grown under the store's byte budget, mirroring the child
/// allocator's `alloc`/`resize` checks around upstream `j.clip`
/// (`video_job.zig:162  var budget`, `video_budget.zig:19  alloc`).
///
/// Rust's `Allocator` trait is nightly-only, so a host engine's clip growth
/// goes through these checked appends/resizes; the job's post-run check also
/// refuses a clip the engine grew past `limits.bytes`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClipBudget {
    pub budget: Budget,
    pub bytes: Vec<u8>,
}

impl ClipBudget {
    /// A clip capped at `limit` bytes.
    pub fn new(limit: usize) -> ClipBudget {
        ClipBudget {
            budget: Budget::new(limit),
            bytes: Vec::new(),
        }
    }

    /// Appends one engine chunk if it fits; a refusal marks the budget
    /// exceeded and leaves the clip as it was (the allocator's null).
    pub fn append(&mut self, chunk: &[u8]) -> bool {
        if !self.budget.take(chunk.len()) {
            return false;
        }
        self.bytes.extend_from_slice(chunk);
        true
    }

    /// Resizes the clip through the allocator's growth check.
    pub fn resize(&mut self, new_len: usize) -> bool {
        if !self.budget.resize(self.bytes.len(), new_len) {
            return false;
        }
        self.bytes.resize(new_len, 0);
        true
    }

    /// The clip bytes; the job takes them once the engine reports done.
    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Takes within the limit, refuses past it (marking it exceeded), and
    /// frees back.
    #[test]
    fn the_budget_takes_refuses_and_frees() {
        let mut b = Budget::new(10);
        assert!(b.take(4));
        assert_eq!(b.used, 4);
        assert!(b.take(6));
        assert_eq!(b.used, 10);
        assert!(!b.take(1));
        assert!(b.exceeded);
        b.free(6);
        assert_eq!(b.used, 4);
        // the room never underflows past the limit
        let mut over = Budget::new(2);
        over.used = 5;
        assert!(!over.take(1));
    }

    /// A growth is checked against the room, a shrink always passes.
    #[test]
    fn the_resize_is_checked_only_when_growing() {
        let mut b = Budget::new(8);
        assert!(b.take(4));
        assert!(b.resize(4, 8));
        assert_eq!(b.used, 8);
        assert!(!b.resize(8, 9));
        assert!(b.exceeded);
        let mut c = Budget::new(8);
        assert!(c.take(8));
        assert!(c.resize(8, 2));
        assert_eq!(c.used, 2);
    }

    /// Port-added: incremental clip growth stays under the budget, a chunk
    /// past it marks the budget exceeded without changing the bytes, and a
    /// resize growth/shrink follows the allocator's rules.
    #[test]
    fn the_clip_growth_budget_checks_appends_and_resizes() {
        let mut clip = ClipBudget::new(10);
        assert!(clip.append(b"abc"));
        assert!(clip.append(b"defg"));
        assert_eq!(clip.bytes, b"abcdefg");
        assert_eq!(clip.budget.used, 7);
        // a growth past the limit is refused and leaves the clip unchanged
        assert!(!clip.append(b"hijk"));
        assert!(clip.budget.exceeded);
        assert_eq!(clip.bytes, b"abcdefg");
        // resizing within the room succeeds, shrinking frees room
        let mut clip = ClipBudget::new(8);
        assert!(clip.append(b"abcd"));
        assert!(clip.resize(8));
        assert_eq!(clip.bytes.len(), 8);
        assert_eq!(clip.budget.used, 8);
        assert!(!clip.resize(9));
        assert_eq!(clip.bytes.len(), 8);
        assert!(clip.resize(2));
        assert_eq!(clip.budget.used, 2);
        assert!(clip.append(b"xyz"));
        assert_eq!(clip.into_bytes().len(), 5);
    }
}
