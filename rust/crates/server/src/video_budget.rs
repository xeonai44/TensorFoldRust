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
}
