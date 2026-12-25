//! A TP rank's share of GLM-5.3 on CUDA (the Python family's ShardPlan):
//! heads one by one, widths in 64s.
//!
//! Host tranche: the `Span` record used by the EXL3 loader is ported here;
//! the declared-share `Share`/`decls` table waits for the shard-plan
//! tranche.

/// A half-open element range [lo, hi) (cuda_shard.zig:12 Span).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub lo: usize,
    pub hi: usize,
}

impl Span {
    /// The range's element count (cuda_shard.zig:16 len).
    pub fn len(self) -> usize {
        self.hi - self.lo
    }

    pub fn is_empty(self) -> bool {
        self.lo >= self.hi
    }
}
