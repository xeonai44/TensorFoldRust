//! The scoring request an engine decides in one pass: a trunk, its
//! branches and their labels.
//!
//! Port of `zig/src/core/engine_decision.zig` (16 lines).

/// A packed decision: a trunk (pictures expand at `at`), a branch a
/// question, and each branch's labels (`counts`) (upstream
/// engine_decision.zig:6 Decision). The fields keep upstream's meaning;
/// the port owns the slices the caller passed.
#[derive(Clone, Debug, Default)]
pub struct Decision<'a> {
    pub trunk: &'a [u32],
    pub at: usize,
    /// data URLs, in prompt order
    pub pictures: &'a [&'a [u8]],
    pub branches: &'a [&'a [u32]],
    pub counts: &'a [usize],
    pub labels: &'a [u32],
    pub logits: &'a [f64],
    /// out: the trunk's tokens with its pictures expanded, plus every
    /// branch's
    pub read: usize,
    /// out: why the engine refused, in `arena`
    pub problem: &'a str,
}
