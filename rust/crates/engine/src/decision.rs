//! The scoring request an engine decides in one pass: a trunk, its
//! branches and their labels.
//!
//! Port of `zig/src/core/engine_decision.zig` (16 lines). The Zig struct's
//! borrowed slices stay borrowed; the port owns the refusal text so it can be
//! written from the engine thread and read after the call.

/// A packed decision: a trunk (pictures expand at `at`), a branch a
/// question, and each branch's labels (`counts`).
///
/// Upstream: `engine_decision.zig:6  pub const Decision`.
#[derive(Debug)]
pub struct Decision<'a> {
    pub trunk: &'a [u32],
    pub at: usize,
    /// data URLs, in prompt order
    pub pictures: &'a [&'a [u8]],
    pub branches: &'a [&'a [u32]],
    pub counts: &'a [usize],
    pub labels: &'a [u32],
    pub logits: &'a mut [f64],
    /// out: the trunk's tokens with its pictures expanded, plus every
    /// branch's
    pub read: usize,
    /// out: why the engine refused (`DecideError::Refused`), in the
    /// engine's words
    pub problem: String,
}

impl<'a> Default for Decision<'a> {
    fn default() -> Decision<'a> {
        Decision {
            trunk: &[],
            at: 0,
            pictures: &[],
            branches: &[],
            counts: &[],
            labels: &[],
            // A zero-length mutable slice, leaked once: empty output when the
            // caller supplied no logits buffer.
            logits: Box::leak(Vec::new().into_boxed_slice()),
            read: 0,
            problem: String::new(),
        }
    }
}
