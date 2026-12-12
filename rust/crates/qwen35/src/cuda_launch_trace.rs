//! Host tests of a forward's launches: a trace records tags instead of
//! issuing kernels.
//!
//! Port of `zig/src/families/qwen3_5/cuda_launch_trace.zig` (24 lines).
//! Upstream's mutable global `active` pointer (:5) is not ported: it aliases a
//! caller-owned trace across the launcher, which the workspace's unsafe
//! policy rules out; the port's host tests pass the trace explicitly.

/// One recorded launch step.
///
/// Upstream: `cuda_launch_trace.zig:11  pub const Tag`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tag {
    Norm,
    Kv,
    O,
    Attn,
    Launch(usize),
}

/// A trace of a forward's launches; host tests record here instead of
/// issuing kernels.
///
/// Upstream: `cuda_launch_trace.zig:7  pub const Trace`.
#[derive(Default)]
pub struct Trace {
    pub tags: Vec<Tag>,
}

impl Trace {
    /// An empty trace.
    ///
    /// Upstream: `cuda_launch_trace.zig:13  pub fn init` (Rust's [`Default`]
    /// covers it, and `deinit` is `Drop`).
    pub fn new() -> Trace {
        Trace::default()
    }

    /// Appends one tag.
    ///
    /// Upstream: `cuda_launch_trace.zig:21  pub fn note`.
    pub fn note(&mut self, tag: Tag) {
        self.tags.push(tag);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk; the port pins the order of the noted tags.
    #[test]
    fn tags_are_noted_in_order() {
        let mut t = Trace::new();
        assert!(t.tags.is_empty());
        t.note(Tag::Norm);
        t.note(Tag::Launch(3));
        t.note(Tag::Attn);
        assert_eq!(t.tags, [Tag::Norm, Tag::Launch(3), Tag::Attn]);
    }
}
