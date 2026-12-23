//! The write-behind of kept states to the disk tier: what a save wants, the
//! queue and the worker.
//!
//! Port of `zig/src/core/rows_write_sync.zig` (332 lines): the want record
//! first; the queued entry, the job and the worker follow.

/// One block a save wants written: its name, the window it covers, its index
/// and bytes.
///
/// Upstream: `rows_write_sync.zig:17  pub const Want`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Want {
    pub name: crate::rows_chain::Name,
    pub window: u32,
    pub k: u32,
    pub bytes: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A want carries its block's name, window, index and bytes.
    #[test]
    fn a_want_names_its_block() {
        let w = Want { name: [3; 32], window: 512, k: 1, bytes: 4096 };
        assert_eq!(w.name, [3; 32]);
        assert_eq!((w.window, w.k, w.bytes), (512, 1, 4096));
        assert_eq!(Want::default(), Want { name: [0; 32], window: 0, k: 0, bytes: 0 });
    }
}
