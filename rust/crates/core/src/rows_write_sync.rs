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

/// A kept entry waiting to be written, with the chunk starts below it (a
/// planned family's state depends on them).
///
/// Upstream: `rows_write_sync.zig:20  pub const Queued` (its `*pc.Entry` is
/// the entry's id here, since the entries are values).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Queued {
    pub entry: u64,
    pub starts: Vec<u32>,
    /// The jobs in flight once left it no room, so losing its entry counts as
    /// a skipped save.
    pub waited: bool,
}

/// A kept state being written: the blocks the disk lacks, then its own file
/// a piece at a time.
///
/// Upstream: `rows_write_sync.zig:27  pub const Job` (its `*pc.Entry` is the
/// entry's id here).
#[derive(Default)]
pub struct Job {
    pub entry: u64,
    pub starts: Vec<u32>,
    pub name: crate::rows_chain::Name,
    pub parts: Vec<crate::rows_image::Part>,
    pub wants: Vec<Want>,
    /// The next want to look at.
    pub next: usize,
    pub own: Vec<crate::rows_image::Range>,
    pub own_i: usize,
    pub own_off: u64,
    pub writer: Option<crate::rows_file::Writer>,
    /// New bytes this job writes, reserved under the free-disk floor.
    pub bytes: u64,
    pub reserved: bool,
    /// Blocks it wrote.
    pub blocks: u32,
    pub began: i128,
}

/// Outcome of attempting to queue a kept entry: queued for write, held by
/// cadence, or refused/deduplicated.
///
/// Upstream: `rows_write_sync.zig:44  pub const Queue`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Queue {
    #[default]
    Queued,
    Held,
    Refused,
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

    /// A queued entry names its state, its starts and whether it waited.
    #[test]
    fn a_queued_entry_names_its_state_and_starts() {
        let q = Queued { entry: 3, starts: vec![64, 128], waited: true };
        assert_eq!((q.entry, q.starts.clone(), q.waited), (3, vec![64, 128], true));
        assert_eq!(Queued::default(), Queued { entry: 0, starts: Vec::new(), waited: false });
    }

    /// A job starts with nothing written and no want looked at.
    #[test]
    fn a_job_starts_empty() {
        let mut j = Job::default();
        assert_eq!((j.entry, j.next, j.bytes, j.blocks), (0, 0, 0, 0));
        assert!(j.wants.is_empty() && j.own.is_empty() && j.writer.is_none());
        j.wants.push(Want { window: 8, k: 1, bytes: 16, ..Want::default() });
        assert_eq!(j.wants.len(), 1);
        assert_eq!(Queue::default(), Queue::Queued);
    }
}
