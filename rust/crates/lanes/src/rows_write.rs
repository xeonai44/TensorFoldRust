//! The engine stages owned images and publishes completions; one I/O thread
//! writes and syncs their files.
//!
//! Port of `zig/src/core/rows_write.zig` (parts) — the failure records first;
//! the queue, sliced write and drain follow.

use tensorfold_core::rows_chain::Name;

/// One recent write failure's identity and outcome.
///
/// Upstream: `rows_write.zig:20  pub const Failure` (its `anyerror` is the
/// error's Display name here).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Failure {
    pub id: u64,
    pub generation: u64,
    pub name: Name,
    pub at: u32,
    pub err: String,
}

/// Recent failures retain each job's identity and outcome, including failures
/// that follow an earlier failure.
///
/// Upstream: `rows_write.zig:23  pub const Failures`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Failures {
    pub records: [Option<Failure>; RECORDS],
    pub count: u64,
}

/// One ring's slots.
///
/// Upstream: `rows_write.zig:24  records: [64]?Failure`.
pub const RECORDS: usize = 64;

impl Default for Failures {
    fn default() -> Failures {
        Failures {
            records: std::array::from_fn(|_| None),
            count: 0,
        }
    }
}

impl Failures {
    /// Notes `record`, overwriting the oldest past the ring's size.
    ///
    /// Upstream: `rows_write.zig:27  pub fn add`.
    pub fn add(&mut self, record: Failure) {
        self.records[(self.count % RECORDS as u64) as usize] = Some(record);
        self.count += 1;
    }
}


use crate::rows_store::Rows;
use tensorfold_core::rows_chain as chain_rows;

/// Invalidate old completions before an unlink or a change of model
/// generation.
///
/// Upstream: `rows_write.zig:169  pub fn fence`.
pub fn fence(r: &mut Rows) {
    crate::rows_slice::abandon(r, "Cancelled");
    if let Some(w) = &r.worker {
        w.fence();
    }
}

/// Whether a job under way names the block of stem `n` (collection keeps it
/// while its state is written).
///
/// Upstream: `rows_write.zig:140  pub fn wanted`.
pub fn wanted(r: &Rows, n: chain_rows::Stem) -> bool {
    if r.sync_writes {
        return r
            .job
            .as_ref()
            .is_some_and(|j| j.wants.iter().any(|w| chain_rows::stem(w.name) == n));
    }
    r.worker.as_ref().is_some_and(|w| w.wanted(n))
}

/// A line on the engine's log; the lanes tests hear it through the core
/// sink (upstream `prompt_cache.zig`'s `note`).
pub(crate) fn note(args: std::fmt::Arguments<'_>) {
    #[cfg(test)]
    {
        tensorfold_core::prompt_cache_note::hear(args);
    }
    #[cfg(not(test))]
    {
        tensorfold_core::prompt_cache_note::note(args);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The port-added walk pins the ring's order and wrap (upstream carries no
    /// test in the file).
    #[test]
    fn the_failure_ring_wraps_and_keeps_the_newest() {
        let mut f = Failures::default();
        for i in 0..70u64 {
            f.add(Failure {
                id: i,
                generation: 1,
                name: [i as u8; 32],
                at: i as u32,
                err: "StagingFull".into(),
            });
        }
        assert_eq!(f.count, 70);
        assert_eq!(f.records.len(), 64);
        // the newest (id 69) sits at 69 % 64 = 5; the oldest kept is id 6
        assert_eq!(f.records[5].as_ref().unwrap().id, 69);
        assert_eq!(f.records[6].as_ref().unwrap().id, 6);
        assert_eq!(f.records[4].as_ref().unwrap().id, 68);
        assert_eq!(f.records[7].as_ref().unwrap().id, 7);
    }
}
