//! Failed prompt-cache lookups: each counted once, the first of a run named,
//! the run's end noted with its length.
//!
//! Port of `zig/src/core/prompt_cache_lookup_log.zig` (16 lines).

use tensorfold_core::prompt_cache_note::note;

use crate::prompt_cache::{Snapshots, Store};

/// A lookup that failed: the request runs cold, from zero, and the next looks
/// up again as usual (prompt_cache_lookup_log.zig:5).
pub fn failed<F: Snapshots>(s: &mut Store<F>, reason: &str) {
    s.counts.lookup_failed += 1;
    s.lookup_failing += 1;
    if s.lookup_failing == 1 {
        note(format_args!(
            "lookup failed ({reason}): this request runs from zero; the next looks up again"
        ));
    }
}

/// A lookup that succeeded: a run of failures before it ends, noted once with
/// how many there were (prompt_cache_lookup_log.zig:12).
pub fn succeeded<F: Snapshots>(s: &mut Store<F>) {
    if s.lookup_failing == 0 {
        return;
    }
    note(format_args!(
        "lookups succeed again after {} failed",
        s.lookup_failing
    ));
    s.lookup_failing = 0;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prompt_cache::{Rules, Saved, StoreError};

    /// A family with no snapshots: the log never reaches it.
    struct NoSnapshots;

    impl Snapshots for NoSnapshots {
        fn bytes(&self, _at: u32) -> u64 {
            0
        }
        fn save(&mut self, _owner: *mut core::ffi::c_void, _at: u32) -> Result<Saved, StoreError> {
            unimplemented!("the log never saves")
        }
        fn restore(
            &mut self,
            _owner: *mut core::ffi::c_void,
            _saved: &Saved,
        ) -> Result<(), StoreError> {
            unimplemented!("the log never restores")
        }
        fn drop_saved(&mut self, _saved: Saved) {}
        fn saved_ptr(_saved: &Saved) -> *mut core::ffi::c_void {
            unimplemented!("the log never reads a saved pointer")
        }
    }

    /// Each failure counts, a run's end resets it once, and a success with no
    /// run does nothing (prompt_cache_lookup_log.zig:5-16).
    #[test]
    fn failures_count_and_a_run_ends_once() {
        let mut s = Store::new(NoSnapshots, Rules::default(), 1 << 20);
        failed(&mut s, "Io");
        assert_eq!((s.counts.lookup_failed, s.lookup_failing), (1, 1));
        failed(&mut s, "Io");
        assert_eq!((s.counts.lookup_failed, s.lookup_failing), (2, 2));
        succeeded(&mut s);
        assert_eq!(s.lookup_failing, 0);
        // no run: no reset, no line
        succeeded(&mut s);
        assert_eq!(s.lookup_failing, 0);
        assert_eq!(s.counts.lookup_failed, 2);
    }
}
