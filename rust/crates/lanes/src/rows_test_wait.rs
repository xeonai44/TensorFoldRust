//! Completion-driven waits for host cache tests; the ceiling diagnoses hangs
//! rather than setting a write budget.
//!
//! Port of `zig/src/core/rows_test_wait.zig` (18 lines). Upstream takes the
//! `Rows` alone; the port's `Store` owns its rows tier, so the waits take
//! the store and step through its rows helpers.

use crate::prompt_cache::{Snapshots, Store};
use crate::rows_io::nap;
use crate::rows_slice::IDLE_SLICE_NS;

/// The ceiling on a test wait: sixty seconds of monotonic nanoseconds.
///
/// Upstream: `rows_test_wait.zig:5  pub fn deadline`.
pub fn deadline() -> i128 {
    crate::rows_io::now_ns() + 60 * 1_000_000_000
}

/// Engine turns stage queued saves and publish worker completions before a
/// test inspects their metadata or files.
///
/// Upstream: `rows_test_wait.zig:9  pub fn published`.
pub fn published<F: Snapshots>(store: &mut Store<F>) -> Result<(), &'static str> {
    let end = deadline();
    while store.rows_pending() {
        let _ = store.rows_step(IDLE_SLICE_NS);
        if !store.rows_pending() {
            break;
        }
        if crate::rows_io::now_ns() >= end {
            return Err("WriterTimedOut");
        }
        nap();
    }
    Ok(())
}
