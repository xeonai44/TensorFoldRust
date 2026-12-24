//! Sliced write-behind gather: files charge the permit one by one and
//! mid-job cases abandon cleanly.
//!
//! Port of `zig/src/core/rows_slice.zig` (parts): the **`Active`** job, the
//! same-name **`NameWait`** and the **`State`** record kept on `Rows` first;
//! the gather, stage and abandon paths follow with the write queue.

use std::sync::Arc;

use tensorfold_core::rows_chain;
use tensorfold_core::rows_image::{Part, Range};
use tensorfold_core::rows_write_sync::Want;

use crate::rows_io;
use crate::rows_store::{Error, Rows};

/// Slice budget between decode rounds (`rows_host.answer`).
///
/// Upstream: `rows_slice.zig:14  pub const round_slice_ns`.
pub const ROUND_SLICE_NS: i128 = 10 * 1_000_000;

/// Slice budget while idle or draining (`rows_host.step` and `rows_write.drain`).
///
/// Upstream: `rows_slice.zig:17  pub const idle_slice_ns`.
pub const IDLE_SLICE_NS: i128 = 40 * 1_000_000;

/// One memory slice's reference to its staged worker job.
///
/// Upstream: `rows_slice.zig:20  pub const Active` (its `*io.Job` and
/// `*pc.Entry` are the shared job and the entry's id here).
#[derive(Default)]
pub struct Active {
    pub job: Option<Arc<rows_io::Job>>,
    pub entry: u64,
    pub parts: Vec<Part>,
    pub wants: Vec<Want>,
    pub own: Vec<Range>,
    pub next: usize,
    /// Counted once in `counts.waited`, queued or mid-gather.
    pub waited: bool,
}

/// A queued save held back by a live same-name write, retried once that job
/// resolves.
///
/// Upstream: `rows_slice.zig:31  pub const NameWait`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NameWait {
    pub entry: u64,
    pub name: rows_chain::Name,
}

/// Sliced-gather and eviction-allowance state kept on `Rows`.
///
/// Upstream: `rows_slice.zig:34  pub const State`.
#[derive(Default)]
pub struct State {
    pub active: Option<Active>,
    pub eviction_bytes: u64,
    pub waiting_used: u64,
    pub waiting_slot: bool,
    pub waiting_name: Option<NameWait>,
    pub abandoned: u64,
}

impl std::fmt::Debug for State {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("State")
            .field("active", &self.active.is_some())
            .field("eviction_bytes", &self.eviction_bytes)
            .field("waiting_used", &self.waiting_used)
            .field("waiting_slot", &self.waiting_slot)
            .field("waiting_name", &self.waiting_name)
            .field("abandoned", &self.abandoned)
            .finish()
    }
}

/// Eviction whole-image staging ceiling.
///
/// Upstream: `rows_slice.zig:45  pub fn evictionAllowance`.
pub fn eviction_allowance(r: &Rows) -> u64 {
    std::cmp::max(r.staging_bytes, r.sliced.eviction_bytes)
}

/// Starts the worker on first use and returns it.
///
/// Upstream: `rows_slice.zig:87  pub fn ensureWorker`.
pub fn ensure_worker(r: &mut Rows) -> Result<Arc<rows_io::Worker>, Error> {
    if r.worker.is_none() {
        let w = rows_io::Worker::open(
            &r.dir,
            r.staging_bytes,
            r.sliced.eviction_bytes,
            r.file_io.clone(),
        )
        .map_err(|_| Error::RowsWrite)?;
        r.worker = Some(w);
    }
    Ok(r.worker.as_ref().expect("the worker was just made").clone())
}

/// Bytes `room(bytes)` would remove to stay under the cap.
///
/// Upstream: `rows_slice.zig:94  fn overCap`.
pub fn over_cap(r: &Rows, bytes: u64) -> u64 {
    let others = if r.reclaim_others {
        crate::learned_dirs::total_others(&r.root, &r.dir).unwrap_or(0)
    } else {
        0
    };
    others
        .saturating_add(r.held())
        .saturating_add(bytes)
        .saturating_sub(r.cap)
}


/// Abandons the active sliced job with `err` and clears its record.
///
/// Upstream: `rows_slice.zig:271  pub fn abandon`.
pub fn abandon(r: &mut Rows, err: &str) {
    let Some(act) = r.sliced.active.take() else {
        return;
    };
    if let Some(j) = &act.job {
        j.abandon(err);
    }
    r.sliced.abandoned += 1;
}

/// Whether the active sliced job can move a step now.
///
/// Upstream: `rows_slice.zig:279  pub fn canStep`.
pub fn can_step(r: &Rows) -> bool {
    let Some(act) = &r.sliced.active else {
        return false;
    };
    let Some(w) = &r.worker else {
        return false;
    };
    let Some(j) = &act.job else {
        return true;
    };
    if !w.valid(j) || j.is_done() {
        return true;
    }
    w.can_charge(next_file_bytes(act))
}

/// An entry leaving the RAM store leaves its sliced gather and name wait.
///
/// Upstream: `rows_slice.zig:286  pub fn onEntryDropped`.
pub fn on_entry_dropped(r: &mut Rows, entry: u64) {
    if r.sliced
        .active
        .as_ref()
        .is_some_and(|act| act.entry == entry)
    {
        abandon(r, "EntryDropped");
    }
    if r.sliced
        .waiting_name
        .as_ref()
        .is_some_and(|wn| wn.entry == entry)
    {
        r.sliced.waiting_name = None;
    }
}

/// The bytes of the active sliced job's next file payload.
fn next_file_bytes(act: &Active) -> u64 {
    if act.next < act.wants.len() {
        return act.wants[act.next]
            .bytes
            .saturating_sub(std::mem::size_of::<tensorfold_core::rows_file::Trailer>() as u64);
    }
    tensorfold_core::rows_image::total(&act.own)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The port-added walk pins the sliced record's empty start and the
    /// name-wait record (upstream's tests need the full store and follow).
    #[test]
    fn the_sliced_state_starts_empty() {
        let s = State::default();
        assert!(s.active.is_none() && s.waiting_name.is_none());
        assert_eq!(
            (s.eviction_bytes, s.waiting_used, s.waiting_slot, s.abandoned),
            (0, 0, false, 0)
        );
        let n = NameWait { entry: 4, name: [9; 32] };
        assert_eq!((n.entry, n.name), (4, [9; 32]));
    }
}
