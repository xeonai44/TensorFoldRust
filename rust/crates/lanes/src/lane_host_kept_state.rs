//! Lending and reborrowing a filling job's kept prompt state.
//!
//! Port of the host-safe kept-state half of `zig/src/core/lane_job.zig`
//! (`lending` `:126`, `reborrow` `:138`, `restoreSettled` `:151` is already
//! `Job::restore_settled`) and `lane_stream.zig:164  lookAgain`. The Rust host
//! owns `Core` and keeps the admission loop in `lane_host.rs`, so the logic
//! lives here to stay clear of concurrently edited host files; `admit_one`
//! calls [`lending`] and the fill queue calls [`reborrow`].

use std::sync::{Arc, Mutex};

use crate::lane_host::{Job, LaneHost};
use crate::stream::{MarkHook, Reuse, Stream};

/// Into the fill queue: its kept state goes back to the store until its first
/// call, so none is pinned meanwhile. Upstream: `lane_job.zig:126  lending`.
pub(crate) fn lending(h: &Arc<LaneHost>, job: &Arc<Mutex<Job>>) {
    let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
    if j.request.scope != 0 {
        return; // a scoped job keeps its borrow
    }
    let Some(id) = j.entry else {
        return;
    };
    let Some(store) = h.cache_handle().cloned() else {
        return;
    };
    let mut st = store.lock().unwrap_or_else(|e| e.into_inner());
    let Some(meta) = st.entry_meta(id) else {
        return;
    };
    if meta.serial == 0 {
        return; // not the index's: the borrow stays
    }
    j.lent = Some(meta.serial);
    j.entry = None;
    st.release_entry(id);
}

/// Its first call: the kept state borrowed again; evicted while it waited, the
/// pass fills from the start. Upstream: `lane_job.zig:138  reborrow`.
pub(crate) fn reborrow(h: &Arc<LaneHost>, job: &Arc<Mutex<Job>>) {
    let serial = {
        let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
        match j.lent.take() {
            Some(serial) => serial,
            None => return,
        }
    };
    let Some(store) = h.cache_handle().cloned() else {
        return;
    };
    let found = store
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .reborrow(serial);
    if let Some(id) = found {
        job.lock().unwrap_or_else(|e| e.into_inner()).entry = Some(id);
    } else {
        look_again(h, job);
    }
}

/// A lent state gone at the job's first call: looked up again as at
/// admission, with its fill and load hint. Upstream:
/// `lane_stream.zig:164  pub fn lookAgain`.
fn look_again(h: &Arc<LaneHost>, job: &Arc<Mutex<Job>>) {
    let lookup = crate::lane_cache_queue::lookup(h, job);
    let Some(store_handle) = h.cache_handle().cloned() else {
        return;
    };
    let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
    j.marks = lookup.marks.clone();
    j.entry = lookup.entry;
    let scope = j.request.scope;
    let (saved, at, kept0) = {
        let mut st = store_handle.lock().unwrap_or_else(|e| e.into_inner());
        (
            lookup.entry.map(|id| st.saved_ptr(id)),
            lookup.entry.map(|id| st.entry_at(id)).unwrap_or(0),
            st.counts_kept(),
        )
    };
    j.kept0 = kept0;
    let mut reuse = Reuse {
        saved: std::ptr::null_mut(),
        at,
        marks: &[],
        hook: None,
        generation: 0,
    };
    if !lookup.marks.is_empty() || lookup.entry.is_some() {
        let marks: &'static [u32] = Box::leak(lookup.marks.into_boxed_slice());
        reuse = Reuse {
            saved: saved.unwrap_or(std::ptr::null_mut()),
            at,
            marks,
            hook: Some(MarkHook::new({
                let host = Arc::clone(h);
                let job = Arc::clone(job);
                move |stream: *mut Stream, at: u32| {
                    {
                        let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
                        j.reached = j.reached.max(at);
                        crate::lane_host::reported(&host, &mut j, stream);
                    }
                    if scope != 0 {
                        crate::lane_host::scoped_keep(&host, &job, stream, at);
                    } else {
                        crate::lane_cache_queue::keep(&host, &job, stream, at);
                    }
                }
            })),
            generation: 0,
        };
    }
    if let Some(s) = j.stream.as_mut() {
        s.reuse = reuse;
        s.fill_at.store(at, std::sync::atomic::Ordering::Relaxed);
    }
    j.load.hint = at;
    j.load.sure = at == 0;
}
