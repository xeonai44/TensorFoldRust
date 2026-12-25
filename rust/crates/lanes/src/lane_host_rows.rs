//! A lane host stages disk images and indexes completed writes between rounds,
//! and bounds the writer on a stop.
//!
//! Port of `zig/src/core/lane_host_rows.zig` (123 lines). The host's cache is
//! type erased in this port (`CacheStore`), so the disk-facing operations go
//! through its `rows_*` / `imprint_answer` seams; the ask queue lives in
//! `Shared.disk` where upstream keeps it on `LaneHost.disk`.

use std::sync::atomic::Ordering;
use std::sync::Arc;

use crate::lane_host::{LaneHost, Shared};
use crate::rows_ask::{Keys, Op, Queued};
use crate::rows_slice::{IDLE_SLICE_NS, ROUND_SLICE_NS};

/// A planned stop's time to finish writing what waits.
///
/// Upstream: `lane_host_rows.zig:8  pub const stop_ns`.
pub const STOP_NS: i128 = 20 * 1_000_000_000;

/// Engine.drain, and stop's first half: no more admissions, what is left
/// cancelled, writes finished, the thread joined.
///
/// Upstream: `lane_host_rows.zig:13  pub fn drain`.
pub fn drain_thread(h: &LaneHost) {
    h.closing.store(true, Ordering::Release);
    {
        let (lock, wake) = &**h.shared_handle();
        let mut shared = lock.lock().unwrap_or_else(|e| e.into_inner());
        shared.closing = true;
        wake.notify_all();
    }
    h.join_thread();
}

/// Engine.imprint: an ask queued for the engine thread; false when the host is
/// closing.
///
/// Upstream: `lane_host_rows.zig:27  pub fn ask`.
pub fn ask(h: &LaneHost, a: Queued) -> bool {
    let (lock, wake) = &**h.shared_handle();
    let mut shared = lock.lock().unwrap_or_else(|e| e.into_inner());
    let none = h.cache_handle().is_none();
    if a.op() == Op::Flush && none {
        return false;
    }
    if h.closing.load(Ordering::Acquire) || shared.closing || !shared.disk.push(a) {
        return false; // no store: 501
    }
    drop(shared);
    wake.notify_all();
    true
}

/// Every queued ask answered (between rounds, on the engine thread).
///
/// Upstream: `lane_host_rows.zig:39  pub fn answer`.
pub fn answer(h: &Arc<LaneHost>) {
    if let Some(cache) = h.cache_handle() {
        let mut store = cache.lock().unwrap_or_else(|e| e.into_inner());
        if store.fetch_disk_present() && !store.rows_sync_writes() {
            let _ = store.rows_step(ROUND_SLICE_NS);
        }
    }
    let (list, flushes) = {
        let mut shared = h.lock();
        let list = shared.disk.take();
        // a flush waits for the requests in flight to end; admit.pick and the
        // planner hold new ones meanwhile
        let no_work = shared.admitted.is_empty()
            && h.core
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .active_count()
                == 0;
        let flushes = if no_work {
            shared.disk.take_flushes()
        } else {
            Vec::new()
        };
        (list, flushes)
    };
    let decoded = h.decoded_rows();
    let ask_keys = Keys {
        starts: true,
        spans: decoded,
    };
    for a in &list {
        // keyed as its lookups are
        reply(h, a, ask_keys);
    }
    for a in &flushes {
        reply(h, a, Keys::default());
    }
    if !flushes.is_empty() {
        published(h);
    }
}

/// One ask answered from the host's store (upstream
/// `lane_host_rows.zig:58  fn reply`; TF_KV_SHARE's shared store is not ported
/// here).
fn reply(h: &LaneHost, a: &Queued, keys: Keys) {
    let decoded = h.decoded_rows();
    let mut ask = a.lock();
    if let Some(cache) = h.cache_handle() {
        let mut store = cache.lock().unwrap_or_else(|e| e.into_inner());
        store.imprint_answer(&mut ask, keys, decoded);
    } else if ask.op.handover() {
        ask.finish_handover(Err("HandoverUnsupported".to_string()));
    } else {
        ask.answer_none();
    }
}

/// The status copies after a flush, whole at once: an idle planner publishes
/// none until its next round.
///
/// Upstream: `lane_host_rows.zig:68  fn published`.
fn published(h: &Arc<LaneHost>) {
    crate::lane_host::note_live(h);
}

/// Asks left when the engine stops: answered as having no disk states.
///
/// Upstream: `lane_host_rows.zig:76  pub fn close`.
pub fn close(h: &LaneHost) {
    let mut shared = h.lock();
    shared.disk.close();
}

/// What one idle turn does outside the lock.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IdleAction {
    Expire,
    Step,
}

/// Whether the idle turn owes an expiry sweep or a writer step (the host lock
/// held).
///
/// Upstream: `lane_host_rows.zig:81  fn ready` and `:95  pub fn idle`.
pub(crate) fn idle_action(h: &LaneHost, shared: &mut Shared) -> Option<IdleAction> {
    let cache = h.cache_handle()?;
    let store = cache.lock().unwrap_or_else(|e| e.into_inner());
    if store.rows_expiry_due() {
        return Some(IdleAction::Expire);
    }
    if !store.fetch_disk_present() || !store.rows_ready() {
        return None;
    }
    if !shared.queued.is_empty()
        || !shared.admitted.is_empty()
        || !shared.cancels.is_empty()
        || shared.closing
        || h.closing.load(Ordering::Acquire)
    {
        return None;
    }
    if store.rows_sync_writes() {
        let now = crate::rows_io::now_ns();
        if !shared.disk.quiet(shared.admissions, now) {
            return None;
        }
    }
    Some(IdleAction::Step)
}

/// Gather one idle slice of the active or newest queued save, or advance the
/// synchronous writer, outside the lock.
///
/// Upstream: `lane_host_rows.zig:89  pub fn step`.
pub fn step(h: &LaneHost) {
    if let Some(cache) = h.cache_handle() {
        let mut store = cache.lock().unwrap_or_else(|e| e.into_inner());
        let _ = store.rows_step(IDLE_SLICE_NS);
    }
}

/// Runs the idle action chosen under the lock.
pub(crate) fn run_idle_action(h: &LaneHost, action: IdleAction) {
    match action {
        IdleAction::Expire => {
            if let Some(cache) = h.cache_handle() {
                cache
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .rows_expire(false);
            }
        }
        IdleAction::Step => step(h),
    }
}

/// One idle turn on a host whose lock the caller does not hold (the tests'
/// `idle(&host)` call).
///
/// Upstream: `lane_host_rows.zig:95  pub fn idle`.
pub fn idle_turn(h: &LaneHost) -> bool {
    let action = {
        let mut shared = h.lock();
        idle_action(h, &mut shared)
    };
    match action {
        Some(action) => {
            run_idle_action(h, action);
            true
        }
        None => false,
    }
}

/// A prompt pass's tokens and time, for the store's choice between a disk read
/// and prefilling.
///
/// Upstream: `lane_host_rows.zig:119  pub fn prefilled`.
pub fn prefilled(h: &LaneHost, tokens: usize, ns: i128) {
    let Some(cache) = h.cache_handle() else {
        return;
    };
    let mut store = cache.lock().unwrap_or_else(|e| e.into_inner());
    store.rows_prefilled(tokens, ns);
}

