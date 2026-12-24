//! A queued request's disk state read ahead while other streams run: it waits
//! for the read, then restores from memory.
//!
//! Port of `zig/src/core/lane_host_fetch.zig` (103 lines). The Zig host holds
//! its queue and jobs behind one mutex with raw job pointers; the port's
//! `LaneHost` owns `Arc<Mutex<Job>>` entries and a type-erased `CacheStore`,
//! whose fetch seams (`CacheStore::fetch_*`) reach `prompt_cache::Store`'s rows
//! disk tier.

use std::sync::{Arc, Condvar, Mutex};

use tensorfold_core::prompt_radix::Query;
use tensorfold_core::rows_chain::Name;
use tensorfold_engine::Request;

use crate::lane_host::{Job, LaneHost, Shared};
use crate::rows_prefetch::Prefetch;

/// A queued job's read ahead: looked for once while others run, and the disk
/// state it waits for.
///
/// Upstream: `lane_host_fetch.zig:11  pub const Ticket`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ticket {
    pub page_name: Option<Name>,
    pub page_looked: bool,
    pub looked: bool,
    pub name: Option<Name>,
    pub writing: Option<Name>,
    pub since: i128,
}

/// What the lane queue's page-disk pass asks of the tier (upstream's
/// `h.page_disk`, `lane_host_fetch.zig:15-25`). The tier lives in
/// `prompt_page_disk.rs` with its `session_store::Store`; a test or a future
/// lane-host attach supplies this adapter.
pub trait PageDiskQueue {
    /// Drops read-ahead jobs not named by `named` (upstream `d.sweep(h, pageNamed)`).
    fn sweep(&self, named: &dyn Fn(Name) -> bool);
    /// The request query's page state name (upstream `d.requestName(q)`).
    fn request_name(&self, q: &Query<'_>) -> Name;
    /// Starts file-only read-ahead for `q` (upstream `d.prefetch(q)`).
    fn prefetch(&self, q: &Query<'_>);
}

/// The engine-thread-only page-disk slot. The tier's `Rc<RefCell<..>>` and its
/// session store are not `Send`; the lane host's queue pass and stop run on the
/// engine thread alone, so the slot is moved there once with the host and
/// never touched by the HTTP threads.
pub struct PageDiskSlot(Box<dyn PageDiskQueue>);

impl PageDiskSlot {
    pub fn new(disk: Box<dyn PageDiskQueue>) -> PageDiskSlot {
        PageDiskSlot(disk)
    }

    pub(crate) fn get(&self) -> &dyn PageDiskQueue {
        &*self.0
    }
}

// Safety: the page-disk seam is read/written only by `lane_host_fetch::queue`
// and `stop` on the engine thread (and directly by tests that construct a host
// and never start it); no HTTP thread reaches it. Construction happens before
// `LaneHost::start`, which moves the whole host to that one thread.
unsafe impl Send for PageDiskSlot {}
unsafe impl Sync for PageDiskSlot {}

/// Reads no queued request names go; then reads start for queued requests a
/// disk state serves (the lock held).
///
/// Upstream: `lane_host_fetch.zig:14  pub fn queue`.
pub fn queue(h: &LaneHost) {
    page_queue(h);
    cache_queue(h);
}

/// The page-disk half of `queue` (`lane_host_fetch.zig:15-27`).
fn page_queue(h: &LaneHost) {
    let Some(d) = h.page_disk_queue() else {
        return;
    };
    let (queued, admitted) = {
        let shared = h.shared_handle().0.lock().unwrap_or_else(|e| e.into_inner());
        (shared.queued.clone(), shared.admitted.clone())
    };
    {
        let named = |name: Name| {
            queued.iter().chain(admitted.iter()).any(|job| {
                let j = job.lock().unwrap_or_else(|e| e.into_inner());
                j.fetch.page_name == Some(name)
            })
        };
        d.sweep(&named);
    }
    for job in queued {
        let (skip, key, salt, chunks) = {
            let j = job.lock().unwrap_or_else(|e| e.into_inner());
            let r: &Request<'static> = &j.request;
            (
                j.fetch.page_looked || r.background || !keyed(r),
                r.cache_key(),
                r.cache_salt(),
                r.chunks,
            )
        };
        if skip {
            continue;
        }
        let mut q = Query::of(key);
        q.salt = salt;
        q.starts = chunks;
        let name = d.request_name(&q);
        {
            let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
            if j.fetch.page_looked {
                continue;
            }
            j.fetch.page_looked = true;
            j.fetch.page_name = Some(name);
        }
        d.prefetch(&q);
    }
}

/// The rows-tier half of `queue` (`lane_host_fetch.zig:28-55`).
fn cache_queue(h: &LaneHost) {
    let Some(cache) = h.cache_handle() else {
        return;
    };
    let mut store = cache.lock().unwrap_or_else(|e| e.into_inner());
    if !store.fetch_disk_present() {
        return;
    }
    let queued = {
        let shared = h.shared_handle().0.lock().unwrap_or_else(|e| e.into_inner());
        shared.queued.clone()
    };
    store.fetch_sweep(&|name| named_in(&queued, name));
    let admitted_len = {
        let shared = h.shared_handle().0.lock().unwrap_or_else(|e| e.into_inner());
        shared.admitted.len()
    };
    if admitted_len == 0 {
        return; // alone: its state is read where it is admitted, as before
    }
    let notify = wake_notify(h);
    let mut fetcher: Option<Arc<Prefetch>> = None;
    for job in queued {
        let (skip, key, chunks) = {
            let j = job.lock().unwrap_or_else(|e| e.into_inner());
            let r: &Request<'static> = &j.request;
            (
                j.fetch.looked || r.background || !keyed(r),
                r.cache_key(),
                r.chunks,
            )
        };
        if skip {
            continue; // warm passes read where they run
        }
        let f = match fetcher.clone() {
            Some(f) => f,
            None => {
                let Some(f) = store.fetch_ensure(notify.clone()) else {
                    return;
                };
                fetcher = Some(f.clone());
                f
            }
        };
        if !f.on() {
            return; // TENSORFOLD_RESTORE_PREFETCH=0: nothing is looked up or read here
        }
        store.fetch_reap();
        // The job's request key spans: the port has no `decoded_rows` host flag
        // yet (upstream lane_host.zig:64), so host lookups pass no spans.
        let spans: &[crate::cache_modes::Span] = &[];
        let writing = {
            let j = job.lock().unwrap_or_else(|e| e.into_inner());
            j.fetch.writing
        };
        if let Some(name) = writing {
            if store.fetch_worker_names(name) {
                let wait_ns = f.limits().wait_ns;
                let since = {
                    let j = job.lock().unwrap_or_else(|e| e.into_inner());
                    j.fetch.since
                };
                if crate::rows_io::now_ns() - since < wait_ns {
                    continue;
                }
                let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
                j.fetch.looked = true;
                j.fetch.writing = None;
                continue;
            }
            let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
            j.fetch.writing = None;
        } else if let Some(name) = store.fetch_writing(key, chunks, spans) {
            let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
            j.fetch.writing = Some(name);
            j.fetch.since = crate::rows_io::now_ns();
            continue;
        }
        {
            let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
            j.fetch.looked = true;
        }
        let name = match store.fetch_start(&f, key, chunks, spans) {
            Some(n) => n,
            None => continue,
        };
        let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
        j.fetch.name = Some(name);
    }
}

/// Whether queued `job` waits for its read: still going and inside the bound
/// (the lock held).
///
/// Upstream: `lane_host_fetch.zig:59  pub fn held`.
pub(crate) fn held(h: &LaneHost, job: &Job) -> bool {
    let Some(cache) = h.cache_handle() else {
        return false;
    };
    let cache = cache.lock().unwrap_or_else(|e| e.into_inner());
    if !cache.fetch_disk_present() {
        return false;
    }
    let Some(f) = cache.fetch_prefetch() else {
        return false;
    };
    if let Some(name) = job.fetch.writing {
        if crate::rows_io::now_ns() - job.fetch.since >= f.limits().wait_ns {
            return false;
        }
        return cache.fetch_worker_names(name);
    }
    let Some(name) = job.fetch.name else {
        return false;
    };
    f.pending_since(
        name,
        if job.fetch.since == 0 {
            None
        } else {
            Some(job.fetch.since)
        },
    )
}

/// Whether every queued request waits for a read: an idle engine sleeps until
/// a read wakes it (upstream `lane_host_admit.zig:49  pub fn holds`).
pub(crate) fn holds(h: &LaneHost, queued: &[Arc<Mutex<Job>>]) -> bool {
    !queued.is_empty()
        && queued.iter().all(|job| {
            let j = job.lock().unwrap_or_else(|e| e.into_inner());
            held(h, &j)
        })
}

/// Stop notifications after engine drain; a blocked read keeps only its
/// private memory.
///
/// Upstream: `lane_host_fetch.zig:71  pub fn stop`.
pub fn stop(h: &LaneHost) {
    let Some(cache) = h.cache_handle() else {
        return;
    };
    let cache = cache.lock().unwrap_or_else(|e| e.into_inner());
    if !cache.fetch_disk_present() {
        return;
    }
    let Some(f) = cache.fetch_prefetch() else {
        return;
    };
    f.stop_at(crate::rows_io::now_ns());
}

/// Whether any queued job names `name` (`lane_host_fetch.zig:83  fn named`).
fn named_in(queued: &[Arc<Mutex<Job>>], name: Name) -> bool {
    queued.iter().any(|job| {
        let j = job.lock().unwrap_or_else(|e| e.into_inner());
        j.fetch.name == Some(name)
    })
}

/// A request the host's lookup keys by its tokens alone (no pictures), as
/// `lane_stream.open` looks it up.
///
/// Upstream: `lane_host_fetch.zig:89  fn keyed`. Embedding and readout
/// (`promptOnly`), prompt logprobs, images and audios are not fields on the
/// port's `Request` yet; they are absent here rather than refused.
fn keyed(r: &Request<'static>) -> bool {
    r.scope == 0 && !r.untaught && !r.cache_key().is_empty()
}

/// A read finished: the engine thread, perhaps idle with every queued request
/// waiting, looks again.
///
/// Upstream: `lane_host_fetch.zig:94  fn wake`.
fn wake_notify(h: &LaneHost) -> crate::rows_prefetch::Notify {
    let shared: Arc<(Mutex<Shared>, Condvar)> = Arc::clone(h.shared_handle());
    Arc::new(move || {
        let _guard = shared.0.lock().unwrap_or_else(|e| e.into_inner());
        shared.1.notify_all();
    })
}
