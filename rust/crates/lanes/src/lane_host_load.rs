//! A lane host's part of the load ledger: its counts and counters, published at each unlock that changed them.
//!
//! Port of `zig/src/core/lane_host_load.zig` (264 lines). The ledger itself is
//! the ported server ledger (`tensorfold_server::load_ledger`); this module
//! carries the host's group state and publishes through the shared
//! [`LoadProducer`] seam (`tensorfold_core::load_ledger`). Upstream's raw
//! `h.mutex` + job pointers become the port's shared host lock and
//! `Arc<Mutex<Job>>` handles; counters and the producer live behind one mutex.

use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use tensorfold_core::load_ledger::{Capacity, LoadProducer, Mode, Pool, Requests, Work};
pub use tensorfold_core::wait_reason as reasons;

use crate::lane_host::{Job, LaneHost};

pub type Failure = reasons::Failure;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Published {
    requests: Option<Requests>,
    work: Option<Work>,
    capacity: Option<Capacity>,
}

struct Inner {
    producer: Option<Arc<dyn LoadProducer>>,
    /// What the ledger holds from this host; None makes the next publish send.
    last: Option<Published>,
    started: u64,
    requeued: u64,
    yields: u64,
    prefill_compute: u64,
    prefill_cache: u64,
    decode: u64,
    busy_ns: u64,
    failures: [u64; reasons::FAILURES],
    restore_fallbacks: u64,
    /// The pool's last census, from the thread that changed the pool; None: no pool watched.
    pool: Option<Pool>,
    /// The awake clock (upstream `h.io`'s awake clock); None: the process monotonic clock.
    clock: Option<Arc<dyn Fn() -> i128 + Send + Sync>>,
}

impl Default for Inner {
    fn default() -> Inner {
        Inner {
            producer: None,
            last: None,
            started: 0,
            requeued: 0,
            yields: 0,
            prefill_compute: 0,
            prefill_cache: 0,
            decode: 0,
            busy_ns: 0,
            failures: [0; reasons::FAILURES],
            restore_fallbacks: 0,
            pool: None,
            clock: None,
        }
    }
}

/// The host's ledger state; counters move under this mutex, the producer and
/// `last` with them.
///
/// Upstream: `lane_host_load.zig:12  pub const State`.
#[derive(Default)]
pub struct State {
    inner: Mutex<Inner>,
}

impl State {
    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// A test's hand-moved clock, as a function of the awake clock.
    pub(crate) fn set_clock(&self, read: Arc<dyn Fn() -> i128 + Send + Sync>) {
        self.lock().clock = Some(read);
    }
}

/// The `capacity` group's source, set before the engine thread starts: how this engine holds its KV state.
///
/// Upstream: `lane_host_load.zig:32  pub const Source = struct { mode }`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Source {
    pub mode: Mode,
}

/// One attempt's prompt pass as the ledger counts it; the engine thread owns it.
///
/// Upstream: `lane_host_load.zig:35  pub const Pass`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Pass {
    pub on: bool,
    /// `fill_at` when the pass began: a proposed reuse position the backend has not confirmed yet.
    pub hint: u32,
    /// Computed tokens of this attempt already counted.
    pub credited: u32,
    /// The start is settled: no reuse proposed, or the backend confirmed or refused it; `fill_at` counts from it.
    pub sure: bool,
    /// When the running prompt call began, or its time was last taken (0: no call timed).
    pub call_ns: i128,
    /// Call time not yet counted: it moves into `busy_ns` only with this pass's own tokens.
    pub pending_ns: u64,
}

/// Engine.load: the server's producer at attach (published at once), None at detach.
pub fn attach(h: &LaneHost, producer: Option<Arc<dyn LoadProducer>>) {
    {
        let mut inner = h.load.lock();
        inner.producer = producer;
        inner.last = None;
        let Some(p) = inner.producer.clone() else {
            return;
        };
        if let Some(census) = inner.pool {
            p.publish_pool(census); // an idle engine shows its capacity at once
        }
    }
    publish(h); // its publish sends the first values
}

/// Sends the host's groups when they changed since the last send.
pub fn publish(h: &LaneHost) {
    let now = Published {
        requests: Some(requests(h)),
        work: work(h),
        capacity: capacity(h),
    };
    let mut inner = h.load.lock();
    let Some(p) = inner.producer.clone() else {
        return;
    };
    if inner.last.is_some_and(|last| last == now) {
        return;
    }
    inner.last = Some(now);
    p.publish(now.requests, now.work, now.capacity);
}

/// A prompt pass starts and its fill shows, a new attempt from zero: a requeued job's repeated work counts again.
pub fn began(h: &LaneHost, job: &Arc<Mutex<Job>>) {
    {
        let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
        let hint = j
            .stream
            .as_ref()
            .map_or(0, |s| s.fill_at.load(Ordering::Relaxed));
        j.load = Pass {
            on: true,
            hint,
            sure: hint == 0,
            ..Pass::default()
        };
        j.fill_on.store(true, Ordering::Release); // status readers count the fill from here until the pass reports
    }
    publish(h); // a reader sees the fill start at once
}

/// A backend prompt call for `job` starts now (engine thread).
pub fn calling(h: &LaneHost, job: &Arc<Mutex<Job>>) {
    let now = clock(h);
    let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
    j.load.call_ns = now;
}

/// A prompt call returned with its pass still open, as a lone driver's hand-off: its time stays with the pass.
pub fn returned(h: &LaneHost, job: &Arc<Mutex<Job>>) {
    let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
    if j.load.on {
        let now = clock(h);
        take(&mut j.load, now);
    }
}

/// After a chunk call that returned: its time, and the work it reported when the pass's start is certain.
pub fn progress(h: &LaneHost, job: &mut Job) {
    let reports_fill = h.reports_fill();
    progress_with(h, job, reports_fill);
}

/// `progress` for a caller that already read the backend's `reports_fill`
/// (the core's prompt callback runs under the core lock).
pub(crate) fn progress_with(h: &LaneHost, job: &mut Job, reports_fill: bool) {
    let mut inner = h.load.lock();
    let now = now_of(&inner);
    let p = &mut job.load;
    if !p.on {
        return; // reported already, as by an early first token inside the chunk
    }
    take(p, now);
    let Some(s) = job.stream.as_ref() else {
        return;
    };
    if s.cached == p.hint || s.reuse_failed {
        p.sure = true; // a returned chunk has settled the restore
    }
    if !reports_fill || !p.sure {
        return; // a start in doubt counts at the report
    }
    let start = if s.reuse_failed {
        0
    } else {
        s.cached.max(p.hint)
    };
    let filled = s.fill_at.load(Ordering::Relaxed);
    let d = filled.saturating_sub(start).saturating_sub(p.credited);
    if d == 0 {
        return;
    }
    inner.prefill_compute += u64::from(d);
    p.credited += d;
    inner.busy_ns += p.pending_ns;
    p.pending_ns = 0;
}

/// The pass reported: its remaining computed tokens, its restored ones and its time; the caller holds the job lock.
pub fn credit(h: &LaneHost, job: &mut Job) {
    let now = clock(h);
    let mut inner = h.load.lock();
    if job.stream.as_ref().is_some_and(|s| s.reuse_failed) {
        fallback_locked(&mut inner, job);
    }
    let p = job.load;
    if !p.on {
        return;
    }
    take(&mut job.load, now);
    let pending = job.load.pending_ns;
    let credited = p.credited;
    let (cached, c) = match job.stream.as_ref() {
        Some(s) => {
            let c = (job.request.prompt.len() as u32)
                .saturating_sub(s.cached)
                .saturating_sub(credited);
            (s.cached, c)
        }
        None => (0, 0),
    };
    inner.prefill_cache += u64::from(cached);
    inner.prefill_compute += u64::from(c);
    if c > 0 {
        inner.busy_ns += pending; // a pass its progress already covered adds no time without tokens
    }
    job.load = Pass::default();
    job.fill_on.store(false, Ordering::Release);
}

/// One batched call: every completed prompt and the call's time once, before any of them reports alone.
pub fn credit_batch(h: &LaneHost, jobs: &[Arc<Mutex<Job>>], done: &[bool], t0: i128) {
    let mut compute: u64 = 0;
    let mut cached_total: u64 = 0;
    for (job, &d) in jobs.iter().zip(done) {
        let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
        if !d || !j.load.on {
            continue; // a prompt whose pass failed counts nothing
        }
        let (cached, c) = match j.stream.as_ref() {
            Some(s) => (
                s.cached,
                (j.request.prompt.len() as u32)
                    .saturating_sub(s.cached)
                    .saturating_sub(j.load.credited),
            ),
            None => (0, 0),
        };
        compute += u64::from(c);
        cached_total += u64::from(cached);
        j.load = Pass::default();
        j.fill_on.store(false, Ordering::Release);
    }
    let mut inner = h.load.lock();
    let now = now_of(&inner);
    inner.prefill_compute += compute;
    inner.prefill_cache += cached_total;
    if compute > 0 {
        inner.busy_ns += u64::try_from((now - t0).max(0)).unwrap_or(0);
    }
}

/// The pass ends without a report: its time leaves with its uncounted tokens; the caller holds the job lock.
pub fn ended(job: &mut Job) {
    job.load = Pass::default();
    job.fill_on.store(false, Ordering::Release);
}

/// `n` output tokens committed now; a request's first comes from its prompt pass; the caller holds the host mutex.
pub fn decoded(h: &LaneHost, n: usize, first: bool) {
    let add = n.saturating_sub(usize::from(first && n > 0)) as u64;
    h.load.lock().decode += add;
}

pub fn clock(h: &LaneHost) -> i128 {
    let inner = h.load.lock();
    now_of(&inner)
}

fn now_of(inner: &Inner) -> i128 {
    match &inner.clock {
        Some(read) => read(),
        None => crate::rows_io::now_ns(),
    }
}

/// The time since the call began, or since the last take, into the pass's pending time.
fn take(p: &mut Pass, now: i128) {
    if p.call_ns == 0 {
        return;
    }
    let t = now;
    p.pending_ns += u64::try_from((t - p.call_ns).max(0)).unwrap_or(0);
    p.call_ns = t;
}

/// The `work` group; a family round planner mixes streams in one pass, so its time has no pass to go to.
fn work(h: &LaneHost) -> Option<Work> {
    let inner = h.load.lock();
    Some(Work {
        prefill_compute: inner.prefill_compute,
        prefill_cache: inner.prefill_cache,
        decode: inner.decode,
        prefill_busy_ns: inner.busy_ns,
    })
}

/// A pool change, on the thread that made it: the census goes to the ledger without the host lock.
pub fn pool_changed(h: &LaneHost, census: Pool) {
    let mut inner = h.load.lock();
    inner.pool = Some(census);
    if let Some(p) = &inner.producer {
        p.publish_pool(census);
    }
}

/// The `capacity` group's host part: the mode and the lanes no admitted request holds.
fn capacity(h: &LaneHost) -> Option<Capacity> {
    let source = *h.capacity.lock().unwrap_or_else(|e| e.into_inner());
    let c = source?;
    let admitted = h.lock().admitted.len();
    let lanes: usize = h.info.lanes as usize;
    Some(Capacity {
        mode: c.mode,
        lanes_free: (lanes.saturating_sub(admitted)) as u32,
    })
}

/// A request the host took ends failed for `why`; the caller does not hold the host mutex.
pub fn failed(h: &LaneHost, why: Failure) {
    let mut inner = h.load.lock();
    inner.failures[why as usize] += 1;
}

/// A saved prefix could not be restored: the request prefills from zero and is still served (no host mutex held).
pub fn fell_back(h: &LaneHost, job: &mut Job) {
    let mut inner = h.load.lock();
    fallback_locked(&mut inner, job);
}

/// One restore fallback a request, under the host mutex: a damaged begin and its pass's `reuse_failed` count once.
fn fallback_locked(inner: &mut Inner, job: &mut Job) {
    if !job.fell_back {
        inner.restore_fallbacks += 1;
        job.fell_back = true;
    }
}

/// A job requeued after a lane-memory refusal: count it and, when admission
/// limited lanes, remember how many lanes ran (`lane_host_end.zig:195`).
pub fn requeued(h: &LaneHost, memory_lanes: Option<usize>) {
    let mut inner = h.load.lock();
    inner.requeued += 1;
    drop(inner);
    if let Some(n) = memory_lanes {
        h.set_memory_lanes(Some(n));
    }
}

/// A background pass gave its lane up to foreground work.
pub fn yielded(h: &LaneHost) {
    h.load.lock().yields += 1;
}

/// The `requests` group from the host's lists.
fn requests(h: &LaneHost) -> Requests {
    let reports_fill = h.reports_fill();
    let shared = h.lock();
    let mut waiting_tokens: u64 = 0;
    let mut by_reason: [u32; reasons::WAITS] = [0; reasons::WAITS];
    for job in &shared.queued {
        let j = job.lock().unwrap_or_else(|e| e.into_inner());
        waiting_tokens += j.request.prompt.len() as u64;
        by_reason[j.wait_reason as usize] += 1; // stored on the admission path: nothing is asked here
    }
    let left = filling(&shared, reports_fill);
    let inner = h.load.lock();
    Requests {
        running: shared.admitted.len() as u32,
        waiting: shared.queued.len() as u32,
        waiting_prompt_tokens: waiting_tokens,
        filling_left: left,
        fill_unknown: left.is_none(),
        started: inner.started,
        requeued: inner.requeued,
        yields: inner.yields,
        waiting_by_reason: by_reason,
        failures: inner.failures,
        restore_fallbacks: inner.restore_fallbacks,
    }
}

/// Prompt tokens left in the foreground passes filling now: 0 for none, None when the backend reports no progress.
fn filling(shared: &crate::lane_host::Shared, reports_fill: bool) -> Option<u64> {
    let mut left: u64 = 0;
    let mut any = false;
    for job in &shared.admitted {
        let j = job.lock().unwrap_or_else(|e| e.into_inner());
        if !j.fill_on.load(Ordering::Acquire) || j.request.background || !j.load.on {
            continue; // reported: none left
        }
        any = true;
        let done: u64 = if j.load.sure {
            j.stream
                .as_ref()
                .map_or(0, |s| u64::from(s.fill_at.load(Ordering::Relaxed)))
        } else {
            0 // a reuse hint is not progress
        };
        left += (j.request.prompt.len() as u64).saturating_sub(done);
    }
    if any && !reports_fill {
        return None;
    }
    Some(left)
}

/// Increment the accepted-request counter (upstream `submitFn`'s `h.load.started += 1`).
pub(crate) fn note_started(h: &LaneHost) {
    h.load.lock().started += 1;
}

#[cfg(test)]
#[path = "lane_host_load_test.rs"]
mod lane_host_load_test;
