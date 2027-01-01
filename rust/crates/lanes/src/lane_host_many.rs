//! Batched prompt admission for the lane host: several queued requests share
//! one prompt pass when the backend takes them (`prefill_many`).
//!
//! Port of `zig/src/core/lane_host_admit.zig:109  pub fn batches`,
//! `:119  pub fn many`, `zig/src/core/lane_host.zig:362  pub fn admitOne`'s
//! batch branch and `zig/src/core/lanes/open.zig:63  pub fn batchable`.
//!
//! Upstream's `many` calls `h.core.addStreams` and `h.launch`, whose Rust
//! counterparts cross the engine's raw stream-pointer boundary
//! (`Engine::add_streams` is `unsafe`). This module keeps the host planning
//! and admission glue safe: the engine's pointer-bound batch pass and a lone
//! job's single launch are supplied by [`ManyExec`], implemented by the
//! engine-thread caller. The engine thread's own entry (`LaneHost::run` /
//! `lane_host::admit_one` in `lane_host.rs`) is reserved by concurrent
//! batches 267/270, so `lane_host_admit::batches` stays false and that file
//! is untouched; wiring is one call to [`admit_one_with`] there. Until then
//! this module has no production caller and the mirrored walks in
//! `lane_host_many_walks.rs` drive it with a test-only executor.

use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::Error;
use crate::lane_host::{Job, LaneHost};
use crate::stream::Stream;

/// Streams a backend prefills in one pass at most.
///
/// Upstream: `zig/src/core/lanes/open.zig:41  pub const max_together`.
pub const MAX_TOGETHER: usize = crate::engine::Engine::MAX_TOGETHER;

/// Lanes this host may use now: the configured lanes capped by the backend's
/// last lane-memory refusal, as upstream's
/// `@min(h.info_.lanes, h.memory_lanes orelse h.info_.lanes)`.
pub fn lanes_now(h: &LaneHost) -> u32 {
    let lanes = h.info.lanes;
    match h.memory_lanes() {
        Some(n) => lanes.min(n.min(u32::MAX as usize) as u32),
        None => lanes,
    }
}

/// Whether to admit several at once: prompts batch (beside chunked fills up to
/// `many_rows`), two wait, two lanes free.
///
/// Upstream: `zig/src/core/lane_host_admit.zig:109  pub fn batches`.
pub fn batches(h: &LaneHost) -> bool {
    let (batches_prompts, fills, many_rows) = {
        let core = h.core.lock().unwrap_or_else(|e| e.into_inner());
        (
            core.batches_prompts(),
            core.fills(),
            core.backend.many_rows(),
        )
    };
    if !batches_prompts {
        return false;
    }
    if fills && many_rows == 0 {
        return false;
    }
    let shared = h.lock();
    let lanes = lanes_now(h);
    shared.queued.len() >= 2 && lanes.saturating_sub(shared.admitted.len() as u32) >= 2
}

/// Whether `stream` may join a batched prompt pass beside chunked fills:
/// short, text only, nothing kept to resume from.
///
/// Upstream: `zig/src/core/lanes/open.zig:63  pub fn batchable`. The port's
/// `Engine::batchable` (`engine.rs:304`) omits the images check; this host
/// planning predicate keeps upstream's four conditions for `many`'s
/// classification.
pub fn batchable(stream: &Stream<'_>, many_rows: u32) -> bool {
    many_rows > 0
        && stream.prompt_len <= many_rows as usize
        && stream.images.is_empty()
        && stream.reuse.saved.is_null()
}

/// One batch pass's per-stream outcome, as `Engine::add_streams` reports it
/// after `prefill_many`: `errs[i]` its failure, `done[i]` its prompt ran.
///
/// Upstream: `zig/src/core/lanes/open.zig:44  pub fn addStreams`'s
/// `errs`/`done` slices.
#[derive(Debug, Default)]
pub struct BatchOutcome {
    pub errs: Vec<Option<Error>>,
    pub done: Vec<bool>,
}

impl BatchOutcome {
    /// Empty outcome for `n` streams: no errors, no prompt ran.
    pub fn new(n: usize) -> BatchOutcome {
        BatchOutcome {
            errs: (0..n).map(|_| None).collect(),
            done: vec![false; n],
        }
    }
}

/// The engine-bound calls a batched admission and a solo launch need.
///
/// Production's unsafe pointer boundary (`Engine::add_streams`,
/// `Engine::add_stream_committed` and the lone driver) stays with the
/// implementation; this module's admission glue has no `unsafe`.
pub trait ManyExec {
    /// `Engine::add_streams` over the taken batch: each job's boxed stream is
    /// live and admitted; the engine adopts the streams on success.
    ///
    /// Upstream: `zig/src/core/lanes/open.zig:44  pub fn addStreams`.
    fn prefill_batch(&mut self, h: &Arc<LaneHost>, jobs: &[Arc<Mutex<Job>>]) -> BatchOutcome;

    /// `LaneHost::launch` for one set-up job: the warm pass, the lone driver,
    /// the fill queue, or its own prompt pass.
    ///
    /// Upstream: `zig/src/core/lane_host.zig:426  pub fn launch`.
    fn launch_alone(
        &mut self,
        h: &Arc<LaneHost>,
        job: &Arc<Mutex<Job>>,
        began: Option<Instant>,
    ) -> bool;

    /// Whether a set-up job starts outside a shared prompt pass: a warm pass,
    /// or the lone driver's.
    ///
    /// Upstream: `zig/src/core/lane_host.zig:420  pub fn startsAlone`. The
    /// default covers the warm pass; an executor with a lone driver overrides
    /// it with the host's `lone.fits` (private to `lane_host.rs`).
    fn starts_alone(&self, h: &LaneHost, job: &Arc<Mutex<Job>>) -> bool {
        let j = job.lock().unwrap_or_else(|e| e.into_inner());
        if j.request.prompt_only() {
            return false;
        }
        j.request.max_tokens == 0 && h.info.warm_turns
    }
}

/// The next queued request into a free lane, or several when the backend
/// batches prompts; false when none can go.
///
/// Upstream: `zig/src/core/lane_host.zig:362  pub fn admitOne`: `batches`
/// selects `many`, otherwise the port's existing single admission.
pub fn admit_one_with<E: ManyExec + ?Sized>(h: &Arc<LaneHost>, exec: &mut E) -> bool {
    if batches(h) {
        return many_with(h, exec);
    }
    crate::lane_host::admit_one(h)
}

/// Every queued request a lane is free for, prompts in one pass (lone and
/// warm ones as before); false: none taken.
///
/// Upstream: `zig/src/core/lane_host_admit.zig:119  pub fn many`.
pub fn many_with<E: ManyExec + ?Sized>(h: &Arc<LaneHost>, exec: &mut E) -> bool {
    let mut jobs: Vec<Arc<Mutex<Job>>> = Vec::with_capacity(MAX_TOGETHER);
    let mut began: Vec<Option<Instant>> = Vec::with_capacity(MAX_TOGETHER);
    let mut took = false;
    while jobs.len() < MAX_TOGETHER {
        let job = match crate::lane_host_admit::take_job(h) {
            crate::lane_host_admit::Taken::None => break,
            crate::lane_host_admit::Taken::Failed => {
                took = true;
                continue;
            }
            crate::lane_host_admit::Taken::Job(job) => job,
        };
        took = true;
        let Some(at) = setup(h, &job) else {
            continue;
        };
        // a prompt-only job ends through `launch`: after `addStreams` nothing
        // would complete it (lane_host_admit.zig:135)
        let prompt_only = job
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .request
            .prompt_only();
        if exec.starts_alone(h, &job) || prompt_only || !joins_batch(h, &job) {
            // long, image, resumed: filled
            let _ = exec.launch_alone(h, &job, at);
            continue;
        }
        jobs.push(job);
        began.push(at);
    }
    if jobs.len() == 1 {
        return exec.launch_alone(h, &jobs[0], began[0]);
    }
    if jobs.is_empty() {
        return took;
    }
    let t0 = crate::lane_host_load::clock(h);
    let mut outcome = exec.prefill_batch(h, &jobs);
    crate::lane_host_load::credit_batch(h, &jobs, &outcome.done, t0); // one return, one credit: before any job reports alone
    for (i, job) in jobs.iter().enumerate() {
        if let Some(e) = outcome.errs.get_mut(i).and_then(Option::take) {
            let _ = failed_pass(h, job, e);
            continue;
        }
        prefilled_and_deliver(h, job, began[i]);
    }
    took
}

/// A taken job's stream, set up to start; None when the job ended instead
/// (dropped or cancelled).
///
/// Upstream: `zig/src/core/lane_host.zig:408  pub fn setup`.
fn setup(h: &Arc<LaneHost>, job: &Arc<Mutex<Job>>) -> Option<Option<Instant>> {
    // A background warm pass waits for a quiet engine before its first chunk
    // (lane_host.zig:411 setup).
    let warm_wait = {
        let j = job.lock().unwrap_or_else(|e| e.into_inner());
        j.request.background && j.request.max_tokens == 0
    };
    if warm_wait && h.warm_quiet_ns() > 0 && !crate::lane_host_warm::quiet(h, job) {
        crate::lane_host_end::cancel(h, job);
        return None;
    }
    if !crate::lane_stream::open(h, job) {
        return None;
    }
    Some(job.lock().unwrap_or_else(|e| e.into_inner()).began)
}

/// Whether a set-up job may join the shared pass: always without chunked
/// fills; with them only a short, text-only prompt with nothing to resume.
///
/// Upstream: `zig/src/core/lane_host_admit.zig:136`:
/// `h.core.fills() and !h.core.batchable(&job.stream)`.
fn joins_batch(h: &LaneHost, job: &Arc<Mutex<Job>>) -> bool {
    let (fills, many_rows) = {
        let core = h.core.lock().unwrap_or_else(|e| e.into_inner());
        (core.fills(), core.backend.many_rows())
    };
    if !fills {
        return true;
    }
    let j = job.lock().unwrap_or_else(|e| e.into_inner());
    j.stream.as_ref().is_some_and(|s| batchable(s, many_rows))
}

/// A prompt pass that failed: cancelled, no lane memory yet (back to the
/// queue), or the backend's words.
///
/// Upstream: `zig/src/core/lane_host.zig:444  pub fn failedPass`. The port's
/// `lane_host_end::drop_failed_error` adds the folded-memory restore
/// fallback to upstream's `ends.dropFailed`.
fn failed_pass(h: &Arc<LaneHost>, job: &Arc<Mutex<Job>>, e: Error) -> bool {
    match e {
        Error::Cancelled => crate::lane_host_end::cancel(h, job),
        Error::LaneMemory => crate::lane_host_end::requeue(h, job),
        other => crate::lane_host_end::drop_failed_error(h, job, &other),
    }
}

/// After a successful batch prompt pass: its prefilled report, then its
/// reply's delivery.
///
/// Upstream: `zig/src/core/lane_host_admit.zig:150`:
/// `h.prefilled(job, at); _ = h.deliver(job);`.
fn prefilled_and_deliver(h: &Arc<LaneHost>, job: &Arc<Mutex<Job>>, began: Option<Instant>) {
    let ptr = {
        let j = job.lock().unwrap_or_else(|e| e.into_inner());
        match j.stream.as_ref() {
            Some(s) => &**s as *const Stream<'static> as *mut Stream<'static>,
            None => return,
        }
    };
    crate::lane_host::prefilled(h, job, began, ptr);
    let _ = crate::lane_host::deliver(h, job);
}
