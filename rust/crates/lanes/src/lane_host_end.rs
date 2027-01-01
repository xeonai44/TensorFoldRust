//! How a lane host ends jobs it will not run on: cancellations named since the
//! last round, a failed round, a close.
//!
//! Port of `zig/src/core/lane_host_end.zig` (227 lines). Upstream's raw `*Job`
//! pointers become `Arc<Mutex<Job>>` handles; the memory-requeue path
//! (`requeue`/`again`) is wired to the backend's `LaneMemory` refusal and the
//! host's lane-memory count, while the folded-memory snapshot half
//! (`unfold`, `memory_snap`) has no Rust port yet.

use std::sync::{Arc, Mutex};

use tensorfold_engine::{Reason, Stats};

use crate::lane_host::{Job, LaneHost};

/// Cancels queued and admitted jobs named since the last round; the names are
/// taken whole, so none is lost to memory.
///
/// Upstream: `lane_host_end.zig:12  pub fn takeCancels`.
pub fn take_cancels(h: &Arc<LaneHost>) {
    let ids: Vec<u64> = std::mem::take(&mut h.lock().cancels);
    for id in ids {
        let queued = {
            let mut shared = h.lock();
            shared
                .queued
                .iter()
                .position(|j| j.lock().unwrap_or_else(|e| e.into_inner()).id == id)
                .map(|at| shared.queued.remove(at))
        };
        if let Some(job) = queued {
            finish_job(h, &job, Reason::Cancelled, "", false);
            continue;
        }
        let admitted = {
            let mut shared = h.lock();
            shared
                .admitted
                .iter()
                .position(|j| j.lock().unwrap_or_else(|e| e.into_inner()).id == id)
                .map(|at| shared.admitted.remove(at))
        };
        let Some(job) = admitted else {
            continue;
        };
        crate::lane_host_fill::unfill(h, &job);
        // A pass interrupted between prompt calls keeps its prefix through the
        // backend's cancel hook (`lane_host_end.zig:33-39`).
        let interrupted = {
            let j = job.lock().unwrap_or_else(|e| e.into_inner());
            if j.fill_began && j.prefilled.is_none() {
                j.stream.as_ref().filter(|s| !s.finished).map(|s| {
                    &**s as *const crate::stream::Stream<'static>
                        as *mut crate::stream::Stream<'static>
                })
            } else {
                None
            }
        };
        if let Some(ptr) = interrupted {
            crate::lane_host_load::calling(h, &job);
            // The job owns its boxed stream and keeps it alive until this job
            // is finished; the backend's cancel hook restores the prefix
            // without running prompt work.
            let cancelled = h
                .core
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .backend
                .cancel_prefill(ptr);
            if let Err(e) = cancelled {
                drop_failed(h, &job, &e.to_string());
                continue;
            }
        }
        // a cancel between two prompt calls ends the request with no call
        // failing: this line marks the end (lane_host_end.zig:42-46)
        if let Some(t) = h.trace_handle() {
            let j = job.lock().unwrap_or_else(|e| e.into_inner());
            if j.fill_began {
                let at = crate::rows_io::now_ns();
                let rows = j
                    .stream
                    .as_ref()
                    .map_or(0, |s| s.fill_at.load(std::sync::atomic::Ordering::Relaxed))
                    as usize;
                t.line(crate::lane_trace::Event {
                    t0_ns: at,
                    t1_ns: at,
                    kind: crate::lane_trace::Kind::Cancel,
                    id: j.id,
                    stream: j.seq,
                    rows_from: 0,
                    rows_to: rows,
                    ok: true,
                });
            }
        }
        finish_job(h, &job, Reason::Cancelled, "", true);
    }
}

/// A job cancelled in its prompt pass after the engine released its lane
/// (`Error::Cancelled` from `fill_stream_committed`): finish it without a
/// second backend release (upstream `lane_host.zig:524  pub fn cancel`).
pub(crate) fn cancel_released(h: &Arc<LaneHost>, job: &Arc<Mutex<Job>>) -> bool {
    crate::lane_host_fill::unfill(h, job);
    {
        let mut shared = h.lock();
        if let Some(at) = shared.admitted.iter().position(|j| Arc::ptr_eq(j, job)) {
            shared.admitted.remove(at);
        }
    }
    let (reason, message) = match h.halt_reason() {
        Some(reason) => (Reason::Failed, reason),
        None => (Reason::Cancelled, String::new()),
    };
    finish_job(h, job, reason, &message, false);
    true
}

/// A job cancelled in its prompt pass, its lane already released (by a halt:
/// failed with its reason).
///
/// Upstream: `lane_host.zig:524  pub fn cancel`.
pub fn cancel(h: &Arc<LaneHost>, job: &Arc<Mutex<Job>>) -> bool {
    crate::lane_host_fill::unfill(h, job);
    {
        let mut shared = h.lock();
        if let Some(at) = shared.admitted.iter().position(|j| Arc::ptr_eq(j, job)) {
            shared.admitted.remove(at);
        }
    }
    let (reason, message) = match h.halt_reason() {
        Some(reason) => (Reason::Failed, reason),
        None => (Reason::Cancelled, String::new()),
    };
    finish_job(h, job, reason, &message, true);
    true
}

/// The backend's failure hook hears a round's or request's error; the caller
/// chooses the message.
///
/// Upstream: `lane_host_end.zig:52  pub fn failed`.
pub fn failed(h: &LaneHost, err: &str) {
    h.failure_hook(err);
}

/// A request the backend failed: the failure hook hears the error and the
/// request ends with the backend's words.
///
/// Upstream: `lane_host_end.zig:57  pub fn dropFailed`.
pub fn drop_failed(h: &Arc<LaneHost>, job: &Arc<Mutex<Job>>, message: &str) -> bool {
    failed(h, message);
    crate::lane_host_load::failed(h, crate::lane_host_load::Failure::BackendPrompt);
    drop_job(h, job, message)
}

/// `dropFailed` with the core error: a folded-memory prefix that failed to
/// restore unfolds to the request's own prompt instead of failing
/// (`lane_host_end.zig:58`).
pub fn drop_failed_error(h: &Arc<LaneHost>, job: &Arc<Mutex<Job>>, err: &crate::Error) -> bool {
    let has_snap = job
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .memory_snap
        .is_some();
    if matches!(err, crate::Error::MemoryRestoreFailed) && has_snap {
        return unfold(h, job);
    }
    drop_failed(h, job, &err.to_string())
}

/// Sends replies and finishes jobs only after the core has reaped terminal
/// streams.
///
/// Upstream: `lane_host_end.zig:65  pub fn deliverPending`.
pub fn deliver_pending(h: &Arc<LaneHost>) {
    let jobs = h.lock().admitted.clone();
    for job in jobs {
        if h.srpt().on {
            let mut srpt = *h.srpt.lock().unwrap_or_else(|e| e.into_inner());
            let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
            let mut seen = false;
            if let Some(stream) = j.stream.as_mut()
                && stream.finished
            {
                srpt.seen(stream);
                seen = true;
            }
            drop(j);
            if seen {
                *h.srpt.lock().unwrap_or_else(|e| e.into_inner()) = srpt;
            }
        }
        if crate::lane_host::deliver(h, &job) {
            h.lock().admitted.retain(|j| !Arc::ptr_eq(j, &job));
        }
    }
}

/// A failed round takes the live streams (paused among them) and its unrun
/// finals' prompts; the rest keep their places.
///
/// Upstream: `lane_host_end.zig:76  pub fn failRound`.
pub fn fail_round(h: &Arc<LaneHost>, message: &str) {
    failed(h, message);
    eprintln!("lane host: a round failed ({message}): the round's streams fail");
    let jobs: Vec<Arc<Mutex<Job>>> = std::mem::take(&mut h.lock().admitted);
    // The core's live pointers are compared without dereferencing them: a job
    // whose stream is live in the failed round ends failed now.
    let live: Vec<*mut crate::stream::Stream<'static>> =
        h.core.lock().unwrap_or_else(|e| e.into_inner()).live.clone();
    for job in jobs {
        let in_round = {
            let j = job.lock().unwrap_or_else(|e| e.into_inner());
            j.started
                && j.stream.as_ref().is_some_and(|s| {
                    let p = &**s as *const crate::stream::Stream<'static>
                        as *mut crate::stream::Stream<'static>;
                    live.contains(&p)
                })
        };
        if !in_round {
            if planned_to_end(h, &job) {
                end_failed(h, &job, message);
                continue;
            }
            h.lock().admitted.push(Arc::clone(&job));
            continue;
        }
        end_failed(h, &job, message);
    }
}

/// Whether the plan carried the prompt to its end: its final is listed, or a
/// piece ends at the prompt's last row.
///
/// Upstream: `lane_host_end.zig:110  fn plannedToEnd`.
fn planned_to_end(h: &LaneHost, job: &Arc<Mutex<Job>>) -> bool {
    let key = Arc::as_ptr(job) as usize;
    if h.finals
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .contains(&key)
    {
        return true;
    }
    let prompt_len = job
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .request
        .prompt
        .len();
    let end = prompt_len.saturating_sub(1) as u64;
    if end == 0 {
        return false;
    }
    h.pieces
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .any(|piece| piece.key == key && piece.end == end)
}

/// A failed round ends every job it admitted, with the backend's error; the
/// list is taken whole, not copied.
///
/// Upstream: `lane_host_end.zig:120  pub fn failAll`.
pub fn fail_all(h: &Arc<LaneHost>, message: &str) {
    eprintln!("lane host: a round failed ({message}): every admitted stream fails");
    let jobs: Vec<Arc<Mutex<Job>>> = std::mem::take(&mut h.lock().admitted);
    for job in jobs {
        end_failed(h, &job, message);
    }
}

/// Ends a failed job: off the filling list, its stream discarded unless already
/// finished.
///
/// Upstream: `lane_host_end.zig:132  fn endFailed`.
pub fn end_failed(h: &Arc<LaneHost>, job: &Arc<Mutex<Job>>, message: &str) {
    crate::lane_host_fill::unfill(h, job);
    crate::lane_host_load::failed(h, crate::lane_host_load::Failure::BackendRound);
    finish_job(h, job, Reason::Failed, message, true);
}

/// Ends every queued and admitted job cancelled (the cancellations named
/// before it first), copying nothing.
///
/// Upstream: `lane_host_end.zig:142  pub fn closeAll`.
pub fn close_all(h: &Arc<LaneHost>) {
    if let Some(reason) = h.halt_reason() {
        crate::lane_host::halt_all(h, &reason);
        return;
    }
    take_cancels(h);
    let (queued, admitted) = {
        let mut shared = h.lock();
        let queued = std::mem::take(&mut shared.queued);
        let admitted = std::mem::take(&mut shared.admitted);
        shared.filling.clear();
        (queued, admitted)
    };
    crate::lane_host::note_live(h); // empty before any terminal job or stream is deinitialized
    for job in admitted {
        finish_job(h, &job, Reason::Cancelled, "", true);
    }
    for job in queued {
        finish_job(h, &job, Reason::Cancelled, "", false);
    }
}

/// A memory prefix its backend could not restore: its snapshot is dropped and
/// its owned placeholders cleared, then the job goes back to the queue's front
/// to run its own prompt, without memory (`lane_host_end.zig:163`).
///
/// Upstream: `lane_host_end.zig:163  pub fn unfold`.
pub fn unfold(h: &Arc<LaneHost>, job: &Arc<Mutex<Job>>) -> bool {
    crate::lane_host_fill::unfill(h, job);
    let snap = {
        let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
        j.memory_prompt.clear();
        j.memory_refused = true;
        j.memory_snap.take()
    };
    if let Some((saved, at)) = snap {
        h.drop_snap_parts(saved, at);
    }
    again(h, job, true)
}

/// No memory for another lane yet: the job waits at the queue's head, and
/// admission holds until a job ends.
///
/// Upstream: `lane_host_end.zig:174  pub fn requeue`.
pub fn requeue(h: &Arc<LaneHost>, job: &Arc<Mutex<Job>>) -> bool {
    again(h, job, false)
}

/// `job` back at the queue's front, `always` or while other jobs run (memory
/// comes back only as they end).
///
/// Upstream: `lane_host_end.zig:179  fn again`.
fn again(h: &Arc<LaneHost>, job: &Arc<Mutex<Job>>, always: bool) -> bool {
    {
        let j = job.lock().unwrap_or_else(|e| e.into_inner());
        let pending = j
            .stream
            .as_ref()
            .is_some_and(|s| s.pending.is_some());
        if pending || j.delivered != 0 {
            drop(j);
            return drop_job(h, job, "memory failure after first-token commit");
        }
    }
    // Drop the job guard before taking the host lock: status readers lock in
    // the other order (shared then job).
    crate::lane_host_fill::unfill(h, job);
    let waits = {
        let mut shared = h.lock();
        if let Some(at) = shared.admitted.iter().position(|j| Arc::ptr_eq(j, job)) {
            shared.admitted.remove(at);
        }
        // it promises again when it is next taken
        {
            let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
            h.release_lease(&mut j);
        }
        let others = shared.admitted.len();
        // with nothing else running no memory comes back: it would wait forever
        // (a memory retry never waits on memory)
        let waits = (always || others > 0) && {
            shared.queued.insert(0, Arc::clone(job));
            true
        };
        let j_was_started = job.lock().unwrap_or_else(|e| e.into_inner()).started;
        if j_was_started {
            // `load.ended` runs under the job lock before the teardown.
            let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
            crate::lane_host_load::ended(&mut j);
        }
        if waits {
            crate::lane_host_load::requeued(h, if always { None } else { Some(others) });
        } else if others == 0 {
            crate::lane_host_load::failed(h, crate::lane_host_load::Failure::LaneMemoryAlone);
        }
        waits
    };
    if !waits {
        let others = h.lock().admitted.len();
        let message = if others > 0 {
            "out of memory"
        } else {
            ALONE_WORDS
        };
        finish_job(h, job, Reason::Failed, message, true);
        return true;
    }
    // off the lists before the teardown a status reader could have walked into
    {
        let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
        j.fill_on.store(false, std::sync::atomic::Ordering::Release);
        // the next admission compiles its own grammar/proposer and looks up again
        j.stream = None;
        j.started = false;
        j.fill_began = false;
        j.reached = 0;
        j.cache_promise = crate::prompt_cache_reserve::Room::default();
        j.entry = None; // looked up again at its next admission
        j.lent = None;
        j.marks.clear();
        j.key.clear();
        LaneHost::recall_release(&mut j);
    }
    crate::lane_host::note_live(h); // the fill ends here
    false
}

/// The engine has no memory for this request's caches with nothing else
/// running.
///
/// Upstream: `lane_host_end.zig:223  const alone_words`.
pub const ALONE_WORDS: &str = "the engine has no memory for this request's caches with nothing else running: lower --context or --parallel";

/// Removes `job` from the host's lists, discards its stream if it was started
/// and unfinished, and finishes it failed with `message`.
pub(crate) fn drop_job(h: &Arc<LaneHost>, job: &Arc<Mutex<Job>>, message: &str) -> bool {
    crate::lane_host_fill::unfill(h, job);
    {
        let mut shared = h.lock();
        if let Some(at) = shared.admitted.iter().position(|j| Arc::ptr_eq(j, job)) {
            shared.admitted.remove(at);
        }
    }
    finish_job(h, job, Reason::Failed, message, true);
    true
}

/// The shared finish path: reports the kept entry, computes stats and Recall's
/// telemetry, discards the stream when asked, returns the KV lease, and emits
/// the finished event (`lane_host.zig:310  finish`).
pub(crate) fn finish_job(
    h: &Arc<LaneHost>,
    job: &Arc<Mutex<Job>>,
    reason: Reason,
    message: &str,
    discard: bool,
) {
    // The planner hears every job leave before its terminal events
    // (upstream lane_host.zig:319  finish).
    h.planner_left(Arc::as_ptr(job) as usize);
    let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
    crate::lane_host::finish_reported(h, &mut j);
    let started = j.started;
    let mut stats = Stats::default();
    if started && let Some(stream) = j.stream.as_ref() {
        crate::lane_host::take_stats(stream, &mut stats);
    }
    let stats = if started {
        let stats = crate::lane_host::stats_with_prefill(stats, h, &j);
        h.recall_finished(&mut j, reason, stats)
    } else {
        stats
    };
    if let Some(stream) = j.stream.take() {
        if discard {
            let ptr: *mut crate::stream::Stream<'static> = Box::into_raw(stream);
            // SAFETY: the job owns its boxed stream; the engine has adopted it
            // when started, and discard releases its backend caches between
            // rounds before the box frees.
            unsafe {
                if started && !(*ptr).finished {
                    h.core
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .discard(ptr);
                    drop(Box::from_raw(ptr));
                } else {
                    drop(Box::from_raw(ptr));
                }
            }
        }
    }
    h.release_lease(&mut j);
    crate::lane_host::emit_finished(h, &mut j, reason, stats, message);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use tensorfold_engine::{
        Engine as _, Event, EventSink, Id, Reason as ApiReason, Request,
    };

    /// A request's finished events: how many came, and the last one's reason.
    #[derive(Clone, Default)]
    struct Boxed(Arc<Mutex<BoxedInner>>);

    #[derive(Default)]
    struct BoxedInner {
        finished: usize,
        reason: Option<ApiReason>,
    }

    impl EventSink for Boxed {
        fn event(&mut self, _id: Id, e: Event<'_>) {
            if let Event::Finished(f) = e {
                let mut g = self.0.lock().unwrap();
                g.finished += 1;
                g.reason = Some(f.reason);
            }
        }
    }

    fn prompt() -> &'static [u32] {
        Box::leak(vec![2u32, 7, 1, 8, 2, 8].into_boxed_slice())
    }

    fn request() -> Box<Request<'static>> {
        Box::new(Request {
            prompt: prompt(),
            max_tokens: 8,
            ..Request::default()
        })
    }

    enum End {
        Fail,
        Cancel,
        Close,
    }

    /// Upstream: `lane_host_end_test.zig:60` `endWithoutMemory`: three requests
    /// submitted, the first admitted, then `end`; the Rust port cannot inject an
    /// allocation-failing allocator, so this checks each job ends exactly once
    /// with the right reason and no list retains it.
    fn end_without_memory(end: End) {
        let host = Arc::new(LaneHost::test_host(4));
        let boxes: [Boxed; 3] = std::array::from_fn(|_| Boxed::default());
        for (i, b) in boxes.iter().enumerate() {
            host.submit(i as Id + 1, request(), Box::new(b.clone()))
                .expect("the queue");
        }
        {
            let mut shared = host.lock();
            let first = shared.queued.remove(0);
            shared.admitted.push(first);
            if matches!(end, End::Fail) {
                let rest = std::mem::take(&mut shared.queued);
                shared.admitted.extend(rest);
            }
        }
        match end {
            End::Fail => fail_all(&host, "the planner refused"),
            End::Cancel => {
                for id in 1..=3 {
                    host.cancel(id);
                }
                take_cancels(&host);
            }
            End::Close => close_all(&host),
        }
        for b in &boxes {
            let g = b.0.lock().unwrap();
            assert_eq!(1, g.finished);
            assert_eq!(
                if matches!(end, End::Fail) {
                    ApiReason::Failed
                } else {
                    ApiReason::Cancelled
                },
                g.reason.unwrap()
            );
        }
        let shared = host.lock();
        assert_eq!(0, shared.queued.len() + shared.admitted.len() + shared.cancels.len());
    }

    /// Upstream: `lane_host_end_test.zig:91  test "a failed round ends every admitted job once, failed"`.
    #[test]
    fn a_failed_round_ends_every_admitted_job_once_failed() {
        end_without_memory(End::Fail);
    }

    /// Upstream: `lane_host_end_test.zig:98  test "named cancellations end their queued and admitted jobs once, cancelled"`.
    #[test]
    fn named_cancellations_end_their_queued_and_admitted_jobs_once_cancelled() {
        end_without_memory(End::Cancel);
    }

    /// Upstream: `lane_host_end_test.zig:102  test "a close ends every queued and admitted job once, cancelled"`.
    #[test]
    fn a_close_ends_every_queued_and_admitted_job_once_cancelled() {
        end_without_memory(End::Close);
    }
}
