//! A request's stream on the lane host: its kept prefix looked up, its drafter
//! made, the stream set up.
//!
//! Port of `zig/src/core/lane_stream.zig` (175 lines): the host-portable open
//! path — prompt-cache lookup and restore marks, the request's stop and cancel
//! hooks, Recall's reader, the drafter and the stream's spec. The folded-memory
//! route/compose, scoped handover stores, image warm-pass skip, image frame
//! keys and reply grammar compilation are not ported (no folded memory,
//! handover scope, images or `structure` wiring in the Rust host yet).

use std::sync::{Arc, Mutex};

use tensorfold_engine::Id;

use crate::lane_host::{Job, LaneHost, MIN_MATCH};
use crate::proposer::{Params, SuffixLookup};
use crate::recall;
use crate::stream::{MarkHook, Reuse, Spec, Stream};
use tensorfold_engine::Request;

/// Upstream names every lane-core stream this (`lane_host.zig:346`).
pub(crate) const ID: &str = "request";

/// The request's Copy facts, read under a short lock and used past it (the
/// admission's own re-structure: the pass re-enters the job).
pub(crate) struct Facts {
    pub prompt: &'static [u32],
    pub max_tokens: u32,
    pub background: bool,
    pub eos: &'static [u32],
    pub sampling: Option<tensorfold_engine::Sampling>,
    pub drafts: bool,
    pub stop: Option<Box<dyn tensorfold_engine::StopCheck>>,
    pub think_budget: u32,
    pub think_close: &'static [u32],
    pub think_end: Option<u32>,
    pub loop_guard: bool,
    pub chunks: &'static [u32],
    pub logprobs: Option<u8>,
    pub penalties: crate::sampling::Penalties,
}

impl Facts {
    fn of(r: &Request<'static>) -> Facts {
        Facts {
            prompt: r.prompt,
            max_tokens: r.max_tokens,
            background: r.background,
            eos: r.eos,
            sampling: r.sampling,
            drafts: r.drafts,
            stop: None,
            think_budget: r.think_budget,
            think_close: r.think_close,
            think_end: r.think_end,
            loop_guard: r.loop_guard,
            chunks: r.chunks,
            logprobs: r.logprobs,
            penalties: crate::sampling::Penalties {
                presence: r.penalties.presence,
                frequency: r.penalties.frequency,
            },
        }
    }
}

/// The stop-string check, forwarded to the request's own (the stream's rounds
/// call it on the engine thread; the request's check owns its stop policy).
pub(crate) struct RequestStop(pub Box<dyn tensorfold_engine::StopCheck>);

impl crate::stream::StopCheck for RequestStop {
    fn should_stop(&mut self, emitted: &[u32]) -> bool {
        self.0.should_stop(emitted)
    }
}

/// The job's cancel hook: its id is in `cancels`, or the host is closing.
/// Upstream: `cancelled` (lane_host.zig:227).
pub(crate) struct CancelCheck {
    pub host: Arc<LaneHost>,
    pub id: Id,
}

impl crate::stream::CancelCheck for CancelCheck {
    fn is_cancelled(&mut self) -> bool {
        let shared = self.host.lock();
        shared.closing || shared.cancels.contains(&self.id)
    }
}

/// An admitted job's stream (its kept prefix looked up, its drafter): false
/// when it failed (the job is finished).
///
/// Upstream: `lane_stream.zig:17  pub fn open`.
pub(crate) fn open(h: &Arc<LaneHost>, job: &Arc<Mutex<Job>>) -> bool {
    // The prompt cache's lookup (lane_host.zig:339-345), through the queued
    // snapshot guard: the kept state the backend restores, the marks its pass
    // keeps at. The entry stays alive until its pass reports.
    let lookup = if h.cache_handle().is_some() {
        Some(crate::lane_cache_queue::lookup(h, job))
    } else {
        None
    };
    let mut reuse = Reuse::default();
    let facts: Facts = {
        let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
        if let (Some(store), Some(l)) = (h.cache_handle().cloned(), lookup) {
            let saved = l.entry.map(|id| store.lock().unwrap().saved_ptr(id));
            let at = l
                .entry
                .map(|id| store.lock().unwrap().entry_at(id))
                .unwrap_or(0);
            j.entry = l.entry;
            j.kept0 = store.lock().unwrap().counts_kept();
            j.marks = l.marks.clone();
            if !l.marks.is_empty() || l.entry.is_some() {
                let marks: &'static [u32] = Box::leak(l.marks.into_boxed_slice());
                reuse = Reuse {
                    saved: saved.unwrap_or(std::ptr::null_mut()),
                    at,
                    marks,
                    hook: Some(MarkHook::new({
                        let host = Arc::clone(h);
                        let job = Arc::clone(job);
                        move |stream: *mut Stream, at: u32| {
                            // The backend's prompt pass stands at a mark:
                            // the cache keeps the stream's state there
                            // (lane_host.zig:68) — the report first, a keep
                            // may evict the entry the pass restored.
                            {
                                let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
                                j.reached = j.reached.max(at);
                                crate::lane_host::reported(&host, &mut j, stream);
                            }
                            crate::lane_cache_queue::keep(&host, &job, stream, at);
                        }
                    })),
                    generation: 0,
                };
            }
        }
        let mut facts = Facts::of(&j.request);
        // The request's own stop check moves into the stream (the request's
        // stop policy is called on the engine thread; upstream's stream holds
        // the pointer).
        facts.stop = j.request.stop.take();
        facts
    };
    let job_id = job.lock().unwrap_or_else(|e| e.into_inner()).id;
    let cancel = CancelCheck {
        host: Arc::clone(h),
        id: job_id,
    };
    // Its Recall reader of the record while it drafts (upstream lane_stream.zig:89).
    let recall_ptr = {
        let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
        if h.recall_reader(&mut j) {
            j.recall
                .reader
                .as_mut()
                .map(|r| r as *mut recall::Reader)
        } else {
            None
        }
    };
    let stream = Box::new(Stream::init(Spec {
        id: ID,
        prompt: facts.prompt,
        recall: recall_ptr,
        max_new: facts.max_tokens,
        eos: facts.eos,
        sampling: facts.sampling,
        drafts: facts.drafts,
        reuse,
        proposer: Some(Box::new(
            SuffixLookup::new(Params {
                min_match: MIN_MATCH,
                ..Params::default()
            })
            .expect("the drafter starts"),
        )),
        // The request's own stop check, moved into the stream (the stream's
        // rounds call it on the engine thread).
        stop_check: facts
            .stop
            .map(|s| Box::new(RequestStop(s)) as Box<dyn crate::stream::StopCheck>),
        cancel_check: Some(Box::new(cancel)),
        yield_check: if facts.background && facts.max_tokens == 0 {
            Some(Box::new(crate::lane_host_warm::OtherWork {
                host: Arc::downgrade(h),
                job: Arc::downgrade(job),
            }))
        } else {
            None
        },
        think_budget: facts.think_budget,
        think_close: facts.think_close,
        think_end: facts.think_end.map(|t| t as i64).unwrap_or(-1),
        loop_guard: facts.loop_guard,
        chunks: facts.chunks,
        logprobs: facts.logprobs,
        penalties: facts.penalties,
        ..Spec::new(ID, facts.prompt, facts.max_tokens)
    }));
    {
        // The job's fields under one short lock, then the guard drops: the
        // pass inside add_stream re-enters the job through the hook.
        let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
        j.began = Some(std::time::Instant::now());
        // The stream's box is stable for as long as the job holds it; the
        // core gets the pointer and keeps it in its live list until the
        // stream finishes.
        j.stream = Some(stream);
        // The admission ran: the pass's reports reach the store
        // (lane_host.zig:367's started).
        j.started = true;
    }
    crate::lane_host_load::began(h, job); // the fill shows here
    true
}
