//! A request's stream on the lane host: its kept prefix looked up, its drafter
//! made, the stream set up.
//!
//! Port of `zig/src/core/lane_stream.zig` (175 lines): the host-portable open
//! path — prompt-cache lookup and restore marks, the request's stop and cancel
//! hooks, Recall's reader, the drafter and the stream's spec, including the
//! request's images. The optional structured-reply compiler seam
//! (`LaneHost::reply_grammar`) compiles a structure into the stream's owned
//! constraint; without it structured requests stay unconstrained (the
//! `Feature` handoff blocker is documented in ADR-404).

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
    pub images: &'static [tensorfold_engine::Image<'static>],
    pub cache_key: &'static [u32],
    pub cache_salt: Option<u64>,
    pub scope: u64,
    pub memory_query: &'static [u32],
    pub memory_strip: u32,
    pub untaught: bool,
    pub prompt_only: bool,
    pub prompt_logprobs: bool,
    pub message_starts: &'static [u32],
    pub history_len: u32,
    pub shared_prefixes: &'static [u32],
    pub decode_spans: &'static [tensorfold_engine::Span],
    pub born: u32,
    pub rewind_len: u32,
    pub user_end: u32,
    pub structure: Option<tensorfold_engine::Structure<'static>>,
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
            images: r.images,
            cache_key: r.cache_key(),
            cache_salt: r.cache_salt(),
            scope: r.scope,
            memory_query: r.memory_query,
            memory_strip: r.memory_strip,
            untaught: r.untaught,
            prompt_only: r.prompt_only(),
            prompt_logprobs: r.prompt_logprobs.is_some(),
            message_starts: r.message_starts,
            history_len: r.history_len,
            shared_prefixes: r.shared_prefixes,
            decode_spans: r.decode_spans,
            born: r.born_len(),
            rewind_len: r.rewind_len,
            user_end: r.user_end,
            structure: r.structure.clone(),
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
    let facts: Facts = {
        let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
        let mut facts = Facts::of(&j.request);
        // The request's own stop check moves into the stream (the request's
        // stop policy is called on the engine thread; upstream's stream holds
        // the pointer).
        facts.stop = j.request.stop.take();
        facts
    };
    // A family may skip image warm passes before any cache lookup or backend
    // call (upstream lane_stream.zig:20).
    let warm_images = h
        .core
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .backend
        .warm_images();
    if !warm_images
        && h.info.warm_turns
        && facts.background
        && facts.max_tokens == 0
        && !facts.images.is_empty()
    {
        return !crate::lane_host_end::cancel(h, job);
    }
    // #2349: a scoped request's own store or nothing, held before any lookup,
    // keep or warm pass (`lane_stream.zig:21-30`).
    if facts.scope != 0 {
        let cache = h.cache_handle().cloned();
        let existing = job.lock().unwrap_or_else(|e| e.into_inner()).scoped;
        let idx = if let Some(idx) = existing {
            let dropped = cache
                .as_ref()
                .is_none_or(|c| c.lock().unwrap_or_else(|e| e.into_inner()).scoped_dropped(idx));
            if dropped {
                job.lock().unwrap_or_else(|e| e.into_inner()).handover_refused = true;
                return !crate::lane_host_end::drop_job(
                    h,
                    job,
                    "handover_not_loaded: this handover was dropped while the request waited",
                );
            }
            idx
        } else {
            let found = cache.as_ref().and_then(|c| {
                c.lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .scoped_slot(facts.scope)
            });
            let Some(idx) = found else {
                job.lock().unwrap_or_else(|e| e.into_inner()).handover_refused = true;
                return !crate::lane_host_end::drop_job(
                    h,
                    job,
                    "handover_not_loaded: no state of this handover is loaded here",
                );
            };
            if let Some(c) = &cache {
                c.lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .scoped_acquire(idx);
            }
            job.lock().unwrap_or_else(|e| e.into_inner()).scoped = Some(idx);
            idx
        };
        let gone = cache
            .as_ref()
            .is_none_or(|c| c.lock().unwrap_or_else(|e| e.into_inner()).scoped_gone(idx));
        if gone {
            job.lock().unwrap_or_else(|e| e.into_inner()).handover_refused = true;
            return !crate::lane_host_end::drop_job(
                h,
                job,
                "handover_not_loaded: this handover's state failed to restore or is gone; nothing prefills in its place",
            );
        }
    }
    // Folded Memory Weights v3 (upstream lane_stream.zig:32-76): one version
    // for the whole request, then the latest user turn's memory gate where the
    // engine serves learning (`Info.folded_memory`, --slide).
    let memory_refused = job
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .memory_refused;
    if h.info.folded_memory
        && let Some(v) = h
            .folded_memory()
            .as_ref()
            .and_then(|c| c.version())
    {
        job.lock().unwrap_or_else(|e| e.into_inner()).memory_version = Some(v);
    }
    let mut reuse = Reuse::default();
    let mut effective_prompt_len = facts.prompt.len();
    let mut effective_max_new = facts.max_tokens;
    let mut memory_active = false;
    let mut memory_prompt: Option<Vec<u32>> = None;
    let mut memory_snap: Option<(usize, u32)> = None;
    if h.info.folded_memory
        && !memory_refused
        && facts.scope == 0
        && !facts.untaught
        && !facts.memory_query.is_empty()
        && facts.images.is_empty()
        && !facts.prompt_only
        && !facts.prompt_logprobs
    {
        let routed = {
            let mut fm = h.folded_memory();
            match fm.as_mut() {
                Some(c) if c.has_units() => c
                    .route_and_compose(facts.memory_query)
                    .map_err(|e| eprintln!("folded memory: route/compose failed ({e}); serving unmodified prompt"))
                    .unwrap_or(None),
                _ => None,
            }
        };
        if let Some(handle) = routed {
            let strip = if facts.memory_strip < facts.prompt.len() as u32 {
                facts.memory_strip as usize
            } else {
                0
            };
            let tail = &facts.prompt[strip..];
            let total_len = handle.at as usize + tail.len();
            let ctx_win = if h.info.context_window > 0 {
                h.info.context_window as usize
            } else {
                usize::MAX
            };
            if total_len + 1 < ctx_win {
                // the prefix is priced as any prompt is: a job its promise
                // cannot cover is refused by name
                let fits = {
                    let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
                    crate::lane_host_ledger::grow(h, &mut j, total_len)
                };
                if !fits {
                    h.drop_snap(handle);
                    return !crate::lane_host_end::drop_job(
                        h,
                        job,
                        crate::lane_host_ledger::MEMORY_UNFIT,
                    );
                }
                let mut buf = vec![0u32; total_len];
                buf[handle.at as usize..].copy_from_slice(tail);
                effective_prompt_len = total_len;
                memory_snap = Some((handle.saved as usize, handle.at));
                if ctx_win != usize::MAX {
                    let room = (ctx_win - total_len) as u32;
                    effective_max_new = effective_max_new.min(room);
                }
                reuse = Reuse {
                    saved: handle.saved,
                    at: handle.at,
                    marks: &[],
                    hook: None,
                    generation: 0,
                };
                memory_active = true;
                memory_prompt = Some(buf);
            } else {
                h.drop_snap(handle);
            }
        }
    }
    // #2349: a scoped request uses its own scope store, never the shared one
    // (upstream lane_job.zig promptStore).
    let scoped_slot = job.lock().unwrap_or_else(|e| e.into_inner()).scoped;
    let shared_store = facts.scope == 0 && h.cache_handle().is_some();
    let prompt_store = if facts.scope == 0 {
        shared_store
    } else {
        scoped_slot.is_some()
    };
    // A family's image frame and effective cache key, before the lookup
    // (upstream lane_stream.zig:77): exact frame, compact key word hash.
    let stream_images = crate::cache_images::from_request(facts.images);
    let frame = h.frame_of(&stream_images);
    if !memory_active && prompt_store && frame != 0 && !facts.cache_key.is_empty() {
        let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
        j.frame = frame;
        let mut key = facts.cache_key.to_vec();
        let first = tensorfold_core::wyhash::Wyhash::hash(
            u64::from(frame),
            &key[0].to_le_bytes(),
        );
        key[0] = 0x8000_0000 | ((first & 0x7fff_ffff) as u32);
        j.key = key;
    }
    // The prompt cache's lookup (lane_host.zig:339-345), through the queued
    // snapshot guard: the kept state the backend restores, the marks its pass
    // keeps at. The entry stays alive until its pass reports. Upstream
    // lane_stream.zig:85 skips the lookup for a prompt-only, prompt-logprobs
    // or untaught request (a lesson's writer reads the model as shipped).
    let lookup_allowed = !facts.prompt_only && !facts.prompt_logprobs && !facts.untaught;
    let lookup = if !memory_active && lookup_allowed && facts.scope == 0 && shared_store {
        Some(crate::lane_cache_queue::lookup(h, job))
    } else if !memory_active && lookup_allowed && facts.scope != 0 {
        if let (Some(idx), Some(cache)) = (scoped_slot, h.cache_handle().cloned()) {
            let key = job
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .cache_key()
                .to_vec();
            let spans: Vec<crate::cache_modes::Span> = if h.decoded_rows() {
                facts
                    .decode_spans
                    .iter()
                    .map(|s| [s.start, s.end])
                    .collect()
            } else {
                Vec::new()
            };
            let images = crate::cache_images::from_request(facts.images);
            let frame = job.lock().unwrap_or_else(|e| e.into_inner()).frame;
            let mut store = cache.lock().unwrap_or_else(|e| e.into_inner());
            // A failed scoped lookup runs cold (upstream prompt_cache_lookup_log);
            // the port's store returns no error here.
            Some(store.scoped_lookup(
                idx,
                &key,
                facts.born,
                facts.history_len,
                facts.rewind_len,
                facts.user_end,
                facts.message_starts,
                facts.shared_prefixes,
                facts.chunks,
                &spans,
                &images,
                frame,
            ))
        } else {
            None
        }
    } else {
        None
    };
    let _ = effective_prompt_len;
    {
        let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
        if let (Some(store), Some(l)) = (h.cache_handle().cloned(), lookup) {
            let scoped = j.request.scope != 0;
            let (saved, at, kept0) = if scoped {
                let idx = j.scoped.expect("a scoped job holds its slot");
                let mut st = store.lock().unwrap_or_else(|e| e.into_inner());
                (
                    l.entry.map(|id| st.scoped_saved_ptr(idx, id)),
                    l.entry
                        .map(|id| st.scoped_entry_at(idx, id))
                        .unwrap_or(0),
                    st.scoped_counts_kept(idx),
                )
            } else {
                let mut st = store.lock().unwrap_or_else(|e| e.into_inner());
                (
                    l.entry.map(|id| st.saved_ptr(id)),
                    l.entry
                        .map(|id| st.entry_at(id))
                        .unwrap_or(0),
                    st.counts_kept(),
                )
            };
            j.entry = l.entry;
            j.kept0 = kept0;
            j.why = l.why;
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
                        let scope = facts.scope;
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
        }
    }
    // A family's own copy-proposer factory, or the built-in suffix lookup
    // (`lane_stream.zig:83-85`); a factory refusal ends the job.
    let proposer: Option<Box<dyn crate::proposer::Proposer>> =
        match h.make_proposer(facts.prompt, facts.eos) {
            Some(Ok(p)) => Some(p),
            Some(Err(_)) => {
                return !crate::lane_host_end::drop_job(
                    h,
                    job,
                    "the drafter could not start",
                );
            }
            None => None,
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
    // The reply's grammar: compile the structure through the host's compiler
    // seam before the stream exists (upstream lane_stream.zig:91-94). A
    // refusal ends the job with the xgrammar message; the proposer and Recall
    // reader are released by the finish path, as `freeProposer`/`recalls
    // .release` do upstream.
    let reply_grammar: Option<Box<crate::grammar::Constraint>> =
        if let Some(st) = facts.structure.as_ref() {
            let hook = h
                .reply_grammar
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            match hook.as_ref() {
                Some(compile) => match compile(st) {
                    Ok(constraint) => Some(Box::new(constraint)),
                    Err(_) => {
                        drop(hook);
                        let _ = proposer;
                        return !crate::lane_host_end::drop_job(
                            h,
                            job,
                            crate::lane_host_grammar::FAILED,
                        );
                    }
                },
                // No host compiler seam is wired: structured requests stay on
                // the port's unconstrained path (ADR-404 documents the
                // Feature/handle blocker).
                None => None,
            }
        } else {
            None
        };
    let mut stream = Box::new(Stream::init(Spec {
        id: ID,
        prompt: facts.prompt,
        recall: recall_ptr,
        max_new: effective_max_new,
        eos: facts.eos,
        sampling: facts.sampling,
        drafts: facts.drafts,
        reuse,
        proposer: Some(match proposer {
            Some(p) => p,
            None => Box::new(
                SuffixLookup::new(Params {
                    min_match: MIN_MATCH,
                    ..Params::default()
                })
                .expect("the drafter starts"),
            ),
        }),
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
        chunks: if memory_active { &[] } else { facts.chunks },
        message_starts: if memory_active { &[] } else { facts.message_starts },
        history_len: if memory_active { 0 } else { facts.history_len },
        shared_prefixes: if memory_active { &[] } else { facts.shared_prefixes },
        logprobs: facts.logprobs,
        penalties: facts.penalties,
        images: facts.images,
        key: if memory_active { &[] } else { facts.cache_key },
        cache_salt: facts.cache_salt,
        memory_active,
        untaught: facts.untaught,
        ..Spec::new(ID, facts.prompt, effective_max_new)
    }));
    if let Some(constraint) = reply_grammar {
        stream.set_grammar(constraint);
    }
    if let Some(buf) = &memory_prompt {
        // Folded memory's effective prompt (`[M virtual prefix zeros ++
        // stripped user prompt]`) replaces the request's in the stream's
        // owned context (`lane_stream.zig:53-59`).
        stream.prompt_len = buf.len();
        stream.context = buf.clone();
    }
    let previous_snap = {
        // The job's fields under one short lock, then the guard drops: the
        // pass inside add_stream re-enters the job through the hook.
        let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
        let previous_snap = if let Some(snap) = memory_snap {
            j.memory_snap.replace(snap)
        } else {
            None
        };
        if let Some(buf) = memory_prompt {
            j.memory_prompt = buf;
        }
        j.began = Some(std::time::Instant::now());
        // The stream's box is stable for as long as the job holds it; the
        // core gets the pointer and keeps it in its live list until the
        // stream finishes.
        j.stream = Some(stream);
        // The admission ran: the pass's reports reach the store
        // (lane_host.zig:367's started).
        j.started = true;
        previous_snap
    };
    if let Some((saved, at)) = previous_snap {
        h.drop_snap_parts(saved, at);
    }
    crate::lane_host_load::began(h, job); // the fill shows here
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{Config, Model};
    use crate::fake::Fake;
    use crate::backend::FixedClock;
    use crate::lane_host::LaneHost;
    use crate::lane_rounds::Proposers;
    use std::sync::Mutex as StdMutex;
    use tensorfold_engine::{
        Engine as _, Event, EventSink, Info, Reason, Request,
    };

    fn leaked(words: &[u32]) -> &'static [u32] {
        Box::leak(words.to_vec().into_boxed_slice())
    }

    /// A copy proposer that always proposes two fixed tokens, so a test can
    /// tell the family's factory was used instead of SuffixLookup.
    struct Fixed {
        out: Vec<u32>,
    }

    impl crate::proposer::Proposer for Fixed {
        fn propose(&mut self, _context: &[u32], _max_draft: i64) -> Result<&[u32], crate::Error> {
            Ok(&self.out)
        }
        fn last_match(&self) -> i64 {
            0
        }
        fn observe(&mut self, _proposed: i64, _accepted: i64) {}
    }

    type Calls = Arc<StdMutex<Vec<(Vec<u32>, Vec<u32>)>>>;

    struct Factory {
        calls: Calls,
        fail: bool,
    }

    impl Proposers for Factory {
        fn make(
            &mut self,
            prompt: &[u32],
            eos: &[u32],
        ) -> Result<Box<dyn crate::proposer::Proposer>, String> {
            self.calls.lock().unwrap().push((prompt.to_vec(), eos.to_vec()));
            if self.fail {
                return Err("refused".into());
            }
            Ok(Box::new(Fixed { out: vec![7, 8] }))
        }
    }

    /// Port-added: a family's `Proposers` factory builds the request's copy
    /// proposer (upstream lane_stream.zig:83), receiving its prompt and eos.
    #[test]
    fn a_familys_proposers_factory_builds_the_requests_copy_proposer() {
        let calls = Arc::new(StdMutex::new(Vec::new()));
        let host = Arc::new(
            LaneHost::test_host(1).with_proposers(Box::new(Factory {
                calls: Arc::clone(&calls),
                fail: false,
            })),
        );
        let prompt = leaked(&[1, 2, 3, 4]);
        let eos = leaked(&[0, 9]);
        let job = host.test_job(
            1,
            Box::new(Request {
                prompt,
                eos,
                max_tokens: 4,
                ..Request::default()
            }),
        );
        host.test_push_queued(&job);
        assert!(open(&host, &job));
        {
            let mut j = job.lock().unwrap();
            assert!(j.started);
            let stream = j.stream.as_mut().expect("the stream");
            let proposer = stream.proposer.as_mut().expect("the custom proposer");
            assert_eq!(proposer.propose(prompt, 4).unwrap(), &[7, 8]);
        }
        let got = calls.lock().unwrap();
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].0, prompt);
        assert_eq!(got[0].1, eos);
    }

    #[derive(Clone, Default)]
    struct Done(Arc<StdMutex<DoneInner>>);
    #[derive(Default)]
    struct DoneInner {
        reason: Option<Reason>,
        message: String,
    }
    impl EventSink for Done {
        fn event(&mut self, _id: tensorfold_engine::Id, e: Event<'_>) {
            if let Event::Finished(f) = e {
                let mut g = self.0.lock().unwrap();
                g.reason = Some(f.reason);
                g.message = f.message.to_string();
            }
        }
    }

    /// Port-added: a factory refusal ends the job with the drafter's words, as
    /// upstream's `h.drop(job, "the drafter could not start")` does.
    #[test]
    fn a_proposers_factory_refusal_ends_the_job_with_the_drafters_words() {
        let calls = Arc::new(StdMutex::new(Vec::new()));
        let host = Arc::new(
            LaneHost::test_host(1).with_proposers(Box::new(Factory {
                calls: Arc::clone(&calls),
                fail: true,
            })),
        );
        let prompt = leaked(&[1, 2, 3, 4]);
        let done = Done::default();
        host.submit(
            1,
            Box::new(Request {
                prompt,
                max_tokens: 4,
                ..Request::default()
            }),
            Box::new(done.clone()),
        )
        .expect("the queue");
        let job = {
            let mut shared = host.lock();
            let job = shared.queued.remove(0);
            shared.admitted.push(Arc::clone(&job));
            job
        };
        assert!(!open(&host, &job));
        let g = done.0.lock().unwrap();
        assert_eq!(g.reason, Some(Reason::Failed));
        assert_eq!(g.message, "the drafter could not start");
        drop(g);
        assert!(host.lock().admitted.is_empty());
        let j = job.lock().unwrap();
        assert!(!j.started && j.stream.is_none());
    }

    /// Upstream: `lane_stream.zig:20`: a backend that skips image warm passes
    /// cancels the image warm before any cache lookup or backend call.
    #[test]
    fn an_image_warm_pass_is_cancelled_when_the_backend_skips_image_warming() {
        let cfg: &'static Config = Box::leak(Box::new(
            Config::new(&Model::default(), 1, 0).expect("the test config"),
        ));
        let fake: &'static mut Fake = Box::leak(Box::new(Fake::new()));
        fake.warm_images = false;
        let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
        let core = crate::engine::Engine::init(cfg, fake, clock);
        let host = Arc::new(LaneHost::new(
            core,
            Info {
                lanes: 1,
                warm_turns: true,
                ..Info::default()
            },
        ));
        let prompt = leaked(&[1, 2, 3, 4]);
        let image = tensorfold_engine::Image {
            pixels: &[],
            gh: 1,
            gw: 1,
            at: 1,
            tokens: 1,
            hash: 42,
            ..tensorfold_engine::Image::default()
        };
        let images: &'static [tensorfold_engine::Image<'static>] =
            Box::leak(vec![image].into_boxed_slice());
        let done = Done::default();
        host.submit(
            2,
            Box::new(Request {
                prompt,
                max_tokens: 0,
                background: true,
                images,
                ..Request::default()
            }),
            Box::new(done.clone()),
        )
        .expect("the queue");
        let job = {
            let mut shared = host.lock();
            let job = shared.queued.remove(0);
            shared.admitted.push(Arc::clone(&job));
            job
        };
        assert!(!open(&host, &job));
        let g = done.0.lock().unwrap();
        assert_eq!(g.reason, Some(Reason::Cancelled));
        assert!(g.message.is_empty());
        drop(g);
        assert!(host.lock().admitted.is_empty());
    }

    /// Port-added: `lane_stream.zig:151` forwards the request's images into
    /// the stream's `Spec.images` (the engine and lane image records are one
    /// type, so the slice is the request's own, not a copy).
    #[test]
    fn open_forwards_the_requests_images_into_the_stream_spec() {
        let host = Arc::new(LaneHost::test_host(1));
        let prompt = leaked(&[1, 2, 3, 4, 5, 6]);
        let pixels: &'static [f32] = leaked_f32(&[0.25, -0.5, 1.0, 2.0]);
        let image = tensorfold_engine::Image {
            pixels,
            gh: 2,
            gw: 3,
            at: 1,
            tokens: 4,
            content_size: Some([4, 6]),
            hash: 0x1234_5678_9abc,
        };
        let images: &'static [tensorfold_engine::Image<'static>] =
            Box::leak(vec![image].into_boxed_slice());
        let job = host.test_job(
            1,
            Box::new(Request {
                prompt,
                max_tokens: 4,
                images,
                ..Request::default()
            }),
        );
        host.test_push_queued(&job);
        assert!(open(&host, &job));
        let j = job.lock().unwrap();
        let stream = j.stream.as_ref().expect("the stream");
        assert_eq!(1, stream.images.len());
        assert!(std::ptr::eq(stream.images, images), "the request slice is forwarded as is");
        assert_eq!(stream.images[0], image);
        assert_eq!(stream.images[0].pixels, pixels);
    }

    fn leaked_f32(words: &[f32]) -> &'static [f32] {
        Box::leak(words.to_vec().into_boxed_slice())
    }

    /// A rules matcher whose drop bumps `drops`, to show the stream owns and
    /// frees the host-compiled reply constraint.
    struct DropRules {
        drops: &'static std::sync::atomic::AtomicUsize,
        steps: usize,
    }

    impl Drop for DropRules {
        fn drop(&mut self) {
            self.drops.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }

    impl crate::grammar::Rules for DropRules {
        fn accept(&mut self, _token: u32) -> Result<bool, crate::grammar::Error> {
            self.steps += 1;
            Ok(true)
        }
        fn rollback(&mut self, _: usize) -> Result<(), crate::grammar::Error> {
            Ok(())
        }
        fn terminated(&self) -> bool {
            false
        }
        fn fill(&mut self, words: &mut [u32]) -> Result<(), crate::grammar::Error> {
            words[0] = 1;
            Ok(())
        }
        fn drafts(&mut self, _: &mut [u32]) -> Result<usize, crate::grammar::Error> {
            Ok(0)
        }
    }

    /// Port-added: the host's `ReplyGrammar` seam compiles a structured
    /// request's structure into the stream's owned constraint (upstream
    /// `lane_stream.zig:91`), and the constraint drops with the stream after
    /// the job ends.
    #[test]
    fn a_structured_requests_grammar_is_compiled_and_owned_by_the_stream() {
        static DROPS: std::sync::atomic::AtomicUsize =
            std::sync::atomic::AtomicUsize::new(0);
        DROPS.store(0, std::sync::atomic::Ordering::Relaxed);
        let host = Arc::new(LaneHost::test_host(1).with_reply_grammar(Box::new(|st| {
            assert_eq!(st.kind, tensorfold_engine::StructureKind::JsonSchema);
            assert_eq!(st.text, "{\"type\":\"object\"}");
            assert!(st.budget);
            Ok(crate::grammar::Constraint::init(
                Box::new(DropRules {
                    drops: &DROPS,
                    steps: 0,
                }),
                1,
                None,
            ))
        })));
        let text: &'static str = "{\"type\":\"object\"}";
        let job = host.test_job(
            1,
            Box::new(Request {
                prompt: leaked(&[1, 2, 3, 4]),
                max_tokens: 4,
                structure: Some(tensorfold_engine::Structure {
                    kind: tensorfold_engine::StructureKind::JsonSchema,
                    text,
                    budget: true,
                    ..tensorfold_engine::Structure::default()
                }),
                ..Request::default()
            }),
        );
        host.test_push_queued(&job);
        assert!(open(&host, &job));
        assert!(job.lock().unwrap().stream.as_ref().unwrap().grammar.is_some());
        assert_eq!(0, DROPS.load(std::sync::atomic::Ordering::Relaxed));
        // The stream's own grammar drops with the stream after the job ends.
        job.lock().unwrap().stream.take();
        assert_eq!(1, DROPS.load(std::sync::atomic::Ordering::Relaxed));
    }

    /// Port-added: without a host compiler seam structured requests keep the
    /// port's unconstrained path; a seam refusal ends the job with upstream's
    /// xgrammar message.
    #[test]
    fn a_reply_grammar_refusal_ends_the_job_and_no_seam_leaves_it_unconstrained() {
        let prompt = leaked(&[1, 2, 3, 4]);
        let structure = || {
            Some(tensorfold_engine::Structure {
                kind: tensorfold_engine::StructureKind::Json,
                text: "",
                ..tensorfold_engine::Structure::default()
            })
        };
        let plain = Arc::new(LaneHost::test_host(1));
        let job = plain.test_job(
            1,
            Box::new(Request {
                prompt,
                max_tokens: 4,
                structure: structure(),
                ..Request::default()
            }),
        );
        plain.test_push_queued(&job);
        assert!(open(&plain, &job));
        assert!(job.lock().unwrap().stream.as_ref().unwrap().grammar.is_none());

        let refusing = Arc::new(LaneHost::test_host(1).with_reply_grammar(Box::new(|_| {
            Err(crate::lane_host_grammar::ReplyError::NoCompiler)
        })));
        let done = Done::default();
        refusing
            .submit(
                2,
                Box::new(Request {
                    prompt,
                    max_tokens: 4,
                    structure: structure(),
                    ..Request::default()
                }),
                Box::new(done.clone()),
            )
            .expect("the queue");
        let job = {
            let mut shared = refusing.lock();
            let job = shared.queued.remove(0);
            shared.admitted.push(Arc::clone(&job));
            job
        };
        assert!(!open(&refusing, &job));
        let g = done.0.lock().unwrap();
        assert_eq!(g.reason, Some(Reason::Failed));
        assert_eq!(g.message, crate::lane_host_grammar::FAILED);
        assert_eq!(g.message, "the reply's grammar could not start (xgrammar)");
        drop(g);
        assert!(refusing.lock().admitted.is_empty());
        let j = job.lock().unwrap();
        assert!(!j.started && j.stream.is_none());
    }
}
