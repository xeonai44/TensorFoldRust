//! The lane host's batched prompt admission walks.
//!
//! Port of `zig/src/core/lane_host_many_test.zig` (234 lines, 8 walks at
//! `:92`, `:98`, `:104`, `:110`, `:115`, `:172`, `:176`, `:196`).
//!
//! Labelled adaptations: the engine thread's `LaneHost::run` / `admit_one` in
//! `lane_host.rs` are reserved by concurrent batches 267/270, so these walks
//! drive the safe host admission module `lane_host_many` with a local
//! `drive_until` loop (`admit_one_with` -> fill/step/deliver) and a test-only
//! `TestExec` implementing the engine's pointer-bound `add_streams` /
//! `add_stream_committed` calls; the rollback walks call the ported
//! `Fake::prefill_many` directly as upstream does; backend failure overrides
//! replace upstream's copied vtable with a forwarding `Backend` wrapper; sinks
//! are `Arc<Mutex<...>>`; leaked fake counters are read by raw pointer after
//! all replies finish (test-only `unsafe`). No production `unsafe` is added.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use tensorfold_engine::{Engine as _, Event, EventSink, Id, Info, Reason, Request, Sampling};

use crate::Error;
use crate::backend::{
    Backend, Begun, DecideError, DraftRequest, Features, Feed, FixedClock, Piece, Verified, Window,
};
use crate::config::{Config, Model};
use crate::fake::{self, Fake};
use crate::lane_host::LaneHost;
use crate::lane_host_many::{self, BatchOutcome, ManyExec};
use crate::stream::{Spec, Stream};

const LANES: u32 = 4;

#[derive(Clone, Default)]
struct BoxSink(Arc<Mutex<SinkInner>>);

#[derive(Default)]
struct SinkInner {
    tokens: Vec<u32>,
    done: Option<Reason>,
}

impl BoxSink {
    fn state(&self) -> (Vec<u32>, Option<Reason>) {
        let g = self.0.lock().unwrap_or_else(|e| e.into_inner());
        (g.tokens.clone(), g.done)
    }

    fn finished(&self) -> bool {
        self.0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .done
            .is_some()
    }
}

impl EventSink for BoxSink {
    fn event(&mut self, _id: Id, e: Event<'_>) {
        let mut g = self.0.lock().unwrap_or_else(|e| e.into_inner());
        match e {
            Event::Tokens(t) => g.tokens.extend_from_slice(t),
            Event::Finished(f) => g.done = Some(f.reason),
            _ => {}
        }
    }
}

/// Each reply the fake target's own continuation of its prompt.
///
/// Upstream: `lane_host_many_test.zig:41  fn expectOwn`.
fn expect_own(prompt: &[u32], tokens: &[u32]) {
    let mut history = prompt.to_vec();
    for &t in tokens {
        let want = fake::next(&history, None, history.len() as u64);
        assert_eq!(want, t, "token at {}", history.len());
        history.push(t);
    }
}

/// The engine-bound calls: `Engine::add_streams` over a taken batch, and a
/// solo `launch` for a warm, lone, prompt-only or non-batchable job.
struct TestExec;

impl ManyExec for TestExec {
    fn prefill_batch(
        &mut self,
        h: &Arc<LaneHost>,
        jobs: &[Arc<Mutex<LaneHostJob>>],
    ) -> BatchOutcome {
        let mut ptrs: Vec<*mut Stream<'static>> = Vec::with_capacity(jobs.len());
        for job in jobs {
            let mut j = job.lock().unwrap_or_else(|e| e.into_inner());
            let s = j.stream.as_mut().expect("setup opened a stream");
            ptrs.push(&mut **s as *mut Stream<'static>);
        }
        let mut out = BatchOutcome::new(jobs.len());
        let mut core = h.core.lock().unwrap_or_else(|e| e.into_inner());
        // Safety: test-only executor; each job owns its boxed stream and stays
        // admitted until delivery, and the engine adopts the streams on success
        // (the crate's documented pointer invariants).
        unsafe {
            core.add_streams(&ptrs, &mut out.errs, &mut out.done);
        }
        out
    }

    fn launch_alone(
        &mut self,
        h: &Arc<LaneHost>,
        job: &Arc<Mutex<LaneHostJob>>,
        began: Option<Instant>,
    ) -> bool {
        let (prompt_only, max_tokens) = {
            let j = job.lock().unwrap_or_else(|e| e.into_inner());
            (j.request.prompt_only(), j.request.max_tokens)
        };
        if !prompt_only && max_tokens == 0 && h.info.warm_turns {
            return crate::lane_host_warm::pass(h, job);
        }
        let fills = h.core.lock().unwrap_or_else(|e| e.into_inner()).fills();
        if fills {
            h.lock().filling.push(Arc::clone(job));
            return true;
        }
        crate::lane_host_load::calling(h, job);
        let ptr = {
            let j = job.lock().unwrap_or_else(|e| e.into_inner());
            match j.stream.as_ref() {
                Some(s) => &**s as *const Stream<'static> as *mut Stream<'static>,
                None => return true,
            }
        };
        let result = {
            let mut core = h.core.lock().unwrap_or_else(|e| e.into_inner());
            // Safety: test-only executor; the job owns its boxed stream.
            unsafe { core.add_stream_committed(ptr, &mut || {}) }
        };
        match result {
            Ok(()) => {
                crate::lane_host::prefilled(h, job, began, ptr);
                if !prompt_only {
                    let _ = crate::lane_host::deliver(h, job);
                }
                true
            }
            Err(Error::Cancelled) => crate::lane_host_end::cancel(h, job),
            Err(Error::LaneMemory) => crate::lane_host_end::requeue(h, job),
            Err(e) => crate::lane_host_end::drop_failed_error(h, job, &e),
        }
    }
}

type LaneHostJob = crate::lane_host::Job;

/// The engine thread's loop for these walks without `start()`: batched (or
/// single) admission, chunked fills, one round, delivery.
fn drive_until(host: &Arc<LaneHost>, exec: &mut TestExec, done: impl Fn() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        while lane_host_many::admit_one_with(host, exec) {}
        crate::lane_host_fill::run(host);
        {
            let mut core = host.core.lock().unwrap_or_else(|e| e.into_inner());
            if core.active_count() > 0 {
                core.step().expect("the round steps");
            }
        }
        crate::lane_host_end::deliver_pending(host);
        if done() {
            return;
        }
        assert!(Instant::now() < deadline, "the batched replies timed out");
        std::thread::yield_now();
    }
}

struct Passes {
    passes: usize,
    streams: usize,
}

/// `n` requests queued before the host starts (`sampled`: one the fake
/// refuses), replies checked, batched passes.
///
/// Upstream: `lane_host_many_test.zig:54  fn serve` / `:58  fn serveOn`.
fn serve(n: usize, memory_lanes: Option<usize>, sampled: Option<usize>) -> Passes {
    serve_on(n, memory_lanes, sampled, false)
}

fn serve_on(n: usize, memory_lanes: Option<usize>, sampled: Option<usize>, steps: bool) -> Passes {
    let cfg: &'static Config = Box::leak(Box::new(
        Config::new(
            &Model {
                exact_width: 8,
                gpu_tokens: true,
                hidden_rows: true,
                ..Model::default()
            },
            8,
            7,
        )
        .expect("the test config"),
    ));
    let mut fake = Fake::new();
    fake.memory_lanes = memory_lanes;
    fake.refuse_sampled = sampled.is_some();
    if steps {
        fake.batched_steps();
    } else {
        fake.batched();
    }
    let target: &'static mut Fake = Box::leak(Box::new(fake));
    let fake_ptr: *mut Fake = target;
    let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
    let core = crate::engine::Engine::init(cfg, target, clock);
    let host = Arc::new(LaneHost::new(
        core,
        Info {
            lanes: LANES,
            ..Info::default()
        },
    ));
    let mut prompts: Vec<&'static [u32]> = Vec::with_capacity(n);
    let mut sinks: Vec<BoxSink> = Vec::with_capacity(n);
    for i in 0..n {
        let prompt: &'static [u32] = Box::leak(vec![2, 7, 1, 8, 10 + i as u32].into_boxed_slice());
        prompts.push(prompt);
        let mut request = Request {
            prompt,
            max_tokens: 12,
            ..Request::default()
        };
        if sampled == Some(i) {
            request.sampling = Some(Sampling {
                seed: 3,
                temperature: 0.7,
                top_k: 5,
                ..Sampling::default()
            });
        }
        let sink = BoxSink::default();
        host.submit((i + 1) as Id, Box::new(request), Box::new(sink.clone()))
            .expect("queued");
        sinks.push(sink);
    }
    let mut exec = TestExec;
    drive_until(&host, &mut exec, || sinks.iter().all(BoxSink::finished));
    for (i, sink) in sinks.iter().enumerate() {
        let (tokens, done) = sink.state();
        if sampled == Some(i) {
            assert_eq!(
                done,
                Some(Reason::Failed),
                "the refused request fails alone"
            );
            continue;
        }
        assert_eq!(done, Some(Reason::Length));
        assert_eq!(tokens.len(), 12);
        expect_own(prompts[i], &tokens);
    }
    // Safety: the replies all finished, the host is not stepping (no thread
    // was started here), and the leaked fake is the core's backend; reading its
    // counters is quiescent.
    let (passes, streams) = unsafe { ((*fake_ptr).many_passes, (*fake_ptr).many_streams) };
    Passes { passes, streams }
}

/// Upstream: `lane_host_many_test.zig:92  test "queued requests share one
/// prompt pass, each reply the target's own continuation"`.
#[test]
fn queued_requests_share_one_prompt_pass_each_reply_the_targets_own_continuation() {
    let r = serve(4, None, None);
    assert_eq!(1, r.passes);
    assert_eq!(4, r.streams);
}

/// Upstream: `lane_host_many_test.zig:98  test "a backend that also fills by
/// chunks: short queued prompts still share one pass"`.
#[test]
fn a_backend_that_also_fills_by_chunks_short_queued_prompts_still_share_one_pass() {
    let r = serve_on(4, None, None, true);
    assert_eq!(1, r.passes);
    assert_eq!(4, r.streams);
}

/// Upstream: `lane_host_many_test.zig:104  test "more requests than lanes:
/// the free lanes' prompts in one pass, the rest after"`.
#[test]
fn more_requests_than_lanes_the_free_lanes_prompts_in_one_pass_the_rest_after() {
    let r = serve(6, None, None);
    assert!(r.passes >= 1);
    assert!((4..=6).contains(&r.streams));
}

/// Upstream: `lane_host_many_test.zig:110  test "a backend without room for
/// them all: they go one at a time, a later pass only as many as fit, same
/// replies"`.
#[test]
fn a_backend_without_room_for_them_all_goes_one_at_a_time_and_a_later_pass_only_as_many_as_fit() {
    let r = serve(4, Some(2), None);
    assert!(r.streams <= 2 * r.passes);
}

/// Upstream: `lane_host_many_test.zig:115  test "one request the backend
/// refuses fails alone: the pass is retried a stream at a time, the others'
/// replies kept"`.
#[test]
fn one_request_the_backend_refuses_fails_alone_and_the_pass_is_retried_a_stream_at_a_time() {
    let r = serve(4, None, Some(2));
    assert_eq!(0, r.passes);
}

struct LateCheck(Arc<AtomicBool>);

impl crate::stream::CancelCheck for LateCheck {
    fn is_cancelled(&mut self) -> bool {
        self.0.load(Ordering::SeqCst)
    }
}

static INCUMBENT: [u32; 2] = [8, 9];
static BATCH: [u32; 3] = [1, 2, 3];

/// Rollback includes the failing participant, but leaves an already-live
/// stream alone.
///
/// Upstream: `lane_host_many_test.zig:138  fn rollbackLate`.
fn rollback_late(yielding: bool) {
    for bad in 0..3 {
        let mut target = Fake::new();
        target.memory_lanes = Some(4);
        target.prefill_chunks = 2;
        target.batched();
        let mut incumbent = Stream::init(Spec::new("incumbent", &INCUMBENT, 1));
        let inc_ptr: *mut Stream<'static> = &mut incumbent;
        Backend::prefill(&mut target, inc_ptr).expect("the incumbent prefills");
        let mut streams: Vec<Box<Stream<'static>>> = (0..3)
            .map(|_| Box::new(Stream::init(Spec::new("batch", &BATCH, 1))))
            .collect();
        let raised = Arc::new(AtomicBool::new(false));
        let bad_ptr = &mut *streams[bad] as *mut Stream<'static> as usize;
        let hook_flag = Arc::clone(&raised);
        target.prefill_stream_hook = Some(Box::new(move |s, _chunk| {
            if s as usize == bad_ptr {
                hook_flag.store(true, Ordering::SeqCst);
            }
        }));
        let check = LateCheck(Arc::clone(&raised));
        if yielding {
            streams[bad].yield_check = Some(Box::new(check));
        } else {
            streams[bad].cancel_check = Some(Box::new(check));
        }
        let ptrs: Vec<*mut Stream<'static>> = streams
            .iter_mut()
            .map(|s| &mut **s as *mut Stream<'static>)
            .collect();
        let err = Backend::prefill_many(&mut target, &ptrs).expect_err("the batch rolls back");
        if yielding {
            assert!(matches!(err, Error::Yielded));
        } else {
            assert!(matches!(err, Error::Cancelled));
        }
        assert!(raised.load(Ordering::SeqCst));
        assert_eq!(1, target.lanes_count());
        assert!(target.lane_for_test(inc_ptr).is_some());
        target.prefill_stream_hook = None;
        raised.store(false, Ordering::SeqCst);
        for &p in &ptrs {
            Backend::prefill(&mut target, p).expect("each stream prefills alone");
        }
        assert_eq!(4, target.lanes_count());
        for &p in &ptrs {
            Backend::release(&mut target, p);
        }
        assert_eq!(1, target.lanes_count());
        Backend::release(&mut target, inc_ptr);
        assert_eq!(0, target.lanes_count());
    }
}

/// Upstream: `lane_host_many_test.zig:172  test "a cancelled batch rolls back
/// every participant including the failing stream, preserving an existing
/// lane"`.
#[test]
fn a_cancelled_batch_rolls_back_every_participant_including_the_failing_stream_preserving_an_existing_lane()
 {
    rollback_late(false);
}

/// Upstream: `lane_host_many_test.zig:176  test "a yielded batch rolls back
/// every participant including the failing stream, preserving an existing
/// lane"`.
#[test]
fn a_yielded_batch_rolls_back_every_participant_including_the_failing_stream_preserving_an_existing_lane()
 {
    rollback_late(true);
}

/// A forwarding backend whose `first` or `draft` refuses the stream whose
/// prompt ends in 11, as upstream's copied vtable with `OpenFailure` does.
struct OpenFailure {
    inner: Fake,
    fail_draft: bool,
}

impl OpenFailure {
    fn bad(s: *mut Stream<'_>) -> bool {
        // Safety: test-only; `s` is the live stream the engine calls through.
        unsafe { (*s).prompt()[4] == 11 }
    }

    fn gpu_failed() -> Error {
        Error::Backend("GpuFailed".into())
    }
}

impl Backend for OpenFailure {
    fn prefill(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        self.inner.prefill(s)
    }

    fn prefill_step(&mut self, s: *mut Stream<'_>, max_rows: u32) -> Result<Option<bool>, Error> {
        self.inner.prefill_step(s, max_rows)
    }

    fn prefill_many(&mut self, ss: &[*mut Stream<'_>]) -> Result<bool, Error> {
        self.inner.prefill_many(ss)
    }

    fn many_rows(&self) -> u32 {
        self.inner.many_rows()
    }

    fn has_prefill_many(&self) -> bool {
        self.inner.has_prefill_many()
    }

    fn first(&mut self, s: *mut Stream<'_>, position: u64) -> Result<u64, Error> {
        if !self.fail_draft && Self::bad(s) {
            return Err(Self::gpu_failed());
        }
        self.inner.first(s, position)
    }

    fn queue(&mut self, s: *mut Stream<'_>, feed: Feed, position: u64) -> Result<u64, Error> {
        self.inner.queue(s, feed, position)
    }

    fn first_masked(
        &mut self,
        s: *mut Stream<'_>,
        position: u64,
        mask: &[u32],
    ) -> Result<u64, Error> {
        self.inner.first_masked(s, position, mask)
    }

    fn read(&mut self, handle: u64) -> Result<u32, Error> {
        self.inner.read(handle)
    }

    fn verify(&mut self, windows: &[Window<'_>], out: &mut [Verified<'_>]) -> Result<(), Error> {
        self.inner.verify(windows, out)
    }

    fn keep(&mut self, windows: &[Window<'_>], paths: &[&[u32]]) -> Result<(), Error> {
        self.inner.keep(windows, paths)
    }

    fn draft(&mut self, requests: &[DraftRequest<'_, '_>]) -> Result<(), Error> {
        if self.fail_draft {
            for r in requests {
                if Self::bad(r.stream) {
                    return Err(Self::gpu_failed());
                }
            }
        }
        self.inner.draft(requests)
    }

    fn first_row(&mut self, s: *mut Stream<'_>) -> Result<tensorfold_engine::LogprobRow, Error> {
        self.inner.first_row(s)
    }

    fn features(
        &mut self,
        s: *mut Stream<'_>,
        taps: &[u32],
        start: u64,
        count: u32,
    ) -> Result<Features, Error> {
        self.inner.features(s, taps, start, count)
    }

    fn cancel_prefill(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        self.inner.cancel_prefill(s)
    }

    fn reports_fill(&self) -> bool {
        self.inner.reports_fill()
    }

    fn first_before_draft(&self) -> bool {
        self.inner.first_before_draft()
    }

    fn defer_lone_draft(&self) -> bool {
        self.inner.defer_lone_draft()
    }

    fn keep_full_lone(&self) -> bool {
        self.inner.keep_full_lone()
    }

    fn penalties(&self) -> bool {
        self.inner.penalties()
    }

    fn warm_images(&self) -> bool {
        self.inner.warm_images()
    }

    fn has_grow(&self) -> bool {
        self.inner.has_grow()
    }

    fn grow(&mut self, w: Window<'_>) -> bool {
        self.inner.grow(w)
    }

    fn has_pieces(&self) -> bool {
        self.inner.has_pieces()
    }

    fn has_join(&self) -> bool {
        self.inner.has_join()
    }

    fn has_pieces_run(&self) -> bool {
        self.inner.has_pieces_run()
    }

    fn has_finals(&self) -> bool {
        self.inner.has_finals()
    }

    fn begin(&mut self, s: *mut Stream<'_>) -> Result<Begun, Error> {
        self.inner.begin(s)
    }

    fn piece(&mut self, s: *mut Stream<'_>, start: u64, end: u64, save: bool) -> Result<(), Error> {
        self.inner.piece(s, start, end, save)
    }

    fn finish(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        self.inner.finish(s)
    }

    fn join(&mut self, s: *mut Stream<'_>) -> Result<bool, Error> {
        self.inner.join(s)
    }

    fn pieces(&mut self, list: &[Piece<'_>]) -> Result<(), Error> {
        self.inner.pieces(list)
    }

    fn has_features(&self) -> bool {
        self.inner.has_features()
    }

    fn has_cancel_prefill(&self) -> bool {
        self.inner.has_cancel_prefill()
    }

    fn has_draft_capacity(&self) -> bool {
        self.inner.has_draft_capacity()
    }

    fn draft_capacity(&mut self, s: *mut Stream<'_>) -> u32 {
        self.inner.draft_capacity(s)
    }

    fn has_held(&self) -> bool {
        self.inner.has_held()
    }

    fn held_drafts(&mut self, s: *mut Stream<'_>, out: &mut [&mut [u32]]) -> Result<bool, Error> {
        self.inner.held_drafts(s, out)
    }

    fn has_first_row(&self) -> bool {
        self.inner.has_first_row()
    }

    fn has_first_masked(&self) -> bool {
        self.inner.has_first_masked()
    }

    fn has_fill_step(&self) -> bool {
        self.inner.has_fill_step()
    }

    fn chunk_invariant(&self) -> bool {
        self.inner.chunk_invariant()
    }

    fn has_embedding(&self) -> bool {
        self.inner.has_embedding()
    }

    fn has_readout_finish(&self) -> bool {
        self.inner.has_readout_finish()
    }

    fn score(
        &mut self,
        prompt: &[u32],
        labels: &[u32],
        logits: &mut [f64],
        mass: bool,
    ) -> Result<f64, Error> {
        self.inner.score(prompt, labels, logits, mass)
    }

    fn decide(
        &mut self,
        trunk: &[u32],
        branches: &[&[u32]],
        counts: &[usize],
        labels: &[u32],
        logits: &mut [f64],
    ) -> Result<(), DecideError> {
        self.inner.decide(trunk, branches, counts, labels, logits)
    }

    fn has_score(&self) -> bool {
        self.inner.has_score()
    }

    fn has_decide(&self) -> bool {
        self.inner.has_decide()
    }

    fn release(&mut self, s: *mut Stream<'_>) {
        self.inner.release(s);
    }
}

/// Upstream: `lane_host_many_test.zig:196  test "a successful prompt batch
/// followed by one first-token or draft error leaves the other replies
/// intact"`.
#[test]
fn a_successful_prompt_batch_followed_by_one_first_token_or_draft_error_leaves_the_other_replies_intact()
 {
    for draft in [false, true] {
        let cfg: &'static Config = Box::leak(Box::new(
            Config::new(
                &Model {
                    exact_width: 8,
                    gpu_tokens: true,
                    hidden_rows: true,
                    mtp: true,
                    speculate: true,
                    speculate_early: false,
                    drafts: 3,
                    ..Model::default()
                },
                8,
                7,
            )
            .expect("the test config"),
        ));
        let mut fake = Fake::new();
        fake.memory_lanes = Some(3);
        fake.batched();
        let target: &'static mut OpenFailure = Box::leak(Box::new(OpenFailure {
            inner: fake,
            fail_draft: draft,
        }));
        let target_ptr: *mut OpenFailure = target;
        let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
        let core = crate::engine::Engine::init(cfg, target, clock);
        let host = Arc::new(LaneHost::new(
            core,
            Info {
                lanes: 3,
                ..Info::default()
            },
        ));
        let mut prompts: Vec<&'static [u32]> = Vec::with_capacity(3);
        let mut sinks: Vec<BoxSink> = Vec::with_capacity(3);
        for i in 0..3 {
            let prompt: &'static [u32] =
                Box::leak(vec![2, 7, 1, 8, 10 + i as u32].into_boxed_slice());
            prompts.push(prompt);
            let request = Request {
                prompt,
                max_tokens: 12,
                ..Request::default()
            };
            let sink = BoxSink::default();
            host.submit((i + 1) as Id, Box::new(request), Box::new(sink.clone()))
                .expect("queued");
            sinks.push(sink);
        }
        let mut exec = TestExec;
        drive_until(&host, &mut exec, || sinks.iter().all(BoxSink::finished));
        for (i, sink) in sinks.iter().enumerate() {
            let (tokens, done) = sink.state();
            if i == 1 {
                assert_eq!(done, Some(Reason::Failed));
            } else {
                assert_eq!(done, Some(Reason::Length));
                assert_eq!(tokens.len(), 12);
                expect_own(prompts[i], &tokens);
            }
        }
        // Safety: every reply finished and no engine thread is running; the
        // leaked wrapper is the core's backend.
        let (passes, streams, lanes) = unsafe {
            (
                (*target_ptr).inner.many_passes,
                (*target_ptr).inner.many_streams,
                (*target_ptr).inner.lanes_count(),
            )
        };
        assert_eq!(1, passes);
        assert_eq!(3, streams);
        assert_eq!(0, lanes);
        assert_eq!(
            0,
            host.core
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .active_count()
        );
    }
}

/// A host over a leaked fake, configured for the planning predicate walks.
fn test_host(lanes: u32, configure: impl FnOnce(&mut Fake)) -> LaneHost {
    let cfg: &'static Config = Box::leak(Box::new(
        Config::new(&Model::default(), 1, 0).expect("the test config"),
    ));
    let mut fake = Fake::new();
    configure(&mut fake);
    let fake: &'static mut Fake = Box::leak(Box::new(fake));
    let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
    let core = crate::engine::Engine::init(cfg, fake, clock);
    LaneHost::new(
        core,
        Info {
            lanes,
            ..Info::default()
        },
    )
}

fn queue_job(h: &LaneHost, id: Id) {
    let job = h.test_job(
        id,
        Box::new(Request {
            prompt: &[1, 2, 3],
            max_tokens: 1,
            ..Request::default()
        }),
    );
    h.test_push_queued(&job);
}

/// Port-added walk of `lane_host_admit.zig:109 batches`: prompts batch only
/// with `prefill_many`, chunked fills need `many_rows`, two jobs wait and two
/// lanes are free.
#[test]
fn batches_predicate_mirrors_the_host_planning_rules() {
    // a plain backend does not take several prompts
    let plain = test_host(4, |_| {});
    queue_job(&plain, 1);
    queue_job(&plain, 2);
    assert!(!lane_host_many::batches(&plain));

    // batched: one queued is not enough; two queued with two free lanes is
    let batched = test_host(4, |f| {
        f.batched();
    });
    queue_job(&batched, 1);
    assert!(!lane_host_many::batches(&batched));
    queue_job(&batched, 2);
    assert!(lane_host_many::batches(&batched));

    // two lanes free is the floor: four lanes with three admitted leaves one
    let one_free = test_host(4, |f| {
        f.batched();
    });
    for id in 1..=3 {
        let job = one_free.test_job(
            id,
            Box::new(Request {
                prompt: &[1],
                max_tokens: 1,
                ..Request::default()
            }),
        );
        one_free.test_push_admitted(&job);
    }
    queue_job(&one_free, 4);
    queue_job(&one_free, 5);
    assert!(!lane_host_many::batches(&one_free));

    // one lane never has two free
    let single = test_host(1, |f| {
        f.batched();
    });
    queue_job(&single, 1);
    queue_job(&single, 2);
    assert!(!lane_host_many::batches(&single));

    // chunked fills without many_rows refuse batching; batched_steps gives 8
    let no_rows = test_host(4, |f| {
        f.stepped();
        f.batched();
    });
    queue_job(&no_rows, 1);
    queue_job(&no_rows, 2);
    assert!(!lane_host_many::batches(&no_rows));
    let rows = test_host(4, |f| {
        f.batched_steps();
    });
    queue_job(&rows, 1);
    queue_job(&rows, 2);
    assert!(lane_host_many::batches(&rows));

    // the memory-lane cap shrinks the free lanes (2 lanes, 1 admitted -> 1 free)
    let capped = test_host(4, |f| {
        f.batched();
    });
    capped.set_memory_lanes(Some(2));
    let admitted = capped.test_job(
        1,
        Box::new(Request {
            prompt: &[1],
            max_tokens: 1,
            ..Request::default()
        }),
    );
    capped.test_push_admitted(&admitted);
    queue_job(&capped, 2);
    queue_job(&capped, 3);
    assert!(!lane_host_many::batches(&capped));
}

/// Port-added walk of `lanes/open.zig:63 batchable`: short, text-only, no
/// kept prefix to restore.
#[test]
fn batchable_predicate_checks_rows_prompt_length_images_and_reuse() {
    let prompt = [1u32, 2, 3];
    let mut stream = Stream::init(Spec::new("s", &prompt, 1));
    assert!(lane_host_many::batchable(&stream, 8));
    assert!(lane_host_many::batchable(&stream, 3));
    assert!(!lane_host_many::batchable(&stream, 2));
    assert!(!lane_host_many::batchable(&stream, 0));
    let image = tensorfold_engine::Image {
        pixels: &[],
        gh: 1,
        gw: 1,
        at: 0,
        tokens: 1,
        content_size: None,
        hash: 1,
    };
    let with_image: &'static [tensorfold_engine::Image<'static>] = Box::leak(Box::new([image]));
    stream.images = with_image;
    assert!(!lane_host_many::batchable(&stream, 8));
    stream.images = &[];
    // Safety: test-only null saved marker; `batchable` only tests its nullity
    // and never dereferences it.
    stream.reuse.saved = std::ptr::null_mut();
    assert!(lane_host_many::batchable(&stream, 8));
}
