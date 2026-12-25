//! The lane host's load-ledger walks: queue counts, work accounting, capacity and detach.
//!
//! Port of `zig/src/core/lane_host_load_test.zig` (412 lines) and the
//! accounting walks of `lane_host_load_account_test.zig` that fit the port's
//! fake backend. The Rust `Fake` has no batched prefill, no `memory_lanes`
//! requeue path and no warm-turn driver, so those upstream walks are reported
//! skipped; the host-side publication, counters, work accounting and capacity
//! are exercised below through a capture producer implementing the shared
//! `LoadProducer` seam.

use crate::backend::FixedClock;
use crate::config::{Config, Model};
use crate::fake::Fake;
use crate::lane_host::LaneHost;
use crate::lane_host_load::{self, Mode, Pool, Requests, Work};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex};
use tensorfold_core::load_ledger::{Capacity, LoadProducer};
use tensorfold_engine::{Engine as _, Event, EventSink, Id, Info, Reason, Request};

#[derive(Default)]
struct Captured {
    requests: Option<Requests>,
    work: Option<Work>,
    capacity: Option<Capacity>,
    pool: Option<Pool>,
    calls: u32,
    pool_calls: u32,
}

#[derive(Clone, Default)]
struct Capture(Arc<Mutex<Captured>>);

impl Capture {
    fn read(&self) -> Captured {
        let g = self.0.lock().unwrap();
        Captured {
            requests: g.requests,
            work: g.work,
            capacity: g.capacity,
            pool: g.pool,
            calls: g.calls,
            pool_calls: g.pool_calls,
        }
    }
    fn calls(&self) -> u32 {
        self.0.lock().unwrap().calls
    }
}

impl LoadProducer for Capture {
    fn publish(
        &self,
        requests: Option<Requests>,
        work: Option<Work>,
        capacity: Option<Capacity>,
    ) {
        let mut g = self.0.lock().unwrap();
        g.requests = requests;
        g.work = work;
        g.capacity = capacity;
        g.calls += 1;
    }

    fn publish_pool(&self, pool: Pool) {
        let mut g = self.0.lock().unwrap();
        g.pool = Some(pool);
        g.pool_calls += 1;
    }
}

#[derive(Clone, Default)]
struct Boxed {
    inner: Arc<Mutex<BoxedInner>>,
}

#[derive(Default)]
struct BoxedInner {
    tokens: usize,
    done: Option<Reason>,
}

impl EventSink for Boxed {
    fn event(&mut self, _id: Id, e: Event<'_>) {
        let mut g = self.inner.lock().unwrap();
        match e {
            Event::Tokens(t) => g.tokens += t.len(),
            Event::Finished(f) => g.done = Some(f.reason),
            _ => {}
        }
    }
}

impl Boxed {
    fn wait(&self) -> Reason {
        let until = std::time::Instant::now() + std::time::Duration::from_secs(30);
        loop {
            if let Some(r) = self.inner.lock().unwrap().done {
                return r;
            }
            assert!(std::time::Instant::now() < until, "ReplyNeverFinished");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
}

fn core_for(stepped: bool, prefill_chunks: usize) -> (crate::engine::Engine<'static>, *mut Fake) {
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
    let fake: &'static mut Fake = Box::leak(Box::new(Fake::new()));
    fake.prefill_chunks = prefill_chunks;
    let fake_ptr: *mut Fake = fake;
    let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
    let core = if stepped {
        crate::engine::Engine::init(cfg, fake.stepped(), clock)
    } else {
        crate::engine::Engine::init(cfg, fake, clock)
    };
    (core, fake_ptr)
}

/// Upstream: `lane_host_load_test.zig:71` "queued requests show in the ledger
/// as they arrive, before the engine thread takes them".
#[test]
fn queued_requests_show_in_the_ledger_as_they_arrive_before_the_engine_thread_takes_them() {
    let (core, _fake) = core_for(false, 3);
    let host = LaneHost::new(
        core,
        Info {
            lanes: 2,
            ..Info::default()
        },
    );
    let capture = Capture::default();
    host.attach_load(Some(Arc::new(capture.clone())));
    let short: &'static [u32] = Box::leak(vec![2u32, 7, 1].into_boxed_slice());
    let long: &'static [u32] = Box::leak(vec![2u32, 7, 1, 8, 2, 8].into_boxed_slice());
    let a = Boxed::default();
    let b = Boxed::default();
    host.submit(
        1,
        Box::new(Request {
            prompt: short,
            max_tokens: 4,
            ..Request::default()
        }),
        Box::new(a.clone()),
    )
    .unwrap();
    host.submit(
        2,
        Box::new(Request {
            prompt: long,
            max_tokens: 4,
            ..Request::default()
        }),
        Box::new(b.clone()),
    )
    .unwrap();
    let queued = capture.read().requests.expect("requests group");
    assert_eq!(queued.waiting, 2);
    assert_eq!(queued.running, 0);
    assert_eq!(queued.waiting_prompt_tokens, 9);
    assert_eq!(queued.filling_left, Some(0)); // nothing fills: a zero, not unknown
    assert_eq!(queued.started, 2);
    assert_eq!(queued.waiting_total(), 2);
    let host = host.start();
    assert_eq!(Reason::Length, a.wait());
    assert_eq!(Reason::Length, b.wait());
    host.publish_load();
    let done = capture.read().requests.expect("requests group");
    assert_eq!(done.waiting, 0);
    assert_eq!(done.waiting_prompt_tokens, 0);
    let status = host.status(&mut []);
    assert_eq!(status.preemptions, None); // the ledger counts give-ups; no constant zero
    host.attach_load(None);
    host.stop();
}

/// Upstream: `lane_host_load_test.zig:179` "after detach the host's work
/// reaches the ledger no more".
#[test]
fn after_detach_the_host_s_work_reaches_the_ledger_no_more() {
    let (core, _fake) = core_for(false, 3);
    let host = LaneHost::new(
        core,
        Info {
            lanes: 2,
            ..Info::default()
        },
    );
    let capture = Capture::default();
    host.attach_load(Some(Arc::new(capture.clone())));
    host.attach_load(None);
    let calls = capture.calls();
    let host = host.start();
    let prompt: &'static [u32] = Box::leak(vec![2u32, 7, 1].into_boxed_slice());
    let a = Boxed::default();
    host.submit(
        1,
        Box::new(Request {
            prompt,
            max_tokens: 4,
            ..Request::default()
        }),
        Box::new(a.clone()),
    )
    .unwrap();
    assert_eq!(Reason::Length, a.wait());
    host.publish_load();
    assert_eq!(capture.calls(), calls);
    host.stop();
}

/// Hand-moved awake clock for the accounting walks (`lane_host_load_account_test.zig`).
fn hand_clock() -> (Arc<AtomicI64>, impl Fn() -> i128 + Send + Sync + 'static) {
    let ns = Arc::new(AtomicI64::new(1));
    let read = Arc::clone(&ns);
    (ns, move || i128::from(read.load(Ordering::SeqCst)))
}

fn account_job(
    host: &LaneHost,
    prompt: &'static [u32],
    at: u32,
) -> Arc<Mutex<crate::lane_host::Job>> {
    let req = Box::new(Request {
        prompt,
        max_tokens: 4,
        ..Request::default()
    });
    let stream = Box::new(crate::stream::Stream::init(crate::stream::Spec::new(
        "load", prompt, 4,
    )));
    let job = host.test_job_with_stream(1, req, stream);
    {
        let mut j = job.lock().unwrap();
        if let Some(s) = j.stream.as_mut() {
            s.fill_at.store(at, Ordering::Relaxed);
        }
    }
    job
}

fn work_of(host: &LaneHost, capture: &Capture) -> Work {
    host.publish_load();
    capture.read().work.expect("work group")
}

/// Upstream: `lane_host_load_account_test.zig:90` "waiting between a pass's
/// calls is not busy time; each chunk's work moves with its own time".
#[test]
fn waiting_between_a_pass_s_calls_is_not_busy_time_each_chunk_s_work_moves_with_its_own_time() {
    let (ns, read) = hand_clock();
    let prompt: &'static [u32] = Box::leak(vec![5u32; 1000].into_boxed_slice());
    let (core, _fake) = core_for(false, 1);
    let host = LaneHost::new(
        core,
        Info {
            lanes: 2,
            ..Info::default()
        },
    )
    .with_load_clock(read);
    let capture = Capture::default();
    host.attach_load(Some(Arc::new(capture.clone())));
    let job = account_job(&host, prompt, 0);
    lane_host_load::began(&host, &job);
    lane_host_load::calling(&host, &job);
    ns.fetch_add(800, Ordering::SeqCst);
    job.lock()
        .unwrap()
        .stream
        .as_ref()
        .unwrap()
        .fill_at
        .store(800, Ordering::Relaxed);
    {
        let mut j = job.lock().unwrap();
        lane_host_load::progress(&host, &mut j);
    }
    let w = work_of(&host, &capture);
    assert_eq!(w.prefill_compute, 800);
    assert_eq!(w.prefill_busy_ns, 800);
    ns.fetch_add(500, Ordering::SeqCst); // another stream's work: not this pass's
    lane_host_load::calling(&host, &job);
    ns.fetch_add(200, Ordering::SeqCst);
    job.lock()
        .unwrap()
        .stream
        .as_ref()
        .unwrap()
        .fill_at
        .store(1000, Ordering::Relaxed);
    {
        let mut j = job.lock().unwrap();
        lane_host_load::credit(&host, &mut j);
    }
    let w = work_of(&host, &capture);
    assert_eq!(w.prefill_compute, 1000);
    assert_eq!(w.prefill_busy_ns, 1000);
}

/// Upstream: `lane_host_load_account_test.zig:108` "a start in doubt counts
/// nothing until the report, which counts the whole prompt with the whole
/// time".
#[test]
fn a_start_in_doubt_counts_nothing_until_the_report_which_counts_the_whole_prompt_with_the_whole_time() {
    let (ns, read) = hand_clock();
    let prompt: &'static [u32] = Box::leak(vec![5u32; 1000].into_boxed_slice());
    let (core, _fake) = core_for(false, 1);
    let host = LaneHost::new(
        core,
        Info {
            lanes: 2,
            ..Info::default()
        },
    )
    .with_load_clock(read);
    let capture = Capture::default();
    host.attach_load(Some(Arc::new(capture.clone())));
    let job = account_job(&host, prompt, 400); // a reuse hint the backend rejected without saying so
    lane_host_load::began(&host, &job);
    lane_host_load::calling(&host, &job);
    ns.fetch_add(800, Ordering::SeqCst);
    job.lock()
        .unwrap()
        .stream
        .as_ref()
        .unwrap()
        .fill_at
        .store(800, Ordering::Relaxed);
    {
        let mut j = job.lock().unwrap();
        lane_host_load::progress(&host, &mut j);
    }
    let w = work_of(&host, &capture);
    assert_eq!((w.prefill_compute, w.prefill_busy_ns), (0, 0));
    lane_host_load::calling(&host, &job);
    ns.fetch_add(200, Ordering::SeqCst);
    {
        let mut j = job.lock().unwrap();
        lane_host_load::credit(&host, &mut j);
    }
    let w = work_of(&host, &capture);
    assert_eq!((w.prefill_compute, w.prefill_busy_ns), (1000, 1000));
}

/// Upstream: `lane_host_load_account_test.zig:124` "a confirmed restore counts
/// from its end; a rejected one counts from zero".
#[test]
fn a_confirmed_restore_counts_from_its_end_a_rejected_one_counts_from_zero() {
    let (ns, read) = hand_clock();
    let prompt: &'static [u32] = Box::leak(vec![5u32; 1000].into_boxed_slice());
    let (core, _fake) = core_for(false, 1);
    let host = LaneHost::new(
        core,
        Info {
            lanes: 2,
            ..Info::default()
        },
    )
    .with_load_clock(read);
    let capture = Capture::default();
    host.attach_load(Some(Arc::new(capture.clone())));
    let kept = account_job(&host, prompt, 400);
    kept.lock().unwrap().stream.as_mut().unwrap().cached = 400;
    lane_host_load::began(&host, &kept);
    lane_host_load::calling(&host, &kept);
    ns.fetch_add(400, Ordering::SeqCst);
    kept.lock()
        .unwrap()
        .stream
        .as_ref()
        .unwrap()
        .fill_at
        .store(800, Ordering::Relaxed);
    {
        let mut j = kept.lock().unwrap();
        lane_host_load::progress(&host, &mut j);
    }
    let w = work_of(&host, &capture);
    assert_eq!((w.prefill_compute, w.prefill_busy_ns), (400, 400));
    {
        let mut j = kept.lock().unwrap();
        lane_host_load::credit(&host, &mut j);
    }
    // 200 more computed after 0 ns: tokens move, and only the time since the last take
    let w = work_of(&host, &capture);
    assert_eq!(w.prefill_compute, 600);
    assert_eq!(w.prefill_cache, 400);
    assert_eq!(w.prefill_busy_ns, 400);
    let rejected = account_job(&host, prompt, 400);
    lane_host_load::began(&host, &rejected);
    {
        let mut g = rejected.lock().unwrap();
        let s = g.stream.as_mut().unwrap();
        s.reuse_failed = true;
        s.fill_at.store(0, Ordering::Relaxed);
    }
    lane_host_load::calling(&host, &rejected);
    ns.fetch_add(256, Ordering::SeqCst);
    rejected
        .lock()
        .unwrap()
        .stream
        .as_ref()
        .unwrap()
        .fill_at
        .store(256, Ordering::Relaxed);
    {
        let mut j = rejected.lock().unwrap();
        lane_host_load::progress(&host, &mut j);
    }
    let w = work_of(&host, &capture);
    assert_eq!((w.prefill_compute, w.prefill_busy_ns), (856, 656));
    {
        let mut j = rejected.lock().unwrap();
        lane_host_load::credit(&host, &mut j);
    }
    host.publish_load();
    assert_eq!(capture.read().requests.unwrap().restore_fallbacks, 1);
}

/// Upstream: `lane_host_load_account_test.zig:185` "a batch counts every
/// completed prompt, a later first-token failure included, and its call once".
#[test]
fn a_batch_counts_every_completed_prompt_a_later_first_token_failure_included_and_its_call_once() {
    let (ns, read) = hand_clock();
    let prompt: &'static [u32] = Box::leak(vec![5u32; 1000].into_boxed_slice());
    let (core, _fake) = core_for(false, 1);
    let host = LaneHost::new(
        core,
        Info {
            lanes: 2,
            ..Info::default()
        },
    )
    .with_load_clock(read);
    let capture = Capture::default();
    host.attach_load(Some(Arc::new(capture.clone())));
    let a = account_job(&host, prompt, 0);
    let b = account_job(&host, prompt, 0);
    let c = account_job(&host, prompt, 0);
    for j in [&a, &b, &c] {
        lane_host_load::began(&host, j);
    }
    let t0 = lane_host_load::clock(&host);
    ns.fetch_add(900, Ordering::SeqCst);
    lane_host_load::credit_batch(&host, &[a.clone(), b.clone(), c.clone()], &[true, true, false], t0);
    let w = work_of(&host, &capture);
    assert_eq!((w.prefill_compute, w.prefill_busy_ns), (2000, 900));
    {
        let mut j = a.lock().unwrap();
        lane_host_load::credit(&host, &mut j);
    }
    let w = work_of(&host, &capture);
    assert_eq!((w.prefill_compute, w.prefill_busy_ns), (2000, 900));
}

/// Upstream: `lane_host_load_account_test.zig:212` "an unconfirmed reuse hint
/// leaves the whole prompt to fill; a confirmed restore leaves the rest".
#[test]
fn an_unconfirmed_reuse_hint_leaves_the_whole_prompt_to_fill_a_confirmed_restore_leaves_the_rest() {
    let prompt: &'static [u32] = Box::leak(vec![5u32; 1000].into_boxed_slice());
    let (core, _fake) = core_for(false, 1);
    let host = LaneHost::new(
        core,
        Info {
            lanes: 2,
            ..Info::default()
        },
    );
    let capture = Capture::default();
    host.attach_load(Some(Arc::new(capture.clone())));
    let j = account_job(&host, prompt, 900); // may yet refuse the 900-token restore
    host.test_push_admitted(&j);
    host.publish_load();
    assert_eq!(capture.read().requests.unwrap().filling_left, Some(0));
    lane_host_load::began(&host, &j); // began's own publish must show the fill
    assert_eq!(capture.read().requests.unwrap().filling_left, Some(1000)); // an upper bound, not 100
    {
        let mut g = j.lock().unwrap();
        let s = g.stream.as_mut().unwrap();
        s.cached = 900; // the first chunk returned: the restore held
    }
    lane_host_load::calling(&host, &j);
    {
        let mut g = j.lock().unwrap();
        lane_host_load::progress(&host, &mut g);
    }
    host.publish_load();
    assert_eq!(capture.read().requests.unwrap().filling_left, Some(100));
    host.attach_load(None);
}

/// Hand-moved awake clock for the accounting walks (`Frozen`, upstream
/// `lane_host_load_test.zig:197`): only prompt chunks advance it.
struct Frozen {
    ns: Arc<AtomicI64>,
    chunks: Arc<Mutex<u64>>,
}

impl Frozen {
    fn new() -> Frozen {
        Frozen {
            ns: Arc::new(AtomicI64::new(1)),
            chunks: Arc::new(Mutex::new(0)),
        }
    }
    fn clock(&self) -> impl Fn() -> i128 + Send + Sync + 'static {
        let ns = Arc::clone(&self.ns);
        move || i128::from(ns.load(Ordering::SeqCst))
    }
    fn ticker(&self) -> impl FnMut(usize) + Send + 'static {
        let ns = Arc::clone(&self.ns);
        let chunks = Arc::clone(&self.chunks);
        move |_| {
            ns.fetch_add(1000, Ordering::SeqCst);
            *chunks.lock().unwrap() += 1;
        }
    }
    fn expect_busy(&self, work: Work) {
        assert_eq!(*self.chunks.lock().unwrap() * 1000, work.prefill_busy_ns);
    }
}

/// Upstream: `lane_host_load_test.zig:253` "a request counts its computed
/// prompt once, its output after the first token, and its prompt calls' time".
#[test]
fn a_request_counts_its_computed_prompt_once_its_output_after_the_first_token_and_its_prompt_calls_time() {
    let (core, fake) = core_for(false, 3);
    let frozen = Frozen::new();
    let host = LaneHost::new(
        core,
        Info {
            lanes: 2,
            ..Info::default()
        },
    )
    .with_load_clock(frozen.clock());
    let capture = Capture::default();
    host.attach_load(Some(Arc::new(capture.clone())));
    // SAFETY: the leaked fake is the core's backend; the host is not started
    // yet, so this single-threaded hook assignment is before any engine use.
    unsafe {
        (*fake).prefill_hook = Some(Box::new(frozen.ticker()));
    }
    let host = host.start();
    let prompt: &'static [u32] = Box::leak(vec![2u32, 7, 1, 8, 2, 8].into_boxed_slice());
    let a = Boxed::default();
    host.submit(
        1,
        Box::new(Request {
            prompt,
            max_tokens: 8,
            ..Request::default()
        }),
        Box::new(a.clone()),
    )
    .unwrap();
    assert_eq!(Reason::Length, a.wait());
    host.publish_load();
    let w = capture.read().work.expect("work group");
    assert_eq!(w.prefill_compute, 6);
    assert_eq!(w.prefill_cache, 0);
    assert_eq!(w.decode, 7); // the first of 8 came from the prompt pass
    assert!(w.prefill_busy_ns > 0);
    frozen.expect_busy(w);
    host.stop();
}

/// Upstream: `lane_host_load_test.zig:276` "chunked passes count each chunk
/// once and only their own chunks' time".
#[test]
fn chunked_passes_count_each_chunk_once_and_only_their_own_chunks_time() {
    let (core, fake) = core_for(true, 3);
    let frozen = Frozen::new();
    let host = LaneHost::new(
        core,
        Info {
            lanes: 2,
            ..Info::default()
        },
    )
    .with_load_clock(frozen.clock());
    let capture = Capture::default();
    host.attach_load(Some(Arc::new(capture.clone())));
    // SAFETY: the leaked fake is the core's backend, assigned before start.
    unsafe {
        (*fake).prefill_hook = Some(Box::new(frozen.ticker()));
    }
    let host = host.start();
    let one: &'static [u32] = Box::leak(vec![2u32, 7, 1, 8, 2, 8].into_boxed_slice());
    let two: &'static [u32] = Box::leak(vec![3u32, 1, 4, 1, 5, 9, 2, 6, 5].into_boxed_slice());
    let a = Boxed::default();
    let b = Boxed::default();
    host.submit(
        1,
        Box::new(Request {
            prompt: one,
            max_tokens: 8,
            ..Request::default()
        }),
        Box::new(a.clone()),
    )
    .unwrap();
    host.submit(
        2,
        Box::new(Request {
            prompt: two,
            max_tokens: 4,
            ..Request::default()
        }),
        Box::new(b.clone()),
    )
    .unwrap();
    assert_eq!(Reason::Length, a.wait());
    assert_eq!(Reason::Length, b.wait());
    host.publish_load();
    let w = capture.read().work.expect("work group");
    assert_eq!(w.prefill_compute, 15);
    frozen.expect_busy(w);
    host.stop();
}

/// Upstream: `lane_host_load_test.zig:358` "a window engine shows its mode and
/// free lanes; a paged one shows its pool as soon as it attaches" (adapted to
/// the producer seam; the server ledger's `parked` state belongs to the
/// server-side `Ledger`).
#[test]
fn a_window_engine_shows_its_mode_and_free_lanes_and_a_paged_one_shows_its_pool_on_attach() {
    let (core, _fake) = core_for(false, 3);
    let host = LaneHost::new(core, Info { lanes: 3, ..Info::default() });
    let capture = Capture::default();
    host.set_capacity(Some(crate::lane_host_load::Source { mode: Mode::Window }));
    host.attach_load(Some(Arc::new(capture.clone())));
    let window = capture.read();
    assert_eq!(window.capacity.expect("capacity").mode, Mode::Window);
    assert_eq!(window.capacity.expect("capacity").lanes_free, 3);
    assert!(window.pool.is_none());
    host.attach_load(None);
    let calls = capture.calls();
    host.set_capacity(Some(crate::lane_host_load::Source { mode: Mode::Paged }));
    lane_host_load::pool_changed(
        &host,
        Pool {
            capacity: 4096,
            available: 4096,
            ..Pool::default()
        },
    );
    assert_eq!(capture.calls(), calls); // detached: nothing reaches the ledger
    host.attach_load(Some(Arc::new(capture.clone())));
    let paged = capture.read();
    assert_eq!(paged.capacity.expect("capacity").mode, Mode::Paged);
    assert_eq!(paged.pool.expect("pool").available, 4096);
    lane_host_load::pool_changed(
        &host,
        Pool {
            capacity: 4096,
            available: 1024,
            promised: 512,
            ..Pool::default()
        },
    );
    assert_eq!(capture.read().pool.expect("pool").available, 1024);
    host.attach_load(None);
}

/// Upstream: `lane_host_load_test.zig:382` "a request holding a lane lowers
/// the free lanes" (adapted to publication at the engine loop's boundary).
#[test]
fn a_request_holding_a_lane_lowers_the_free_lanes() {
    let (core, _fake) = core_for(false, 3);
    let host = LaneHost::new(core, Info { lanes: 2, ..Info::default() });
    let capture = Capture::default();
    host.set_capacity(Some(crate::lane_host_load::Source { mode: Mode::Window }));
    host.attach_load(Some(Arc::new(capture.clone())));
    let host = host.start();
    let prompt: &'static [u32] = Box::leak(vec![2u32, 7, 1, 8].into_boxed_slice());
    let held = Boxed::default();
    host.submit(
        1,
        Box::new(Request {
            prompt,
            max_tokens: 1 << 30,
            ..Request::default()
        }),
        Box::new(held.clone()),
    )
    .unwrap();
    let until = std::time::Instant::now() + std::time::Duration::from_secs(30);
    loop {
        host.publish_load();
        if capture.read().capacity.is_some_and(|c| c.lanes_free == 1) {
            break;
        }
        assert!(std::time::Instant::now() < until, "LaneNeverHeld");
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    host.cancel(1);
    assert_eq!(Reason::Cancelled, held.wait());
    host.publish_load();
    assert_eq!(capture.read().capacity.expect("capacity").lanes_free, 2);
    host.stop();
}

/// Upstream: `lane_wait_reason_test.zig` "a fresh host publishes every reason,
/// each at zero".
#[test]
fn a_fresh_host_publishes_every_wait_reason_each_at_zero() {
    let (core, _fake) = core_for(false, 3);
    let host = LaneHost::new(core, Info { lanes: 2, ..Info::default() });
    let capture = Capture::default();
    host.attach_load(Some(Arc::new(capture.clone())));
    let r = capture.read().requests.expect("requests group");
    assert_eq!(r.waiting_by_reason.len(), tensorfold_core::wait_reason::WAITS);
    assert!(r.waiting_by_reason.iter().all(|&n| n == 0));
    assert_eq!(r.waiting, 0);
    assert_eq!(r.failures.len(), tensorfold_core::wait_reason::FAILURES);
    assert_eq!(r.restore_fallbacks, 0);
    host.attach_load(None);
}

/// Upstream: `lane_wait_reason_test.zig` "the reasons sum to waiting through
/// an admission and a cancel while queued".
#[test]
fn the_reasons_sum_to_waiting_through_an_admission_and_a_cancel_while_queued() {
    let (core, _fake) = core_for(false, 3);
    let host = LaneHost::new(core, Info { lanes: 2, ..Info::default() });
    let capture = Capture::default();
    host.attach_load(Some(Arc::new(capture.clone())));
    let prompt: &'static [u32] = Box::leak(vec![2u32, 7, 1, 8].into_boxed_slice());
    let sinks: Vec<Boxed> = (0..2).map(|_| Boxed::default()).collect();
    for (i, sink) in sinks.iter().enumerate() {
        host.submit(
            (i + 1) as u64,
            Box::new(Request {
                prompt,
                max_tokens: 4,
                ..Request::default()
            }),
            Box::new(sink.clone()),
        )
        .unwrap();
    }
    let r = capture.read().requests.expect("requests group");
    assert_eq!(r.waiting, 2);
    assert_eq!(
        r.waiting_by_reason[tensorfold_core::wait_reason::Wait::EngineBusy as usize],
        2
    );
    assert_eq!(r.waiting_total(), 2);
    host.cancel(1);
    let host = host.start();
    assert_eq!(Reason::Cancelled, sinks[0].wait());
    assert_eq!(Reason::Length, sinks[1].wait());
    host.publish_load();
    let after = capture.read().requests.expect("requests group");
    assert_eq!(after.waiting, 0);
    assert_eq!(after.waiting_total(), 0);
    host.stop();
}
