//! Status reads stay lifetime-safe: a finishing job has left the host's lists
//! before its event fires, and the fill marker pins one fill.
//!
//! Port of `zig/src/core/lane_host_status_test.zig` (402 lines, 6 tests at
//! `:15`, `:72`, `:134`, `:190`, `:282`, `:337`). Labelled adaptations: status
//! hooks hold a `Weak<LaneHost>` upgraded inside the fake's stream-aware
//! prefill hook (upstream keeps a raw ctx); the Rust `Status` contract's fill
//! fields are otherwise identical. The fake's `prefill_hook` chunk-only and
//! `prefill_stream_hook` (stream, chunk) pair replace upstream's ctx/stream
//! hook.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

use crate::backend::FixedClock;
use crate::config::{Config, Model};
use crate::fake::Fake;
use crate::lane_host::LaneHost;
use crate::stream::Stream;
use tensorfold_engine::{
    Engine as _, Event, EventSink, Id, Info, Reason, Request,
};

static SHORT_PROMPT: [u32; 8] = [3, 1, 4, 1, 5, 9, 2, 6];

fn cfg() -> &'static Config {
    let model = Model {
        exact_width: 8,
        gpu_tokens: true,
        hidden_rows: true,
        ..Model::default()
    };
    Box::leak(Box::new(Config::new(&model, 8, 7).expect("the test config")))
}

fn core(setup: impl FnOnce(&mut Fake)) -> crate::engine::Engine<'static> {
    let target: &'static mut Fake = Box::leak(Box::new(Fake::new()));
    setup(target);
    let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
    crate::engine::Engine::init(cfg(), target, clock)
}

#[derive(Clone, Default)]
struct BoxSink {
    inner: Arc<Mutex<BoxInner>>,
}

#[derive(Default)]
struct BoxInner {
    tokens: Vec<u32>,
    done: Option<Reason>,
    finished_count: usize,
}

impl BoxSink {
    fn wait(&self) -> Reason {
        let until = Instant::now() + Duration::from_secs(30);
        loop {
            if let Some(r) = self.inner.lock().unwrap().done {
                return r;
            }
            assert!(Instant::now() < until, "ReplyNeverFinished");
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}

impl EventSink for BoxSink {
    fn event(&mut self, _id: Id, e: Event<'_>) {
        let mut g = self.inner.lock().unwrap();
        match e {
            Event::Tokens(t) => g.tokens.extend_from_slice(t),
            Event::Finished(f) => {
                g.done = Some(f.reason);
                g.finished_count += 1;
            }
            _ => {}
        }
    }
}

/// A sink that polls status at its finished event (the racing poll).
#[derive(Clone)]
struct Watch {
    engine: Weak<LaneHost>,
    inner: Arc<Mutex<WatchInner>>,
}

#[derive(Default)]
struct WatchInner {
    done: Option<Reason>,
    running_at_finish: u32,
    fill_at_finish: bool,
}

impl Watch {
    fn new(engine: Weak<LaneHost>) -> Watch {
        Watch {
            engine,
            inner: Arc::new(Mutex::new(WatchInner::default())),
        }
    }
    fn wait(&self) -> Reason {
        let until = Instant::now() + Duration::from_secs(30);
        loop {
            if let Some(r) = self.inner.lock().unwrap().done {
                return r;
            }
            assert!(Instant::now() < until, "ReplyNeverFinished");
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}

impl EventSink for Watch {
    fn event(&mut self, _id: Id, e: Event<'_>) {
        let mut g = self.inner.lock().unwrap();
        if let Event::Finished(f) = e {
            if let Some(engine) = self.engine.upgrade() {
                let status = engine.status(&mut []);
                g.running_at_finish = status.running;
                g.fill_at_finish = status.fill_tokens_left.is_some();
            }
            g.done = Some(f.reason);
        }
    }
}

/// Upstream: `lane_host_status_test.zig:15  test "status at a request's
/// finished event no longer counts the job that just ended"`.
#[test]
fn status_at_a_requests_finished_event_no_longer_counts_the_job_that_just_ended() {
    let core = core(|f| {
        f.prefill_chunks = 2;
        f.stepped();
    });
    let host = LaneHost::new(
        core,
        Info {
            lanes: 2,
            ..Info::default()
        },
    )
    .start();
    let watch = Watch::new(Arc::downgrade(&host));
    host.submit(
        1,
        Box::new(Request {
            prompt: &SHORT_PROMPT,
            max_tokens: 4,
            ..Request::default()
        }),
        Box::new(watch.clone()),
    )
    .expect("the queue");
    assert_eq!(Reason::Length, watch.wait());
    {
        let g = watch.inner.lock().unwrap();
        assert_eq!(0, g.running_at_finish); // it left admitted before the event
        assert!(!g.fill_at_finish); // and its fill progress with it
    }
    let status = host.status(&mut []);
    assert_eq!(0, status.running); // the host is idle: nothing is listed
    host.stop();
}

/// Upstream: `lane_host_status_test.zig:72  test "status at one request's
/// finished event still counts the other request running"`.
#[test]
fn status_at_one_requests_finished_event_still_counts_the_other_request_running() {
    let core = core(|f| {
        f.prefill_chunks = 2;
        f.stepped();
    });
    let host = LaneHost::new(
        core,
        Info {
            lanes: 2,
            ..Info::default()
        },
    )
    .start();
    let first = Watch::new(Arc::downgrade(&host));
    let second = Watch::new(Arc::downgrade(&host));
    host.submit(
        1,
        Box::new(Request {
            prompt: &SHORT_PROMPT,
            max_tokens: 100000,
            ..Request::default()
        }),
        Box::new(second.clone()),
    )
    .expect("the queue");
    host.submit(
        2,
        Box::new(Request {
            prompt: &SHORT_PROMPT,
            max_tokens: 1,
            ..Request::default()
        }),
        Box::new(first.clone()),
    )
    .expect("the queue");
    assert_eq!(Reason::Length, first.wait());
    {
        let g = first.inner.lock().unwrap();
        assert_eq!(1, g.running_at_finish); // only the long one
        assert!(!g.fill_at_finish); // the long one decodes: it fills nothing
    }
    let status = host.status(&mut []);
    assert_eq!(1, status.running);
    host.cancel(1);
    assert_eq!(Reason::Cancelled, second.wait());
    host.stop();
}

/// Upstream: `lane_host_status_test.zig:134  test "status polls through a
/// cancellation, a failed admission and a requeue stay sane"`.
#[test]
fn status_polls_through_a_cancellation_a_failed_admission_and_a_requeue_stay_sane() {
    let core = core(|f| {
        f.memory_lanes = Some(1);
    });
    let host = LaneHost::new(
        core,
        Info {
            lanes: 2,
            ..Info::default()
        },
    )
    .start();
    let poller_host = Arc::clone(&host);
    let stop = Arc::new(AtomicBool::new(false));
    let failed = Arc::new(AtomicBool::new(false));
    let stop_thread = Arc::clone(&stop);
    let failed_thread = Arc::clone(&failed);
    let thread = std::thread::spawn(move || {
        while !stop_thread.load(Ordering::Acquire) {
            let status = poller_host.status(&mut []);
            if status.running > 2 {
                failed_thread.store(true, Ordering::Release); // only two lanes exist
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    });
    let a = BoxSink::default();
    let b = BoxSink::default();
    host.submit(
        1,
        Box::new(Request {
            prompt: &SHORT_PROMPT,
            max_tokens: 100000,
            ..Request::default()
        }),
        Box::new(a.clone()),
    )
    .expect("the queue");
    host.submit(
        2,
        Box::new(Request {
            prompt: &SHORT_PROMPT,
            max_tokens: 4,
            ..Request::default()
        }),
        Box::new(b.clone()),
    )
    .expect("the queue"); // no memory for a second lane: it waits
    std::thread::sleep(Duration::from_millis(20));
    host.cancel(1);
    assert_eq!(Reason::Cancelled, a.wait());
    assert_eq!(Reason::Length, b.wait()); // admitted once the lane freed, then ran to its end
    stop.store(true, Ordering::Release);
    thread.join().expect("the poller joins");
    assert!(!failed.load(Ordering::Acquire));
    let status = host.status(&mut []);
    assert_eq!(0, status.running);
    assert!(status.fill_prompt_tokens.is_none() && status.fill_tokens_left.is_none());
    host.stop();
}

struct Seen {
    engine: Weak<LaneHost>,
    first: Mutex<Option<u64>>,
    runs: Mutex<Vec<u64>>,
    later: AtomicBool,
    later_runs: Mutex<Vec<u64>>,
    done: Arc<AtomicBool>,
}

impl Seen {
    fn new(engine: Weak<LaneHost>, done: Arc<AtomicBool>) -> Seen {
        Seen {
            engine,
            first: Mutex::new(None),
            runs: Mutex::new(Vec::new()),
            later: AtomicBool::new(false),
            later_runs: Mutex::new(Vec::new()),
            done,
        }
    }
    fn hook(seen: &Seen, s: *mut Stream<'_>, _filled: usize) {
        // Safety: the hook receives the engine's live stream.
        let status = match seen.engine.upgrade() {
            Some(e) => e.status(&mut []),
            None => return,
        };
        // reference s so the signature matches upstream's stream hook
        let _ = s;
        if status.fill_prompt_tokens.is_none() {
            return;
        }
        if seen.later.load(Ordering::Acquire) {
            seen.later_runs.lock().unwrap().push(status.fill_run);
        } else {
            let mut first = seen.first.lock().unwrap();
            if first.is_none() {
                *first = Some(status.fill_run);
            }
            drop(first);
            seen.runs.lock().unwrap().push(status.fill_run);
        }
    }
}

#[derive(Clone, Default)]
struct DoneSink(Arc<AtomicBool>);

impl EventSink for DoneSink {
    fn event(&mut self, _id: Id, e: Event<'_>) {
        if matches!(e, Event::Finished(_)) {
            self.0.store(true, Ordering::Release);
        }
    }
}

/// Upstream: `lane_host_status_test.zig:190  test "fill_run is stable within
/// one prompt's fill and changes for the next"`.
#[test]
fn fill_run_is_stable_within_one_prompts_fill_and_changes_for_the_next() {
    let host_slot: Arc<Mutex<Option<Weak<LaneHost>>>> = Arc::new(Mutex::new(None));
    let done = Arc::new(AtomicBool::new(false));
    let seen_slot: Arc<Mutex<Option<Arc<Seen>>>> = Arc::new(Mutex::new(None));
    let slot = Arc::clone(&host_slot);
    let seen_for_hook = Arc::clone(&seen_slot);
    let done_hook = Arc::clone(&done);
    let core = core(move |f| {
        f.prefill_chunks = 3;
        f.stepped();
        let seen_holder = Arc::clone(&seen_for_hook);
        f.prefill_stream_hook = Some(Box::new(move |s, filled| {
            if let Some(seen) = seen_holder.lock().unwrap().clone() {
                Seen::hook(&seen, s, filled);
            }
        }));
        let _ = (&slot, &done_hook);
    });
    let host = LaneHost::new(
        core,
        Info {
            lanes: 1,
            ..Info::default()
        },
    )
    .start();
    *host_slot.lock().unwrap() = Some(Arc::downgrade(&host));
    let seen = Arc::new(Seen::new(Arc::downgrade(&host), Arc::clone(&done)));
    *seen_slot.lock().unwrap() = Some(Arc::clone(&seen));
    host.submit(
        1,
        Box::new(Request {
            prompt: &SHORT_PROMPT,
            max_tokens: 4,
            ..Request::default()
        }),
        Box::new(DoneSink(Arc::clone(&done))),
    )
    .expect("the queue");
    let until = Instant::now() + Duration::from_secs(30);
    while !seen.done.load(Ordering::Acquire) {
        assert!(Instant::now() < until, "ReplyNeverFinished");
        std::thread::sleep(Duration::from_millis(1));
    }
    let first = seen.first.lock().unwrap().expect("sampled a marker");
    {
        let runs = seen.runs.lock().unwrap();
        assert!(runs.len() >= 2); // the pass sampled the marker at least twice
        for run in runs.iter() {
            assert_eq!(first, *run); // one fill, one marker
        }
    }
    seen.later.store(true, Ordering::Release); // the hook's next samples belong to the second fill
    let gone = BoxSink::default();
    host.submit(
        2,
        Box::new(Request {
            prompt: &SHORT_PROMPT,
            max_tokens: 4,
            ..Request::default()
        }),
        Box::new(gone.clone()),
    )
    .expect("the queue");
    assert_eq!(Reason::Length, gone.wait());
    {
        let later = seen.later_runs.lock().unwrap();
        assert!(!later.is_empty()); // the next fill was sampled as well
        assert_ne!(later[0], first); // its marker really does differ
        for run in later.iter() {
            assert_eq!(later[0], *run);
        }
    }
    let status = host.status(&mut []); // idle again
    assert_eq!(0, status.fill_run);
    host.stop();
}

struct CollideSeen {
    engine: Weak<LaneHost>,
    second: AtomicBool,
    first_runs: Mutex<Vec<u64>>,
    second_runs: Mutex<Vec<u64>>,
}

/// Upstream: `lane_host_status_test.zig:282  test "fill_run separates two
/// equal-length fills whose id and sequence XOR alike"`.
#[test]
fn fill_run_separates_two_equal_length_fills_whose_id_and_sequence_xor_alike() {
    let host_slot: Arc<Mutex<Option<Weak<LaneHost>>>> = Arc::new(Mutex::new(None));
    let seen_slot: Arc<Mutex<Option<Arc<CollideSeen>>>> = Arc::new(Mutex::new(None));
    let seen_for_hook = Arc::clone(&seen_slot);
    let slot_for_core = Arc::clone(&host_slot);
    let core = core(move |f| {
        f.prefill_chunks = 3;
        f.stepped();
        let seen_holder = Arc::clone(&seen_for_hook);
        f.prefill_stream_hook = Some(Box::new(move |s, _filled| {
            let Some(seen) = seen_holder.lock().unwrap().clone() else {
                return;
            };
            let _ = s;
            let status = match seen.engine.upgrade() {
                Some(e) => e.status(&mut []),
                None => return,
            };
            if status.fill_prompt_tokens.is_none() {
                return;
            }
            if seen.second.load(Ordering::Acquire) {
                seen.second_runs.lock().unwrap().push(status.fill_run);
            } else {
                seen.first_runs.lock().unwrap().push(status.fill_run);
            }
        }));
        let _ = &slot_for_core;
    });
    let host = LaneHost::new(
        core,
        Info {
            lanes: 1,
            ..Info::default()
        },
    )
    .start();
    *host_slot.lock().unwrap() = Some(Arc::downgrade(&host));
    let seen = Arc::new(CollideSeen {
        engine: Arc::downgrade(&host),
        second: AtomicBool::new(false),
        first_runs: Mutex::new(Vec::new()),
        second_runs: Mutex::new(Vec::new()),
    });
    *seen_slot.lock().unwrap() = Some(Arc::clone(&seen));
    // both prompts the same length: only id and sequence differ
    let a = BoxSink::default();
    host.submit(
        2,
        Box::new(Request {
            prompt: &SHORT_PROMPT,
            max_tokens: 4,
            ..Request::default()
        }),
        Box::new(a.clone()),
    )
    .expect("the queue"); // id 2, admission 0
    assert_eq!(Reason::Length, a.wait());
    seen.second.store(true, Ordering::Release);
    let b = BoxSink::default();
    host.submit(
        3,
        Box::new(Request {
            prompt: &SHORT_PROMPT,
            max_tokens: 4,
            ..Request::default()
        }),
        Box::new(b.clone()),
    )
    .expect("the queue"); // id 3, admission 1
    assert_eq!(Reason::Length, b.wait());
    {
        let first = seen.first_runs.lock().unwrap();
        let second = seen.second_runs.lock().unwrap();
        assert!(!first.is_empty());
        assert!(!second.is_empty()); // the second fill was sampled too
        for run in second.iter() {
            assert_ne!(*run, first[0]); // not the old collision
        }
    }
    let status = host.status(&mut []); // idle again
    assert_eq!(0, status.fill_run);
    host.stop();
}

struct ReplaceSeen {
    engine: Weak<LaneHost>,
    a_runs: Mutex<Vec<u64>>,
    b_runs: Mutex<Vec<u64>>,
}

/// Upstream: `lane_host_status_test.zig:337  test "fill_run changes when a
/// cancelled fill is replaced by the queued request"`.
#[test]
fn fill_run_changes_when_a_cancelled_fill_is_replaced_by_the_queued_request() {
    let seen_slot: Arc<Mutex<Option<Arc<ReplaceSeen>>>> = Arc::new(Mutex::new(None));
    let seen_for_hook = Arc::clone(&seen_slot);
    let core = core(move |f| {
        f.prefill_chunks = 4;
        f.memory_lanes = Some(1);
        f.stepped();
        let seen_holder = Arc::clone(&seen_for_hook);
        f.prefill_stream_hook = Some(Box::new(move |_s, _filled| {
            let Some(seen) = seen_holder.lock().unwrap().clone() else {
                return;
            };
            let status = match seen.engine.upgrade() {
                Some(e) => e.status(&mut []),
                None => return,
            };
            let Some(total) = status.fill_prompt_tokens else {
                return;
            };
            if total == 12 {
                seen.b_runs.lock().unwrap().push(status.fill_run);
            } else {
                seen.a_runs.lock().unwrap().push(status.fill_run);
            }
        }));
    });
    let host = LaneHost::new(
        core,
        Info {
            lanes: 2,
            ..Info::default()
        },
    )
    .start();
    let seen = Arc::new(ReplaceSeen {
        engine: Arc::downgrade(&host),
        a_runs: Mutex::new(Vec::new()),
        b_runs: Mutex::new(Vec::new()),
    });
    *seen_slot.lock().unwrap() = Some(Arc::clone(&seen));
    let long_prompt: &'static [u32] = &SHORT_PROMPT;
    let longer_prompt: &'static [u32] =
        Box::leak(vec![3u32, 1, 4, 1, 5, 9, 2, 6, 2, 5, 3, 8].into_boxed_slice());
    let a = BoxSink::default();
    host.submit(
        1,
        Box::new(Request {
            prompt: long_prompt,
            max_tokens: 100000,
            ..Request::default()
        }),
        Box::new(a.clone()),
    )
    .expect("the queue");
    // A is filling
    let until = Instant::now() + Duration::from_secs(30);
    while seen.a_runs.lock().unwrap().is_empty() {
        assert!(Instant::now() < until, "FillNeverStarted");
        std::thread::sleep(Duration::from_millis(1));
    }
    host.cancel(1); // a poll may never see idle: B takes the lane straight after
    assert_eq!(Reason::Cancelled, a.wait());
    let b = BoxSink::default();
    host.submit(
        2,
        Box::new(Request {
            prompt: longer_prompt,
            max_tokens: 100000,
            ..Request::default()
        }),
        Box::new(b.clone()),
    )
    .expect("the queue"); // admitted once the lane freed
    let until = Instant::now() + Duration::from_secs(20);
    while seen.b_runs.lock().unwrap().is_empty() {
        assert!(Instant::now() < until, "ReplacementFillNeverSampled");
        std::thread::sleep(Duration::from_millis(1));
    }
    host.cancel(2);
    assert_eq!(Reason::Cancelled, b.wait());
    {
        let a_runs = seen.a_runs.lock().unwrap();
        let b_runs = seen.b_runs.lock().unwrap();
        assert!(!b_runs.is_empty()); // the replacement fill was sampled
        // a new marker without an idle poll
        for run in b_runs.iter() {
            assert_ne!(*run, a_runs[0]);
        }
    }
    let status = host.status(&mut []); // both gone: idle, no fill counters at all
    assert!(status.fill_prompt_tokens.is_none() && status.fill_tokens_left.is_none());
    assert_eq!(0, status.fill_run);
    host.stop();
}
