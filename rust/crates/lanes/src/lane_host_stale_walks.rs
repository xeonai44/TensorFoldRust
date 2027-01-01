//! A learner whose put-back the device lacks: replies refused, learn requests
//! taken, queued replies ended failed, replies back once it lands.
//!
//! Port of `zig/src/core/lane_host_stale_test.zig` (166 lines, two walks at
//! `:83` and `:118`). Labelled adaptations: upstream's `Learner` takes an
//! event sink and emits `done` itself; the port's `Learner::step` reports
//! `LearnerStep` and the host emits `Done`, so the walk reads a `LearnSink`
//! beside it. The leaked fake target is read through a raw pointer only after
//! the finished events (the engine thread is idle), as the sibling host walks
//! do; `Seen` becomes an `Arc<Mutex<...>>` sink. No production `unsafe` is
//! added.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::backend::FixedClock;
use crate::config::{Config, Model};
use crate::fake::Fake;
use crate::lane_host::LaneHost;
use tensorfold_engine::{
    Engine as _, Event, EventSink, Id, Info, LearnEvent, LearnRequest, LearnSink, Learner,
    LearnerStep, OwnedLesson, Reason, Request, STALE_MESSAGE, SubmitError,
};

/// A learner whose every step reports its shared `stale` flag, ending each
/// lesson at once; `hold` keeps a step waiting inside.
struct ProbeLearner {
    stale: Arc<AtomicBool>,
    hold: Arc<AtomicBool>,
    entered: Arc<AtomicBool>,
}

impl Learner for ProbeLearner {
    fn begin(&mut self, _lesson: &OwnedLesson) -> Result<(), String> {
        Ok(())
    }

    fn step(&mut self) -> LearnerStep {
        self.entered.store(true, Ordering::Release);
        while self.hold.load(Ordering::Acquire) {
            std::thread::sleep(Duration::from_millis(1));
        }
        LearnerStep {
            done: true,
            changed: false,
            stale: self.stale.load(Ordering::Acquire),
            report: None,
        }
    }

    fn abort(&mut self) {}
}

#[derive(Clone, Default)]
struct LearnBox {
    inner: Arc<Mutex<LearnInner>>,
}

#[derive(Default)]
struct LearnInner {
    done: bool,
}

impl LearnBox {
    fn wait(&self) {
        let until = Instant::now() + Duration::from_secs(5);
        loop {
            if self.inner.lock().unwrap_or_else(|e| e.into_inner()).done {
                return;
            }
            assert!(Instant::now() < until, "NeverSeen");
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}

impl LearnSink for LearnBox {
    fn event(&mut self, e: LearnEvent<'_>) {
        if matches!(e, LearnEvent::Done { .. }) {
            self.inner.lock().unwrap_or_else(|e| e.into_inner()).done = true;
        }
    }
}

#[derive(Clone, Default)]
struct Seen {
    inner: Arc<Mutex<SeenInner>>,
}

#[derive(Default)]
struct SeenInner {
    reason: Option<Reason>,
    said: String,
}

impl Seen {
    fn wait(&self) -> Reason {
        let until = Instant::now() + Duration::from_secs(5);
        loop {
            if let Some(r) = self.inner.lock().unwrap_or_else(|e| e.into_inner()).reason {
                return r;
            }
            assert!(Instant::now() < until, "NeverSeen");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    fn said(&self) -> String {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .said
            .clone()
    }

    fn finished(&self) -> Option<Reason> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).reason
    }
}

impl EventSink for Seen {
    fn event(&mut self, _id: Id, e: Event<'_>) {
        if let Event::Finished(f) = e {
            let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            g.said = f.message;
            g.reason = Some(f.reason);
        }
    }
}

fn wait_stale(host: &LaneHost, want: bool) {
    let until = Instant::now() + Duration::from_secs(5);
    loop {
        if host.stale.load(Ordering::Acquire) == want {
            return;
        }
        assert!(Instant::now() < until, "StaleFlagNeverChanged");
        std::thread::sleep(Duration::from_millis(1));
    }
}

fn cfg() -> &'static Config {
    let model = Model {
        exact_width: 8,
        gpu_tokens: true,
        hidden_rows: true,
        ..Model::default()
    };
    Box::leak(Box::new(
        Config::new(&model, 8, 7).expect("the test config"),
    ))
}

const PROMPT: [u32; 5] = [3, 1, 4, 1, 5];

fn request() -> Request<'static> {
    Request {
        prompt: &PROMPT,
        max_tokens: 8,
        ..Request::default()
    }
}

/// Upstream: `lane_host_stale_test.zig:83  test "a learner whose put-back the
/// device lacks refuses replies, takes learn requests, and clears once it
/// lands"`.
#[test]
fn a_learner_whose_put_back_the_device_lacks_refuses_replies_takes_learn_requests_and_clears_once_it_lands()
 {
    let target: &'static mut Fake = Box::leak(Box::new(Fake::new()));
    let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
    let core = crate::engine::Engine::init(cfg(), target, clock);
    let stale = Arc::new(AtomicBool::new(true));
    let hold = Arc::new(AtomicBool::new(false));
    let entered = Arc::new(AtomicBool::new(false));
    let host = LaneHost::new(
        core,
        Info {
            lanes: 2,
            ..Info::default()
        },
    )
    .with_learner(Box::new(ProbeLearner {
        stale: Arc::clone(&stale),
        hold: Arc::clone(&hold),
        entered: Arc::clone(&entered),
    }))
    .start();

    let learn = LearnRequest::default();
    let first = LearnBox::default();
    let mut first_sink = first.clone();
    host.learn(&learn, &mut first_sink)
        .expect("the lesson queued");
    first.wait();
    wait_stale(&host, true);

    let refused = Seen::default();
    let got = host.submit(1, Box::new(request()), Box::new(refused.clone()));
    assert_eq!(got, Err(SubmitError::Stale));

    // a learn request still goes in, so the learner can try the put-back
    // again; once it lands, replies are taken
    stale.store(false, Ordering::Release);
    let second = LearnBox::default();
    let mut second_sink = second.clone();
    host.learn(&learn, &mut second_sink)
        .expect("the lesson queued");
    second.wait();
    wait_stale(&host, false);

    let served = Seen::default();
    host.submit(2, Box::new(request()), Box::new(served.clone()))
        .expect("the reply queued");
    assert_eq!(served.wait(), Reason::Length);
    assert_eq!(refused.finished(), None);
    host.stop();
}

/// Upstream: `lane_host_stale_test.zig:118  test "a reply queued while a
/// learner's step runs ends failed once the step says stale, never admitted; a
/// heal serves the next"`.
#[test]
fn a_reply_queued_while_a_learner_s_step_runs_ends_failed_once_the_step_says_stale_and_a_heal_serves_the_next()
 {
    let target: &'static mut Fake = Box::leak(Box::new(Fake::new()));
    let tptr: *mut Fake = target;
    let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
    let core = crate::engine::Engine::init(cfg(), target, clock);
    let stale = Arc::new(AtomicBool::new(true));
    let hold = Arc::new(AtomicBool::new(true));
    let entered = Arc::new(AtomicBool::new(false));
    let host = LaneHost::new(
        core,
        Info {
            lanes: 2,
            ..Info::default()
        },
    )
    .with_learner(Box::new(ProbeLearner {
        stale: Arc::clone(&stale),
        hold: Arc::clone(&hold),
        entered: Arc::clone(&entered),
    }))
    .start();
    // runs before `host.stop`, which joins the engine thread: a failure or
    // timeout while it is held must not hang that join
    let learn = LearnRequest::default();
    let first = LearnBox::default();
    let mut first_sink = first.clone();
    host.learn(&learn, &mut first_sink)
        .expect("the lesson queued");
    // the step is under way and waits: the device is not yet known stale, so
    // a reply is taken and queued
    let until = Instant::now() + Duration::from_secs(5);
    while !entered.load(Ordering::Acquire) {
        assert!(Instant::now() < until, "NeverEntered");
        std::thread::sleep(Duration::from_millis(1));
    }
    let queued = Seen::default();
    host.submit(1, Box::new(request()), Box::new(queued.clone()))
        .expect("the reply queued before stale");
    hold.store(false, Ordering::Release);
    first.wait();
    // the step said stale: the queued reply ends failed with the put-back's
    // words, and the backend never saw it
    assert_eq!(queued.wait(), Reason::Failed);
    assert_eq!(queued.said(), STALE_MESSAGE);
    // SAFETY: the queued reply ended and the learner's step is done; no other
    // work is queued, so the engine thread makes no backend call while the
    // leaked fake's counters are read.
    let (prefill_count, rounds, lane_count) = unsafe {
        (
            (*tptr).prefill_count,
            (*tptr).rounds(),
            (*tptr).lanes_count(),
        )
    };
    assert_eq!(prefill_count, 0);
    assert_eq!(rounds, 0);
    assert_eq!(lane_count, 0);
    wait_stale(&host, true);

    // the queue is empty, so the learn request that heals is not held behind
    // it; then a reply is served
    stale.store(false, Ordering::Release);
    let second = LearnBox::default();
    let mut second_sink = second.clone();
    host.learn(&learn, &mut second_sink)
        .expect("the lesson queued");
    second.wait();
    wait_stale(&host, false);
    let served = Seen::default();
    host.submit(2, Box::new(request()), Box::new(served.clone()))
        .expect("the reply queued");
    assert_eq!(served.wait(), Reason::Length);
    // SAFETY: the reply's finished event has fired and the host is idle; the
    // counter is only read, not raced with a backend call.
    let prefill_after = unsafe { (*tptr).prefill_count };
    assert!(prefill_after > 0);
    host.stop();
}
