//! Streams a release ends: the live list sweeps them in that step, and a
//! discard reaps a peer its release ended.
//!
//! Port of `zig/src/core/lanes/engine_sweep_test.zig` (95 lines): walks
//! `:22` and `:45` are mirrored; `:64` ("discard reaps a peer even when trace
//! allocations fail") is an allocator-failure walk and is excluded per the
//! port's host-suite policy (no FailingAllocator equivalent; the cleanup is
//! still unconditional in `Engine::discard`, which ignores the sweep error).
//! Labelled adaptations: `release_hook` takes no context/stream in the port,
//! so the test captures the waiting stream's address as `usize` and casts it
//! back inside the hook; the fake target is shared through
//! `harness::SharedBackend` (`Rc<RefCell<Fake>>`) and `model()`/`P1`/`P2`
//! are local copies of `engine_test.zig`'s.

mod harness;

use std::cell::RefCell;
use std::rc::Rc;

use harness::SharedBackend;
use tensorfold_lanes::backend::FixedClock;
use tensorfold_lanes::config::{Config, Cost, Model};
use tensorfold_lanes::engine::Engine;
use tensorfold_lanes::fake::Fake;
use tensorfold_lanes::stream::{Reason, Spec, Stream};

const P1: [u32; 11] = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5];
const P2: [u32; 13] = [2, 7, 1, 8, 2, 8, 1, 8, 2, 8, 4, 5, 9];

fn model() -> Config {
    let costs: Vec<Cost> = (1..=16)
        .map(|w| Cost {
            width: w,
            ms: 5.0 + 0.8 * f64::from(w),
        })
        .collect();
    Config::new(
        &Model {
            exact_width: 16,
            gpu_tokens: true,
            mtp: true,
            speculate: true,
            speculate_early: false,
            drafts: 4,
            window_costs: &costs,
            mtp_step_ms: 0.5,
            hidden_rows: true,
            batch_rows: 32,
            max_streams: 8,
            draft_streams: true,
            ..Model::default()
        },
        16,
        15,
    )
    .unwrap()
}

/// A release ends a paused peer whose migration fails: the hook has no
/// released-stream argument in the port, so the waiting stream is ended while
/// it is unfinished (engine_sweep_test.zig:11 endWaiting).
fn end_waiting(waiting: usize) -> impl FnMut() + Send + 'static {
    move || {
        // SAFETY: the waiting stream is boxed and alive for the test's whole
        // run; the hook only touches finished/paused/reason.
        let w = unsafe { &mut *(waiting as *mut Stream<'static>) };
        if w.finished {
            return;
        }
        w.paused = false;
        w.finished = true;
        w.reason = Reason::Error;
    }
}

/// Upstream: `engine_sweep_test.zig:22  test "a stream another's release ends
/// leaves the live list in that step, before its job can be freed"`.
#[test]
fn a_stream_anothers_release_ends_leaves_the_live_list_in_that_step() {
    let cfg = model();
    let target = Rc::new(RefCell::new(Fake::new()));
    let mut backend = SharedBackend(Rc::clone(&target));
    let mut clock = FixedClock::default();
    let mut engine = Engine::init(&cfg, &mut backend, &mut clock);
    let mut waiting = Box::new(Stream::init(Spec {
        id: "waiting",
        eos: &[96],
        drafts: false,
        ..Spec::new("waiting", &P2, 40)
    }));
    let mut short = Box::new(Stream::init(Spec {
        id: "short",
        eos: &[96],
        drafts: false,
        ..Spec::new("short", &P1, 3)
    }));
    let wait_ptr = &mut *waiting as *mut Stream<'_>;
    // SAFETY: the boxed stream is live and unmoved until the engine releases it.
    unsafe { engine.add_stream(wait_ptr) }.unwrap();
    waiting.paused = true;
    target.borrow_mut().release_hook = Some(Box::new(end_waiting(wait_ptr as usize)));
    let short_ptr = &mut *short as *mut Stream<'_>;
    // SAFETY: as above.
    unsafe { engine.add_stream(short_ptr) }.unwrap();
    assert!(!short.finished); // its reply ends in a step, released by that step's sweep
    let mut steps: usize = 0;
    while !short.finished && steps < 8 {
        engine.step().unwrap();
        steps += 1;
    }
    assert!(short.finished);
    assert!(waiting.finished && waiting.reason == Reason::Error);
    assert_eq!(engine.live.len(), 0);
}

/// Upstream: `engine_sweep_test.zig:45  test "a discard whose release ends
/// another stream leaves neither in the live list"`.
#[test]
fn a_discard_whose_release_ends_another_stream_leaves_neither_in_the_live_list() {
    let cfg = model();
    let target = Rc::new(RefCell::new(Fake::new()));
    let mut backend = SharedBackend(Rc::clone(&target));
    let mut clock = FixedClock::default();
    let mut engine = Engine::init(&cfg, &mut backend, &mut clock);
    let mut waiting = Box::new(Stream::init(Spec {
        id: "waiting",
        eos: &[96],
        drafts: false,
        ..Spec::new("waiting", &P2, 40)
    }));
    let mut other = Box::new(Stream::init(Spec {
        id: "other",
        eos: &[96],
        drafts: false,
        ..Spec::new("other", &P1, 40)
    }));
    let wait_ptr = &mut *waiting as *mut Stream<'_>;
    let other_ptr = &mut *other as *mut Stream<'_>;
    // SAFETY: the boxed streams are live and unmoved until released.
    unsafe {
        engine.add_stream(wait_ptr).unwrap();
        engine.add_stream(other_ptr).unwrap();
    }
    engine.step().unwrap();
    waiting.paused = true;
    target.borrow_mut().release_hook = Some(Box::new(end_waiting(wait_ptr as usize)));
    // SAFETY: `other` is a stream this engine adopted.
    unsafe { engine.discard(other_ptr) };
    assert!(waiting.finished && waiting.reason == Reason::Error);
    assert_eq!(engine.live.len(), 0);
}
