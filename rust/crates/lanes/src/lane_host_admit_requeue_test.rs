//! A prompt requeued after memory exhaustion can be cancelled before it fills:
//! the fifth walk of `zig/src/core/lane_host_admit_test.zig` (lines 192-242),
//! whose other four walks are already mirrored in `lane_host_admit.rs`.
//!
//! Port of `lane_host_admit_test.zig:192  test "a prompt requeued after memory
//! exhaustion can be cancelled before it fills"`.
//!
//! Labelled adaptations: upstream's `Watch` chunk hook calls `engine.status` and
//! `engine.cancel(2)` inside the backend's prefill hook; the port's hook holds
//! no host handle (the host `Arc` does not exist until `start()`), so the fake
//! hook only yields between chunks (a 5 ms pause per chunk, keeping the short
//! prompt filling long enough to observe) and the test's main thread polls
//! `host.status` and calls `host.cancel(2)` under the same condition. `Box`
//! becomes an `Arc<Mutex<...>>` sink; the leaked fake is read after stop for
//! its live lane count, exactly as the sibling `lane_host_admit.rs` walks do.
//! No production `unsafe` is added; the sole `unsafe` is that test-only
//! post-stop read of the already-leaked `Fake`.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::backend::FixedClock;
use crate::config::{Config, Model};
use crate::fake::Fake;
use crate::lane_host::LaneHost;
use tensorfold_engine::{Engine as _, Event, EventSink, Id, Info, Reason, Request};

const SHORT_PROMPT: [u32; 8] = [3, 1, 4, 1, 5, 9, 2, 6];
const LONG_PROMPT: [u32; 64] = [7; 64];

#[derive(Clone, Default)]
struct Sink(Arc<Mutex<SinkInner>>);

#[derive(Default)]
struct SinkInner {
    tokens: usize,
    done: Option<Reason>,
}

impl Sink {
    fn state(&self) -> (usize, Option<Reason>) {
        let g = self.0.lock().unwrap_or_else(|e| e.into_inner());
        (g.tokens, g.done)
    }

    fn wait_for(&self, ms: usize) -> Option<Reason> {
        let until = Instant::now() + Duration::from_millis(ms as u64);
        loop {
            if let (_, Some(r)) = self.state() {
                return Some(r);
            }
            if Instant::now() >= until {
                return self.state().1;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}

impl EventSink for Sink {
    fn event(&mut self, _id: Id, e: Event<'_>) {
        let mut g = self.0.lock().unwrap_or_else(|e| e.into_inner());
        match e {
            Event::Tokens(t) => g.tokens += t.len(),
            Event::Finished(f) => g.done = Some(f.reason),
            _ => {}
        }
    }
}

/// Upstream: `lane_host_admit_test.zig:192  test "a prompt requeued after
/// memory exhaustion can be cancelled before it fills"`.
#[test]
fn a_prompt_requeued_after_memory_exhaustion_can_be_cancelled_before_it_fills() {
    let cfg: &'static Config = Box::leak(Box::new(
        Config::new(
            &Model {
                exact_width: 8,
                hidden_rows: true,
                ..Model::default()
            },
            8,
            7,
        )
        .expect("the test config"),
    ));
    let target: &'static mut Fake = Box::leak(Box::new(Fake::new()));
    target.memory_lanes = Some(1);
    target.prefill_chunks = 12;
    target.stepped();
    target.prefill_stream_hook = Some(Box::new(|_s, _filled| {
        std::thread::sleep(Duration::from_millis(5));
    }));
    let fake_ptr: *mut Fake = target;
    let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
    let core = crate::engine::Engine::init(cfg, target, clock);
    let host = LaneHost::new(
        core,
        Info {
            lanes: 2,
            ..Info::default()
        },
    )
    .start();

    let short = Sink::default();
    let long = Sink::default();
    let short_req = Request {
        prompt: &SHORT_PROMPT,
        max_tokens: 4,
        drafts: false,
        ..Request::default()
    };
    let long_req = Request {
        prompt: &LONG_PROMPT,
        max_tokens: 4,
        drafts: false,
        ..Request::default()
    };
    host.submit(1, Box::new(short_req), Box::new(short.clone()))
        .expect("short queued");
    host.submit(2, Box::new(long_req), Box::new(long.clone()))
        .expect("long queued");

    let mut saw_waiter = false;
    let until = Instant::now() + Duration::from_secs(2);
    while Instant::now() < until {
        let status = host.status(&mut []);
        if status.waiting == 1 && status.fill_prompt_tokens == Some(SHORT_PROMPT.len() as u32) {
            saw_waiter = true;
            host.cancel(2);
            break;
        }
        if short.state().1.is_some() {
            break;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    let short_reason = short.wait_for(2000);
    let long_reason = long.wait_for(2000);
    host.stop();

    assert_eq!(Some(Reason::Length), short_reason);
    assert_eq!(Some(Reason::Cancelled), long_reason);
    assert!(saw_waiter);
    assert_eq!(0, long.state().0);
    // Safety: the leaked fake is the core's backend; the host has stopped and
    // is no longer stepping the engine, so the lane map is quiescent.
    unsafe {
        assert_eq!(0, (*fake_ptr).lanes_count());
    }
}
