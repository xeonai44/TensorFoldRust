//! The lane host's halt: a stop's drain deadline ends the rounds at a boundary,
//! what is left fails with the reason.
//!
//! Port of `zig/src/core/lane_halt_test.zig`: the walk that fits the port's
//! fake backend (`halt fails a request still filling its prompt...`). The two
//! planner walks (`halt (a stop's drain deadline)...` and `halt fails submit3
//! while the planner is parked`) need the unported family round planner
//! (`host.rounds` / `Rounds` vtable) and are reported skipped.

use super::*;
use crate::backend::FixedClock;
use crate::config::{Config, Model};
use crate::fake::Fake;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tensorfold_engine::Request as ApiRequest;

#[derive(Clone, Default)]
struct BoxSink {
    inner: Arc<Mutex<BoxInner>>,
}

#[derive(Default)]
struct BoxInner {
    tokens: Vec<u32>,
    done: Option<Reason>,
    message: String,
}

impl BoxSink {
    fn count(&self) -> usize {
        self.inner.lock().unwrap().tokens.len()
    }
    fn done(&self) -> Option<Reason> {
        self.inner.lock().unwrap().done
    }
    fn message(&self) -> String {
        self.inner.lock().unwrap().message.clone()
    }
}

impl EventSink for BoxSink {
    fn event(&mut self, _id: Id, e: Event<'_>) {
        let mut g = self.inner.lock().unwrap();
        match e {
            Event::Tokens(t) => g.tokens.extend_from_slice(t),
            Event::Finished(f) => {
                g.done = Some(f.reason);
                g.message = f.message;
            }
            _ => {}
        }
    }
}

fn core_with_stepped(
    prefill_chunks: usize,
) -> (crate::engine::Engine<'static>, *mut Fake) {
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
    let core = crate::engine::Engine::init(cfg, fake.stepped(), clock);
    (core, fake_ptr)
}

/// Upstream: `lane_halt_test.zig:193  test "halt fails a request still filling
/// its prompt with the reason and frees its lane; a decoding one fails too"`.
#[test]
fn lane_halt_fails_a_request_still_filling_its_prompt_with_the_reason_and_frees_its_lane_and_a_decoding_one_fails_too() {
    let (core, fake) = core_with_stepped(2);
    let host = LaneHost::new(
        core,
        Info {
            lanes: 2,
            ..Info::default()
        },
    )
    .start();
    let chunks = Arc::new(AtomicUsize::new(0));
    let p1: &'static [u32] = Box::leak(vec![3u32, 1, 4, 1, 5, 9, 2, 6].into_boxed_slice());
    let p2: &'static [u32] = Box::leak(vec![2u32, 7, 1, 8, 2, 8].into_boxed_slice());
    let boxes = [BoxSink::default(), BoxSink::default(), BoxSink::default()];
    // 1: decoding (no end of its own), 2: filling a prompt that never ends,
    // 3: queued behind both lanes
    let r1 = Box::new(ApiRequest {
        prompt: p1,
        max_tokens: 1 << 30,
        ..ApiRequest::default()
    });
    let r2 = Box::new(ApiRequest {
        prompt: p2,
        max_tokens: 8,
        ..ApiRequest::default()
    });
    let r3 = Box::new(ApiRequest {
        prompt: p2,
        max_tokens: 8,
        ..ApiRequest::default()
    });
    host.submit(1, r1, Box::new(boxes[0].clone()))
        .expect("the queue");
    let until = Instant::now() + Duration::from_secs(30);
    while boxes[0].count() < 4 {
        assert!(Instant::now() < until, "ReplyNeverStarted");
        std::thread::sleep(Duration::from_millis(1));
    }
    // nothing fills now: the next pass takes chunks until the halt
    // SAFETY: the leaked fake is the core's own backend; the test touches only
    // `prefill_chunks` and `prefill_hook`, which the decoding round's verify
    // never reads (upstream's test mutates the same fake fields).
    let f = unsafe { &mut *fake };
    f.prefill_chunks = usize::MAX;
    let n = Arc::clone(&chunks);
    f.prefill_hook = Some(Box::new(move |_chunk| {
        n.fetch_add(1, Ordering::SeqCst);
    }));
    host.submit(2, r2, Box::new(boxes[1].clone()))
        .expect("the queue");
    host.submit(3, r3, Box::new(boxes[2].clone()))
        .expect("the queue");
    let until = Instant::now() + Duration::from_secs(30);
    while chunks.load(Ordering::SeqCst) < 3 {
        assert!(Instant::now() < until, "ChunksNeverReached");
        std::thread::sleep(Duration::from_millis(1));
    }
    host.halt("server restarting: retry shortly");
    for b in &boxes {
        assert_eq!(Some(Reason::Failed), b.done());
        assert_eq!("server restarting: retry shortly", b.message());
    }
    assert!(boxes[0].count() >= 4);
    assert_eq!(0, boxes[1].count());
    assert_eq!(0, boxes[2].count());
    // every lane freed: the decoding stream's and the filling one's
    // SAFETY: halt joined the engine thread, so the leaked fake is idle.
    assert_eq!(0, unsafe { &*fake }.lanes_count());
    assert!(host.lock().filling.is_empty());
    assert_eq!(
        Some("server restarting: retry shortly".to_string()),
        host.halt_reason()
    );
    // a second halt finds the thread already gone and keeps the host closed
    host.halt("again");
    assert_eq!(Some("again".to_string()), host.halt_reason());
    let status = host.status(&mut []);
    assert_eq!((0, 0), (status.running, status.waiting));
    host.stop();
}

/// Upstream's halt semantics on a host that never started: `halt` records the
/// reason and closes it, and a second halt is idempotent.
#[test]
fn lane_halt_before_start_closes_the_host_and_is_idempotent() {
    let (core, _fake) = core_with_stepped(0);
    let host = LaneHost::new(core, Info::default());
    host.halt("server restarting: retry shortly");
    assert_eq!(
        Some("server restarting: retry shortly".to_string()),
        host.halt_reason()
    );
    host.halt("again");
    assert_eq!(Some("again".to_string()), host.halt_reason());
    let err = host.submit(
        1,
        Box::new(ApiRequest {
            prompt: &[1, 2, 3],
            max_tokens: 4,
            ..ApiRequest::default()
        }),
        Box::new(BoxSink::default()),
    );
    assert_eq!(Err(SubmitError::Closed), err);
    let status = host.status(&mut []);
    assert_eq!((0, 0), (status.running, status.waiting));
    host.stop();
}
