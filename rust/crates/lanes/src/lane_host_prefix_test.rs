//! The prefix wait: prompts sharing a cut another prompt is filling compute it
//! once (fake backend).
//!
//! Port of `zig/src/core/lane_host_prefix_test.zig`'s walks that fit the port:
//! whole prompt passes never wait and the kept cut still serves later requests
//! (the walk below), and the `Wait.fromText` parsing walk (in
//! `lane_host_prefix.rs`). The fill-queue walks (requests waiting for a
//! leader's cut, cancelled leader/waiter, bound timeout, min-gap skip, decode
//! share) need the unported shared fill scheduler and are reported skipped.

use super::*;
use crate::backend::FixedClock;
use crate::config::{Config, Model};
use crate::fake::Fake;
use crate::lane_host_prefix::{NS_PER_MS, Wait};
use crate::prompt_cache::{Rules, Saved, Snapshots, Store, StoreError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const SYSTEM_LEN: usize = 1030; // the shared system prompt
const CUT: u32 = 1024; // its last start on the store's 16-row grid, the cut its fill keeps
const PROMPT_LEN: usize = SYSTEM_LEN + 16;
const UNRELATED: usize = 4; // the request at this index starts with another system prompt
const REQUESTS: usize = 5;

/// The fake backend's kept states as their prompt's tokens, as upstream's
/// `Snaps` saves through `fake.save` (the port's `Saved` is the owned box).
struct SavedTokens(Vec<u32>);

#[derive(Clone, Copy, Default)]
struct Snaps;

impl Snapshots for Snaps {
    fn bytes(&self, _at: u32) -> u64 {
        64 + 4 * u64::from(_at)
    }
    fn save(
        &mut self,
        owner: *mut core::ffi::c_void,
        at: u32,
    ) -> Result<Saved, StoreError> {
        if owner.is_null() {
            return Err(StoreError::CopyFailed);
        }
        // Safety: the host's keep hook passes the job's live, boxed stream
        // pointer (lane_host.rs's mark hook), and the prompt tokens are
        // copied before the hook returns.
        let stream = unsafe { &*(owner as *const Stream<'static>) };
        let n = at as usize;
        if n > stream.prompt().len() {
            return Err(StoreError::CopyFailed);
        }
        Ok(Box::new(SavedTokens(stream.prompt()[..n].to_vec())))
    }
    fn restore(
        &mut self,
        _owner: *mut core::ffi::c_void,
        _saved: &Saved,
    ) -> Result<(), StoreError> {
        Err(StoreError::CopyFailed)
    }
    fn drop_saved(&mut self, _saved: Saved) {}
    fn saved_ptr(saved: &Saved) -> *mut core::ffi::c_void {
        let s = saved
            .downcast_ref::<SavedTokens>()
            .expect("the test family's saved tokens");
        &s.0 as *const Vec<u32> as *mut core::ffi::c_void
    }
}

#[derive(Clone, Default)]
struct BoxSink {
    inner: Arc<Mutex<BoxInner>>,
}

#[derive(Default)]
struct BoxInner {
    cached: Option<u32>,
    done: Option<Reason>,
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
    fn cached(&self) -> Option<u32> {
        self.inner.lock().unwrap().cached
    }
}

impl EventSink for BoxSink {
    fn event(&mut self, _id: Id, e: Event<'_>) {
        let mut g = self.inner.lock().unwrap();
        match e {
            Event::Prefilled(c) => g.cached = Some(c),
            Event::Finished(f) => g.done = Some(f.reason),
            _ => {}
        }
    }
}

#[derive(Default)]
struct Run {
    sinks: Vec<BoxSink>,
    reasons: Vec<Reason>,
    cached: Vec<Option<u32>>,
    waits: u64,
    timeouts: u64,
    queued_after: usize,
}

/// The prompt of request `i`: a system prompt (another for `unrelated`), then
/// 16 tokens of its own.
fn prompt_of(i: usize) -> Vec<u32> {
    let seed: u32 = if i == UNRELATED { 500 } else { 100 };
    let mut p = Vec::with_capacity(PROMPT_LEN);
    for k in 0..SYSTEM_LEN {
        p.push(seed + (k % 97) as u32);
    }
    for k in 0..16 {
        p.push(300 + (i * 16 + k) as u32);
    }
    p
}

/// Every request queued before the host starts, so they arrive together, then
/// each answered in full (the upstream `fanout` helper's whole-prompt path).
fn fanout(wait_ms: Option<u32>, requests: usize, shared: u32, out: &mut Run) {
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
    fake.prefill_chunks = 13;
    let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
    let core = crate::engine::Engine::init(cfg, fake, clock);
    let rules = Rules {
        lookahead: 1,
        min_prompt: 0,
        planned: true,
        grid: 16,
        chunk: 16,
        ..Rules::default()
    };
    let store = Store::new(Snaps, rules, 1 << 24);
    let host = LaneHost::new(
        core,
        Info {
            lanes: 8,
            ..Info::default()
        },
    )
    .with_cache(Box::new(store));
    if let Some(ms) = wait_ms {
        host.set_prefix_wait_ns(i128::from(ms) * NS_PER_MS);
    }
    let shared: &'static [u32] = Box::leak(vec![shared].into_boxed_slice());
    out.sinks = (0..requests).map(|_| BoxSink::default()).collect();
    out.reasons = vec![Reason::Length; requests];
    out.cached = vec![None; requests];
    for (i, sink) in out.sinks.iter().enumerate() {
        let prompt: &'static [u32] = Box::leak(prompt_of(i).into_boxed_slice());
        let req = Box::new(Request {
            prompt,
            max_tokens: 6,
            shared_prefixes: shared,
            ..Request::default()
        });
        host.submit((i + 1) as u64, req, Box::new(sink.clone()))
            .expect("the queue");
    }
    let host = host.start();
    for ((reason, cached), sink) in out
        .reasons
        .iter_mut()
        .zip(out.cached.iter_mut())
        .zip(out.sinks.iter())
    {
        *reason = sink.wait();
        *cached = sink.cached();
    }
    out.queued_after = host.lock().queued.len();
    let w: Wait = host.prefix_wait();
    out.waits = w.waits;
    out.timeouts = w.timeouts;
    host.stop();
}

/// Upstream: `lane_host_prefix_test.zig:150`/`:171`/`:192` wait decisions
/// adapted to the port's filling list: the fill scheduler is unported, so a
/// started leader is put on the list directly and the waiter arms on its cut
/// or joins its whole fill.
#[test]
fn lane_host_prefix_waits_arms_a_cut_wait_or_a_whole_fill_join_and_counts_them() {
    fn host_with_fills() -> Arc<LaneHost> {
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
        let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
        let core = crate::engine::Engine::init(cfg, fake.stepped(), clock);
        let rules = Rules {
            lookahead: 0,
            min_prompt: 0,
            min_gap: 1,
            ..Rules::default()
        };
        Arc::new(
            LaneHost::new(
                core,
                Info {
                    lanes: 2,
                    ..Info::default()
                },
            )
            .with_cache(Box::new(Store::new(Snaps, rules, 1 << 20))),
        )
    }
    fn prompt(tokens: &'static [u32]) -> &'static [u32] {
        tokens
    }

    // identical prompts: the waiter joins the leader's whole fill
    let host = host_with_fills();
    let leader_prompt = prompt(Box::leak(vec![1u32, 2, 3, 4].into_boxed_slice()));
    let leader = host.test_job(
        1,
        Box::new(Request {
            prompt: leader_prompt,
            max_tokens: 6,
            ..Request::default()
        }),
    );
    {
        let mut l = leader.lock().unwrap();
        l.started = true;
        l.marks = vec![4];
    }
    let waiter = host.test_job(
        2,
        Box::new(Request {
            prompt: leader_prompt,
            max_tokens: 6,
            ..Request::default()
        }),
    );
    host.test_push_filling(&leader);
    host.test_push_queued(&waiter);
    assert!(crate::lane_host_prefix::waits(&host, &waiter));
    {
        let w = waiter.lock().unwrap();
        assert!(w.prefix.whole && w.prefix.at == 0 && w.prefix.id == 1);
        assert!(w.prefix.leader.as_ref().is_some_and(|l| Arc::ptr_eq(l, &leader)));
    }
    let wait = host.prefix_wait();
    assert_eq!((1, 1, 0), (wait.waits, wait.joins, wait.timeouts));
    // the fill done: release clears the waiter without a timeout
    leader.lock().unwrap().prefilled = Some(Instant::now());
    crate::lane_host_prefix::release(&host);
    assert!(!crate::lane_host_prefix::waiting(&waiter.lock().unwrap()));
    assert_eq!(0, host.prefix_wait().timeouts);

    // a different tail: the waiter waits for the leader's cut at 4
    let host = host_with_fills();
    let leader_prompt = prompt(Box::leak(vec![1u32, 2, 3, 4, 5, 6, 7, 8].into_boxed_slice()));
    let waiter_prompt = prompt(Box::leak(vec![1u32, 2, 3, 4, 9, 9, 9, 9].into_boxed_slice()));
    let leader = host.test_job(
        1,
        Box::new(Request {
            prompt: leader_prompt,
            max_tokens: 6,
            ..Request::default()
        }),
    );
    {
        let mut l = leader.lock().unwrap();
        l.started = true;
        l.marks = vec![4];
    }
    let waiter = host.test_job(
        2,
        Box::new(Request {
            prompt: waiter_prompt,
            max_tokens: 6,
            ..Request::default()
        }),
    );
    host.test_push_filling(&leader);
    host.test_push_queued(&waiter);
    assert!(crate::lane_host_prefix::waits(&host, &waiter));
    {
        let w = waiter.lock().unwrap();
        assert!(!w.prefix.whole && w.prefix.at == 4 && w.prefix.id == 1);
    }
    let wait = host.prefix_wait();
    assert_eq!((1, 0, 0), (wait.waits, wait.joins, wait.timeouts));
}

/// Upstream: `lane_host_prefix_test.zig:201  test "prefix wait: whole prompt
/// passes never wait, and the kept cut still serves the later requests"`.
#[test]
fn lane_host_prefix_whole_prompt_passes_never_wait_and_the_kept_cut_still_serves_the_later_requests() {
    let mut r = Run::default();
    fanout(None, REQUESTS, SYSTEM_LEN as u32, &mut r);
    assert_eq!(
        vec![Some(0), Some(CUT), Some(CUT), Some(CUT), Some(0)],
        r.cached
    );
    assert_eq!(0, r.waits);
    assert_eq!(0, r.queued_after);
    for reason in &r.reasons {
        assert_eq!(Reason::Length, *reason);
    }
}
