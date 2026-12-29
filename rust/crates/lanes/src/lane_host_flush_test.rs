//! A prompt-cache flush drops kept states once the requests in flight end; a
//! later turn prefills cold, while a retain-one flush keeps the newest state
//! and replays exactly.
//!
//! Port of `zig/src/core/lane_host_flush_test.zig` (435 lines, 7 tests at
//! `:204`, `:242`, `:294`, `:322`, `:359`, `:391`, `:425`). Labelled
//! adaptations: the disk walk uses `rows_async_fixture::Fixture`/`Rows::best`
//! directly instead of raw `r`/`s` pointers; the gate is a stream-aware fake
//! prefill hook over shared atomics; the event box reads the queued ask's
//! `done` flag safely; the shared cache is the test `SharedStore` forwarder.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::backend::FixedClock;
use crate::config::{Config, Model};
use crate::fake::Fake;
use crate::lane_host::LaneHost;
use crate::lane_host_test_support::{rules, SharedStore, Snaps};
use crate::prompt_cache::{Store, StoreError};
use crate::rows_ask::{Ask, Keys, Op, Queued};
use crate::rows_async_fixture::{self as fixture, Fixture};
use crate::rows_store::Spill;
use tensorfold_engine::{
    Engine as _, Event, EventSink, Id, Info, LogprobRow, Reason, Request,
};

static T1: [u32; 10] = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3];

fn cfg() -> &'static Config {
    let model = Model {
        exact_width: 8,
        gpu_tokens: true,
        hidden_rows: true,
        ..Model::default()
    };
    Box::leak(Box::new(Config::new(&model, 8, 7).expect("the test config")))
}

#[derive(Clone, Default)]
struct Gate {
    armed: Arc<AtomicBool>,
    inside: Arc<AtomicBool>,
    open: Arc<AtomicBool>,
}

impl Gate {
    fn hook(&self, _s: *mut crate::stream::Stream<'_>, _filled: usize) {
        if !self.armed.swap(false, Ordering::AcqRel) {
            return;
        }
        self.inside.store(true, Ordering::Release);
        while !self.open.load(Ordering::Acquire) {
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    fn entered(&self) -> bool {
        let until = Instant::now() + Duration::from_secs(30);
        while !self.inside.load(Ordering::Acquire) {
            if Instant::now() >= until {
                return false;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        true
    }
}

struct Rig {
    store: Arc<Mutex<Store<Snaps>>>,
    host: Arc<LaneHost>,
    gate: Gate,
    target: *mut Fake,
}

impl Drop for Rig {
    fn drop(&mut self) {
        self.host.stop();
        // Safety: stop joined the engine thread; the leaked fake is idle.
        let _ = self.target;
    }
}

fn rig(cached: bool) -> Rig {
    let cfg = cfg();
    let target: &'static mut Fake = Box::leak(Box::new(Fake::new()));
    let target_ptr: *mut Fake = target;
    let gate = Gate::default();
    let g = gate.clone();
    target.prefill_stream_hook = Some(Box::new(move |s, filled| g.hook(s, filled)));
    let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
    let core = crate::engine::Engine::init(cfg, target, clock);
    let store = Arc::new(Mutex::new(Store::new(Snaps::default(), rules(), 1 << 20)));
    let mut host = LaneHost::new(
        core,
        Info {
            lanes: 2,
            ..Info::default()
        },
    );
    if cached {
        host = host.with_cache(Box::new(SharedStore::new(Arc::clone(&store))));
    }
    let host = host.start();
    Rig {
        store,
        host,
        gate,
        target: target_ptr,
    }
}

#[derive(Clone, Default)]
struct BoxSink {
    inner: Arc<Mutex<BoxInner>>,
}

#[derive(Default)]
struct BoxInner {
    tokens: Vec<u32>,
    logprobs: Vec<LogprobRow>,
    cached: Option<u32>,
    done: Option<Reason>,
    ended: bool,
    flush: Option<Queued>,
    peer: Option<BoxSink>,
    flushed_at_prefill: Option<bool>,
    flushed_at_end: Option<bool>,
    peer_ended_at_prefill: Option<bool>,
}

impl BoxSink {
    fn wait(&self) -> Reason {
        let until = Instant::now() + Duration::from_secs(30);
        loop {
            if let Some(r) = self.inner.lock().unwrap().done {
                return r;
            }
            assert!(Instant::now() < until, "RequestTimedOut");
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    fn with_flush(q: Queued) -> BoxSink {
        let b = BoxSink::default();
        b.inner.lock().unwrap().flush = Some(q);
        b
    }
    fn with_peer(peer: BoxSink) -> BoxSink {
        let b = BoxSink::default();
        b.inner.lock().unwrap().peer = Some(peer);
        b
    }
    fn ended(&self) -> bool {
        self.inner.lock().unwrap().ended
    }
}

impl EventSink for BoxSink {
    fn event(&mut self, _id: Id, e: Event<'_>) {
        let mut g = self.inner.lock().unwrap();
        let answered = g.flush.as_ref().map(Queued::done);
        match e {
            Event::Prefilled(c) => {
                g.cached = Some(c);
                g.flushed_at_prefill = answered;
                g.peer_ended_at_prefill = g.peer.as_ref().map(BoxSink::ended);
            }
            Event::Logprobs(rows) => g.logprobs.extend_from_slice(rows),
            Event::Tokens(t) => g.tokens.extend_from_slice(t),
            Event::Finished(f) => {
                g.done = Some(f.reason);
                g.flushed_at_end = answered;
                g.ended = true;
            }
            _ => {}
        }
    }
}

fn leak(v: &[u32]) -> &'static [u32] {
    Box::leak(v.to_vec().into_boxed_slice())
}

fn submit(host: &Arc<LaneHost>, id: Id, r: Request<'static>, sink: &BoxSink) {
    host.submit(id, Box::new(r), Box::new(sink.clone()))
        .expect("the queue");
}

/// One request run to its end: its tokens and where it resumed.
fn run(host: &Arc<LaneHost>, id: Id, r: Request<'static>) -> (Vec<u32>, Option<u32>) {
    let b = BoxSink::default();
    submit(host, id, r, &b);
    assert_eq!(Reason::Length, b.wait());
    let g = b.inner.lock().unwrap();
    (g.tokens.clone(), g.cached)
}

struct Exact {
    tokens: Vec<u32>,
    logprobs: Vec<LogprobRow>,
    cached: Option<u32>,
}

fn exact(host: &Arc<LaneHost>, id: Id, r: Request<'static>) -> Exact {
    let b = BoxSink::default();
    submit(
        host,
        id,
        Request {
            logprobs: Some(3),
            ..r
        },
        &b,
    );
    assert_eq!(Reason::Length, b.wait());
    let g = b.inner.lock().unwrap();
    Exact {
        tokens: g.tokens.clone(),
        logprobs: g.logprobs.clone(),
        cached: g.cached,
    }
}

struct Warm {
    prompt: &'static [u32],
    second: Vec<u32>,
}

impl Warm {
    fn request(&self) -> Request<'static> {
        Request {
            prompt: self.prompt,
            max_tokens: 12,
            history_len: (self.prompt.len() - 2) as u32,
            ..Request::default()
        }
    }
}

fn next_turn(first: &[u32], base: &[u32]) -> &'static [u32] {
    let mut out = base.to_vec();
    out.extend_from_slice(&first[..4]);
    out.extend_from_slice(&[7, 7, 5, 3]);
    leak(&out)
}

fn warm_at(host: &Arc<LaneHost>, salt: u32) -> Warm {
    let mut base_arr = T1;
    base_arr[0] += salt;
    let base: &'static [u32] = leak(&base_arr);
    let (first, _) = run(
        host,
        1,
        Request {
            prompt: base,
            max_tokens: 6,
            history_len: 8,
            ..Request::default()
        },
    );
    let prompt = next_turn(&first, base);
    let (second, cached) = run(
        host,
        2,
        Request {
            prompt,
            max_tokens: 12,
            history_len: (prompt.len() - 2) as u32,
            ..Request::default()
        },
    );
    assert_eq!(Some(8), cached);
    Warm { prompt, second }
}

fn warm(host: &Arc<LaneHost>) -> Warm {
    warm_at(host, 0)
}

fn expect_replay(w: &Warm, want: &Exact, got: &Exact, cached: Option<u32>) {
    assert_eq!(cached, got.cached);
    assert_eq!(w.second, got.tokens);
    assert_eq!(want.logprobs.len(), got.logprobs.len());
    for (a, b) in want.logprobs.iter().zip(&got.logprobs) {
        assert_eq!(a.token, b.token);
        assert_eq!(a.logprob, b.logprob);
        assert_eq!(&a.ids[..a.count as usize], &b.ids[..b.count as usize]);
        assert_eq!(
            &a.logprobs[..a.count as usize],
            &b.logprobs[..b.count as usize]
        );
    }
}

/// Upstream: `lane_host_flush_test.zig:204  test "prompt cache flush: every
/// kept state goes, and the resumed turn then prefills cold with the same
/// tokens"`.
#[test]
fn prompt_cache_flush_every_kept_state_goes_and_the_resumed_turn_then_prefills_cold_with_the_same_tokens() {
    let r = rig(true);
    let w = warm(&r.host);
    let (kept, held) = {
        let g = r.store.lock().unwrap();
        (g.entries.len(), g.held)
    };
    assert!(kept >= 2);
    let q = Queued::new(Ask::new(Op::Flush));
    assert!(r.host.imprint_ask(q.clone()));
    assert!(q.wait(5000));
    {
        let a = q.lock();
        assert_eq!(kept as u32, a.dropped);
        assert_eq!(held, a.ram_freed);
        assert_eq!(0, a.freed); // no disk store here
        assert!(!a.disk);
    }
    {
        let g = r.store.lock().unwrap();
        assert_eq!(0, g.entries.len());
        assert_eq!(0, g.held);
    }
    let (tokens, cached) = run(&r.host, 3, w.request());
    assert_eq!(Some(0), cached); // nothing to resume: the whole prompt prefilled
    assert_eq!(w.second, tokens);
}

/// Upstream: `lane_host_flush_test.zig:242  test "prompt cache flush: retain
/// one resumes exactly and drops the other RAM state"`.
#[test]
fn prompt_cache_flush_retain_one_resumes_exactly_and_drops_the_other_ram_state() {
    let r = rig(true);
    let w0 = warm_at(&r.host, 0);
    let w1 = warm_at(&r.host, 20);
    let w2 = warm_at(&r.host, 40);
    while r.store.lock().unwrap().entries.len() > 3 {
        let removed = {
            let mut g = r.store.lock().unwrap();
            let at = g.entries.iter().position(|e| e.at == 8);
            match at {
                Some(i) => {
                    g.remove(i);
                    true
                }
                None => false,
            }
        };
        assert!(removed, "no at-8 state to trim");
    }
    assert_eq!(3, r.store.lock().unwrap().entries.len());
    let b0 = exact(&r.host, 10, w0.request());
    let b1 = exact(&r.host, 11, w1.request());
    let b2 = exact(&r.host, 12, w2.request());
    let (retained, retained_at, retained_bytes, held) = {
        let g = r.store.lock().unwrap();
        let retained = g.find(w2.prompt, &[], &[]).expect("MissingState");
        let e = g.entry(retained);
        (retained, e.at, e.bytes, g.held)
    };
    assert_eq!(3, r.store.lock().unwrap().entries.len());
    let mut ask = Ask::new(Op::Flush);
    ask.retain = 1;
    ask.answer(Some(&mut r.store.lock().unwrap()), Keys::default());
    assert_eq!(2, ask.dropped);
    {
        let g = r.store.lock().unwrap();
        assert_eq!(1, g.entries.len());
        assert_eq!(retained_bytes, g.held);
        assert_eq!(held - retained_bytes, ask.ram_freed);
        assert!(g.find(w0.prompt, &[], &[]).is_none());
        assert!(g.find(w1.prompt, &[], &[]).is_none());
        assert_eq!(Some(retained), g.find(w2.prompt, &[], &[]));
    }
    let hit = exact(&r.host, 20, w2.request());
    expect_replay(&w2, &b2, &hit, Some(retained_at));
    let cold0 = exact(&r.host, 21, w0.request());
    expect_replay(&w0, &b0, &cold0, Some(0));
    let cold1 = exact(&r.host, 22, w1.request());
    expect_replay(&w1, &b1, &cold1, Some(0));
}

/// Upstream: `lane_host_flush_test.zig:294  test "prompt cache flush: retain
/// one removes only the other two disk states"`.
#[test]
fn prompt_cache_flush_retain_one_removes_only_the_other_two_disk_states() {
    let mut x: Fixture = Fixture::open("flush-retain", Spill::Off, true, 1 << 20)
        .expect("the rows fixture opens");
    let p0 = fixture::prompt(70);
    let p1 = fixture::prompt(71);
    let p2 = fixture::prompt(72);
    for (i, p) in [&p0, &p1, &p2].into_iter().enumerate() {
        x.keep(p, 300 + i as u32 * 300);
    }
    x.idle(3).expect("three states publish");
    assert_eq!(3, x.store.entries.len());
    assert_eq!(3, x.rows().states.len());
    let kept_idx = x.rows().best(&p2, &[], &[], 0).expect("the newest state");
    let kept_disk = {
        let s = &x.rows().states[kept_idx];
        s.own + s.rows
    };
    let held_ram = x.store.held;
    let held_disk = x.rows().held();
    let kept_ram = x.store.entries[2].bytes;
    let mut ask = Ask::new(Op::Flush);
    ask.retain = 1;
    ask.answer(Some(&mut x.store), Keys::default());
    assert_eq!(2, ask.dropped);
    assert_eq!(held_ram - kept_ram, ask.ram_freed);
    assert_eq!(kept_ram, x.store.held);
    assert_eq!(held_disk - kept_disk, ask.freed);
    assert_eq!(kept_disk, x.rows().held());
    assert_eq!(1, x.store.entries.len());
    assert_eq!(1, x.rows().states.len());
    assert!(x.rows().best(&p0, &[], &[], 0).is_none());
    assert!(x.rows().best(&p1, &[], &[], 0).is_none());
    assert!(x.rows().best(&p2, &[], &[], 0).is_some());
    x.close();
}

/// Upstream: `lane_host_flush_test.zig:322  test "prompt cache flush: a
/// request in flight finishes unchanged and the flush answers after it;
/// arrivals wait"`.
#[test]
fn prompt_cache_flush_a_request_in_flight_finishes_unchanged_and_the_flush_answers_after_it_arrivals_wait() {
    let r = rig(true);
    let w = warm(&r.host);
    let ask = Queued::new(Ask::new(Op::Flush));
    let again = Queued::new(Ask::new(Op::Flush));
    r.gate.armed.store(true, Ordering::Release);
    let b = BoxSink::with_flush(ask.clone());
    submit(&r.host, 3, w.request(), &b);
    assert!(r.gate.entered(), "GateNotReached");
    assert!(r.host.imprint_ask(ask.clone()));
    assert!(r.host.imprint_ask(again.clone()));
    // a request submitted behind the flushes waits for them, though a lane is
    // free: it starts after, and prefills cold
    let later = BoxSink::with_flush(ask.clone());
    submit(&r.host, 4, w.request(), &later);
    r.gate.open.store(true, Ordering::Release);
    assert!(ask.wait(5000));
    assert!(again.wait(5000));
    assert_eq!(Reason::Length, b.wait());
    {
        let g = b.inner.lock().unwrap();
        assert_eq!(Some(false), g.flushed_at_end); // it ended before the flush ran
        assert!(g.cached.unwrap() > 0); // it resumed from a kept state, which the flush left alone while it ran
        assert_eq!(w.second, g.tokens);
    }
    assert!(ask.lock().dropped >= 2);
    assert_eq!(0, again.lock().dropped); // the second flush found nothing left
    assert_eq!(Reason::Length, later.wait());
    {
        let g = later.inner.lock().unwrap();
        assert_eq!(Some(true), g.flushed_at_prefill);
        assert_eq!(Some(0), g.cached);
        assert_eq!(w.second, g.tokens);
    }
}

/// Upstream: `lane_host_flush_test.zig:359  test "prompt cache flush: retain
/// one while the newest conversation is in flight"`.
#[test]
fn prompt_cache_flush_retain_one_while_the_newest_conversation_is_in_flight() {
    let r = rig(true);
    let w = warm(&r.host);
    let mut a = Ask::new(Op::Flush);
    a.retain = 1;
    let ask = Queued::new(a);
    r.gate.armed.store(true, Ordering::Release);
    let b = BoxSink::with_flush(ask.clone());
    submit(&r.host, 3, w.request(), &b);
    assert!(r.gate.entered(), "GateNotReached");
    assert!(r.host.imprint_ask(ask.clone()));
    let later = BoxSink::with_flush(ask.clone());
    submit(&r.host, 4, w.request(), &later);
    r.gate.open.store(true, Ordering::Release);
    assert!(ask.wait(5000));
    assert_eq!(Reason::Length, b.wait());
    {
        let g = b.inner.lock().unwrap();
        assert_eq!(Some(false), g.flushed_at_end);
        assert!(g.cached.unwrap() > 0);
        assert_eq!(w.second, g.tokens);
    }
    assert_eq!(1, ask.lock().dropped);
    assert_eq!(Reason::Length, later.wait());
    {
        let g = later.inner.lock().unwrap();
        assert_eq!(Some(true), g.flushed_at_prefill);
        assert!(g.cached.unwrap() > 0);
        assert_eq!(w.second, g.tokens);
    }
    assert_eq!(1, r.store.lock().unwrap().entries.len());
}

/// Upstream: `lane_host_flush_test.zig:391  test "prompt cache flush: a
/// withdrawn flush releases the hold at once and drops nothing"`.
#[test]
fn prompt_cache_flush_a_withdrawn_flush_releases_the_hold_at_once_and_drops_nothing() {
    let r = rig(true);
    let w = warm(&r.host);
    let ask = Queued::new(Ask::new(Op::Flush));
    r.gate.armed.store(true, Ordering::Release);
    let b = BoxSink::default();
    submit(&r.host, 3, w.request(), &b);
    assert!(r.gate.entered(), "GateNotReached");
    assert!(r.host.imprint_ask(ask.clone()));
    let later = BoxSink::with_peer(b.clone());
    submit(&r.host, 4, w.request(), &later);
    assert!(ask.withdraw()); // its caller's wait ran out before any request ended
    assert!(!ask.withdraw());
    r.gate.open.store(true, Ordering::Release);
    assert_eq!(Reason::Length, b.wait());
    assert_eq!(Reason::Length, later.wait());
    {
        let g = later.inner.lock().unwrap();
        assert_eq!(Some(false), g.peer_ended_at_prefill); // admitted beside it: nothing held
        assert!(g.cached.unwrap() > 0); // it resumed from a kept state
        assert_eq!(w.second, g.tokens);
    }
    assert!(!ask.done());
    assert!(r.store.lock().unwrap().entries.len() >= 2);
    let (next_tokens, next_cached) = run(&r.host, 5, w.request()); // the host goes on admitting once idle
    assert!(next_cached.unwrap() > 0);
    assert_eq!(w.second, next_tokens);
    assert!(!ask.done());
}

/// Upstream: `lane_host_flush_test.zig:425  test "prompt cache flush: a lane
/// host without a prompt cache refuses it at once, holding nothing"`.
#[test]
fn prompt_cache_flush_a_lane_host_without_a_prompt_cache_refuses_it_at_once_holding_nothing() {
    let r = rig(false);
    let ask = Queued::new(Ask::new(Op::Flush));
    assert!(!r.host.imprint_ask(ask));
    let (tokens, cached) = run(
        &r.host,
        1,
        Request {
            prompt: &T1,
            max_tokens: 6,
            history_len: 8,
            ..Request::default()
        },
    );
    assert_eq!(Some(0), cached);
    assert_eq!(6, tokens.len());
}

// Keep the StoreError import visible for the shared-snapshot contract while
// the tests exercise it through SharedStore.
const _: Option<StoreError> = None;
