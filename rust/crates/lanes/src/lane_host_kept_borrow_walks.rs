//! Kept-state lending, reborrow and reservation walks of the lane host.
//!
//! Port of `zig/src/core/lane_host_cache_lifetime_test.zig` (2 walks),
//! `lane_host_lend_test.zig` (1 walk), `lane_host_borrow_test.zig` (1 walk) and
//! `lane_host_admit_borrow_test.zig` (4 walks); the host's kept-state
//! borrowing is upstream's `lane_job.zig` `lending`/`reborrow`.
//!
//! Labelled adaptations: upstream holds one `Engine`/`LaneHost` pair per test
//! and reuses its `Engine` pointer across hosts; the Rust `LaneHost` owns its
//! `Core<'static>`, so a later host is built from a fresh `Engine` over the
//! same leaked `Fake` target, clock/config and shared `Store`. A host driven
//! without its engine thread (the lend walk's first call and the queued
//! admission walks) is stepped by a small host-loop helper (`admit_one`,
//! `lane_host_fill::run`, `core.step`, `deliver_pending`) because `LaneHost::start`
//! consumes the host and spawns the thread immediately. `host.cache = &store`
//! becomes a `SharedStore` forwarding wrapper; hooks capture the host through a
//! slot installed after `start()`. The sole test-only `unsafe` reaches the
//! leaked target's prefill hook and the engine's live stream pointer, as the
//! sibling host walks do. No production `unsafe` is added.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use tensorfold_engine::{
    Engine as _, Event, EventSink, Id, Info, Reason, Request, Structure, StructureKind,
};

use crate::backend::FixedClock;
use crate::config::{Config, Model};
use crate::fake::Fake;
use crate::lane_host::{LaneHost, ReplyGrammar};
use crate::lane_host_grammar::ReplyError;
use crate::lane_host_test_support::{SavedTokens, SharedStore};
use crate::prompt_cache::{Entry, Rules, Saved, Snapshots, Store, StoreError};
use crate::stream::Stream;

/// The fake target's snapshot family with the walk's fixed byte size and live
/// count (upstream's `Snaps`).
#[derive(Clone)]
struct TestSnaps {
    bytes: u64,
    live: Arc<AtomicUsize>,
}

impl Snapshots for TestSnaps {
    fn bytes(&self, _at: u32) -> u64 {
        self.bytes
    }

    fn save(&mut self, owner: *mut core::ffi::c_void, at: u32) -> Result<Saved, StoreError> {
        if owner.is_null() {
            return Err(StoreError::CopyFailed);
        }
        // Safety: the host's keep hook passes the job's live boxed stream, and
        // the prompt tokens are copied before the hook returns.
        let stream = unsafe { &*(owner as *const Stream<'static>) };
        let n = at as usize;
        if n > stream.prompt().len() {
            return Err(StoreError::CopyFailed);
        }
        self.live.fetch_add(1, Ordering::SeqCst);
        Ok(Box::new(SavedTokens {
            tokens: UnsafeCell::new(stream.prompt()[..n].to_vec()),
        }))
    }

    fn restore(
        &mut self,
        _owner: *mut core::ffi::c_void,
        _saved: &Saved,
    ) -> Result<(), StoreError> {
        Err(StoreError::CopyFailed)
    }

    fn drop_saved(&mut self, _saved: Saved) {
        self.live.fetch_sub(1, Ordering::SeqCst);
    }

    fn saved_ptr(saved: &Saved) -> *mut core::ffi::c_void {
        let s = saved
            .downcast_ref::<SavedTokens>()
            .expect("the test family's saved tokens");
        s.tokens.get() as *mut core::ffi::c_void
    }
}

#[derive(Clone, Default)]
struct Reply(Arc<Mutex<ReplyInner>>);

#[derive(Default)]
struct ReplyInner {
    tokens: Vec<u32>,
    cached: Option<u32>,
    done: Option<Reason>,
}

impl Reply {
    fn wait(&self) -> Reason {
        let until = Instant::now() + Duration::from_secs(30);
        loop {
            if let Some(r) = self.0.lock().unwrap().done {
                return r;
            }
            assert!(Instant::now() < until, "ReplyNeverFinished");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    fn done(&self) -> bool {
        self.0.lock().unwrap().done.is_some()
    }

    fn tokens(&self) -> Vec<u32> {
        self.0.lock().unwrap().tokens.clone()
    }

    fn cached(&self) -> Option<u32> {
        self.0.lock().unwrap().cached
    }
}

impl EventSink for Reply {
    fn event(&mut self, _id: Id, e: Event<'_>) {
        let mut g = self.0.lock().unwrap_or_else(|e| e.into_inner());
        match e {
            Event::Prefilled(c) => g.cached = Some(c),
            Event::Tokens(t) => g.tokens.extend_from_slice(t),
            Event::Finished(f) => g.done = Some(f.reason),
            _ => {}
        }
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

fn store_rules() -> Rules {
    Rules {
        min_prompt: 0,
        ..Rules::default()
    }
}

fn submitted(host: &Arc<LaneHost>, id: Id, r: Request<'static>) -> Reply {
    let reply = Reply::default();
    host.submit(id, Box::new(r), Box::new(reply.clone()))
        .expect("the queue");
    reply
}

/// The engine thread's host loop driven by hand until every reply finished
/// (the queue is already populated before the first admission).
fn drive(host: &Arc<LaneHost>, replies: &[Reply]) {
    let until = Instant::now() + Duration::from_secs(20);
    while !replies.iter().all(Reply::done) {
        while crate::lane_host::admit_one(host) {}
        crate::lane_host_fill::run(host);
        {
            let mut core = host.core.lock().unwrap_or_else(|e| e.into_inner());
            let _ = core.step();
        }
        crate::lane_host_end::deliver_pending(host);
        assert!(Instant::now() < until, "RequestTimedOut");
        std::thread::sleep(Duration::from_millis(1));
    }
}

fn json_structure() -> Structure<'static> {
    Structure {
        kind: StructureKind::Json,
        field: "",
        text: "",
        after: None,
        compiler: None,
        compiled: None,
        budget: false,
    }
}

const PROMPT6: [u32; 6] = [1, 2, 3, 4, 5, 6];

/// Upstream: `lane_host_cache_lifetime_test.zig:94` (both walks `:100`, `:104`).
fn cache_lifetime_case(cancelled: bool) {
    let target: &'static mut Fake = Box::leak(Box::new(Fake::new()));
    let target_ptr: *mut Fake = target;
    let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
    let core = crate::engine::Engine::init(cfg(), target, clock);
    let live = Arc::new(AtomicUsize::new(0));
    let snaps = TestSnaps {
        bytes: 1,
        live: Arc::clone(&live),
    };
    let store = Arc::new(Mutex::new(Store::new(snaps, store_rules(), 1000)));
    let armed = Arc::new(AtomicBool::new(false));
    let host_slot: Arc<Mutex<Option<Arc<LaneHost>>>> = Arc::new(Mutex::new(None));
    {
        let store_h = Arc::clone(&store);
        let armed_h = Arc::clone(&armed);
        let slot = Arc::clone(&host_slot);
        // Safety: the leaked fake is the core's backend; the hook is installed
        // before the engine thread starts.
        unsafe {
            (*target_ptr).prefill_stream_hook = Some(Box::new(move |s, filled| {
                if filled != 0 || !armed_h.load(Ordering::SeqCst) {
                    return;
                }
                // Safety: the hook receives the engine's live stream pointer.
                let saved = (*s).reuse.saved;
                if !saved.is_null() {
                    let mut st = store_h.lock().unwrap_or_else(|e| e.into_inner());
                    st.expired_ptr(saved as usize);
                }
                if let Some(h) = slot.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
                    h.cancel(2);
                }
            }));
        }
    }
    let mut builder = LaneHost::new(
        core,
        Info {
            lanes: 1,
            ..Info::default()
        },
    )
    .with_cache(Box::new(SharedStore::new(Arc::clone(&store))));
    if !cancelled {
        let fail: ReplyGrammar = Box::new(|_| Err(ReplyError::NoCompiler));
        builder = builder.with_reply_grammar(fail);
    }
    let host = builder.start();
    *host_slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(Arc::clone(&host));

    let first = submitted(
        &host,
        1,
        Request {
            prompt: &PROMPT6,
            max_tokens: 2,
            history_len: 4,
            ..Request::default()
        },
    );
    assert_eq!(Reason::Length, first.wait());
    assert_eq!(1, live.load(Ordering::SeqCst));
    armed.store(true, Ordering::SeqCst);

    let mut request = Request {
        prompt: &PROMPT6,
        max_tokens: 2,
        history_len: 4,
        ..Request::default()
    };
    if !cancelled {
        request.structure = Some(json_structure());
    }
    let second = submitted(&host, 2, request);
    assert_eq!(
        if cancelled {
            Reason::Cancelled
        } else {
            Reason::Failed
        },
        second.wait()
    );
    if !cancelled {
        let id = store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .find(&PROMPT6, &[], &[])
            .expect("the kept state");
        let mut st = store.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(0, st.entry(id).borrowers);
        let saved = TestSnaps::saved_ptr(&st.entry(id).saved) as usize;
        st.expired_ptr(saved);
        st.collect_expired();
    }
    assert_eq!(0, live.load(Ordering::SeqCst));
    assert_eq!(0, store.lock().unwrap_or_else(|e| e.into_inner()).held());
    host_slot.lock().unwrap_or_else(|e| e.into_inner()).take();
    host.stop();
}

/// Upstream: `lane_host_cache_lifetime_test.zig:100  test "a cancelled prefill releases its invalidated restore lookup"`.
#[test]
fn a_cancelled_prefill_releases_its_invalidated_restore_lookup() {
    cache_lifetime_case(true);
}

/// Upstream: `lane_host_cache_lifetime_test.zig:104  test "failed stream initialization releases its restore lookup"`.
#[test]
fn failed_stream_initialization_releases_its_restore_lookup() {
    cache_lifetime_case(false);
}

const PROMPT20: [u32; 20] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
];

/// Upstream: `lane_host_lend_test.zig:48  test "a lent state evicted before the
/// first call: the job fills cold, marks and promise planned again, counted"`.
#[test]
fn a_lent_state_evicted_before_the_first_call_fills_cold_marks_and_promise_planned_again() {
    let target: &'static mut Fake = Box::leak(Box::new(Fake::new()));
    let target_ptr: *mut Fake = target;
    // Safety: the leaked fake is fresh and no engine exists yet.
    unsafe {
        (*target_ptr).prefill_chunks = 4;
        (*target_ptr).stepped();
    }
    let live = Arc::new(AtomicUsize::new(0));
    let store = Arc::new(Mutex::new(Store::new(
        TestSnaps {
            bytes: 1,
            live: Arc::clone(&live),
        },
        store_rules(),
        1000,
    )));
    // The prompt's state kept at 16 by the first host.
    {
        let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
        // Safety: host one was dropped above this block starts; the pointer is
        // the same leaked backend.
        let core = crate::engine::Engine::init(cfg(), unsafe { &mut *target_ptr }, clock);
        let host = LaneHost::new(
            core,
            Info {
                lanes: 1,
                ..Info::default()
            },
        )
        .with_cache(Box::new(SharedStore::new(Arc::clone(&store))))
        .start();
        let reply = submitted(
            &host,
            1,
            Request {
                prompt: &PROMPT20,
                max_tokens: 2,
                history_len: 16,
                ..Request::default()
            },
        );
        assert_eq!(Reason::Length, reply.wait());
        host.stop();
    }
    // The backend's first call restores what the stream was offered.
    // Safety: the first host's thread has stopped and its core is dropped.
    unsafe {
        (*target_ptr).prefill_stream_hook = Some(Box::new(|s, filled| {
            // Safety: the hook receives the engine's live stream pointer.
            let s = &mut *s;
            if filled == 0 && !s.reuse.saved.is_null() {
                s.cached = s.reuse.at;
            }
        }));
    }
    let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
    // Safety: the first host was dropped, so the leaked target is free again.
    let core = crate::engine::Engine::init(cfg(), unsafe { &mut *target_ptr }, clock);
    let host = Arc::new(
        LaneHost::new(
            core,
            Info {
                lanes: 1,
                ..Info::default()
            },
        )
        .with_cache(Box::new(SharedStore::new(Arc::clone(&store)))),
    );
    let reply = submitted(
        &host,
        2,
        Request {
            prompt: &PROMPT20,
            max_tokens: 2,
            history_len: 16,
            ..Request::default()
        },
    );
    assert!(crate::lane_host::admit_one(&host));
    let job = Arc::clone(&host.lock().filling[0]);
    {
        let j = job.lock().unwrap_or_else(|e| e.into_inner());
        assert!(j.lent.is_some()); // admitted on the kept state, lent back until its first call
        let s = j.stream.as_ref().expect("the job's stream");
        assert_eq!(16, s.reuse.at);
        assert_eq!(0, j.marks.len()); // a resumed pass keeps nothing up to its state
    }
    // evicted before its first call
    let serial = job
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .lent
        .expect("the lent serial");
    {
        let mut st = store.lock().unwrap_or_else(|e| e.into_inner());
        let idx = st
            .entries()
            .iter()
            .position(|e| e.serial == serial)
            .expect("NotKept");
        st.remove(idx);
    }
    let rows = crate::lane_host_fill::step(&host, 0);
    assert_ne!(u64::MAX, rows);
    {
        let j = job.lock().unwrap_or_else(|e| e.into_inner());
        let s = j.stream.as_ref().expect("the job's stream");
        assert_eq!(rows, u64::from(s.fill_at.load(Ordering::Relaxed)));
        assert_eq!(0, s.reuse.at);
        assert!(j.load.sure && j.load.hint == 0); // the load ledger counts its chunks
        assert!(j.marks.contains(&16)); // a cold pass keeps its state again
        assert!(j.cache_promise.slots > 0); // and is promised the room for it
    }
    // the rest of the prompt on the host's own loop
    for _ in 0..8 {
        if host.lock().filling.is_empty() {
            break;
        }
        let _ = crate::lane_host_fill::step(&host, 0);
    }
    assert_eq!(
        1,
        store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entries()
            .len()
    );
    drop(reply);
}

const PA: [u32; 12] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
const MISS: [u32; 12] = [41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52];

/// A 40-token prompt extending a kept state: the shorter miss fills first.
fn pb() -> Vec<u32> {
    (21..61u32).collect()
}

#[derive(Default)]
struct Seen {
    firsts: usize,
    resumed: usize,
    beside: u32,
    filling: usize,
}

fn fresh(prompt: &[u32], n: usize) -> Vec<u32> {
    let mut h = prompt.to_vec();
    for _ in 0..n {
        let next = crate::fake::next(&h, None, h.len() as u64);
        h.push(next);
    }
    h[prompt.len()..].to_vec()
}

/// Upstream: `lane_host_borrow_test.zig:75  test "a queued prompt's kept state
/// survives a later request's reservation until its own pass restores it"`.
#[test]
fn a_queued_prompts_kept_state_survives_a_later_requests_reservation_until_its_own_pass_restores_it()
 {
    let target: &'static mut Fake = Box::leak(Box::new(Fake::new()));
    let target_ptr: *mut Fake = target;
    // Safety: the leaked fake is fresh and no engine exists yet.
    unsafe {
        (*target_ptr).prefill_chunks = 3; // a prompt restores its state at its last chunk
        (*target_ptr).stepped();
    }
    let live = Arc::new(AtomicUsize::new(0));
    let store = Arc::new(Mutex::new(Store::new(
        TestSnaps { bytes: 100, live },
        store_rules(),
        100,
    )));
    let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
    // Safety: no other engine holds the leaked target here.
    let core = crate::engine::Engine::init(cfg(), unsafe { &mut *target_ptr }, clock);
    let host = Arc::new(
        LaneHost::new(
            core,
            Info {
                lanes: 2,
                ..Info::default()
            },
        )
        .with_cache(Box::new(SharedStore::new(Arc::clone(&store))))
        .start(),
    );
    let pa: &'static [u32] = Box::leak(PA.to_vec().into_boxed_slice());
    let p2: &'static [u32] = Box::leak(vec![1, 2, 3, 4, 5, 6, 7, 8, 9].into_boxed_slice()); // extends A's kept prefix
    let p3: &'static [u32] = Box::leak(vec![50, 51, 52, 53, 54, 55].into_boxed_slice()); // shares nothing; its history mark needs A's room
    let r1 = submitted(
        &host,
        1,
        Request {
            prompt: pa,
            max_tokens: 2,
            history_len: 4,
            ..Request::default()
        },
    );
    assert_eq!(Reason::Length, r1.wait());
    assert_eq!(
        1,
        store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entries()
            .len()
    ); // A, at 4 tokens, fills the budget

    let late_sent = Arc::new(AtomicBool::new(false));
    let r3 = Reply::default();
    {
        let late = Arc::clone(&late_sent);
        let slot: Arc<Mutex<Option<Arc<LaneHost>>>> = Arc::new(Mutex::new(Some(Arc::clone(&host))));
        let p3_prompt: &'static [u32] = p3;
        let r3_hook = r3.clone();
        // Safety: the hook is installed while the host's thread is idle
        // between requests; it submits id 3 on the stream's prompt length.
        let slot_h = Arc::clone(&slot);
        unsafe {
            (*target_ptr).prefill_stream_hook = Some(Box::new(move |s, _| {
                // Safety: the hook receives the engine's live stream pointer.
                let s = &*s;
                if late.load(Ordering::SeqCst) || s.prompt().len() != p2.len() {
                    return;
                }
                late.store(true, Ordering::SeqCst);
                if let Some(h) = slot_h.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
                    let r = Request {
                        prompt: p3_prompt,
                        max_tokens: 8,
                        history_len: 4,
                        ..Request::default()
                    };
                    let _ = h.submit(3, Box::new(r), Box::new(r3_hook.clone()));
                }
            }));
        }
    }
    let r2 = submitted(
        &host,
        2,
        Request {
            prompt: p2,
            max_tokens: 8,
            history_len: 6,
            ..Request::default()
        },
    );
    assert_eq!(Reason::Length, r2.wait());
    assert_eq!(Reason::Length, r3.wait());
    assert!(late_sent.load(Ordering::SeqCst));
    assert_eq!(Some(4), r2.cached()); // it resumed A, which the third request's lookup left alone
    assert_eq!(fresh(p2, 8), r2.tokens());
    assert_eq!(fresh(p3, 8), r3.tokens());
    host.stop();
}

/// Upstream: `lane_host_admit_borrow_test.zig:83  fn run` and its three walks
/// (`:122`, `:128`, `:135`).
fn admit_borrow_run(queued: &[Vec<u32>]) -> Seen {
    let target: &'static mut Fake = Box::leak(Box::new(Fake::new()));
    let target_ptr: *mut Fake = target;
    // Safety: the leaked fake is fresh and no engine exists yet.
    unsafe {
        (*target_ptr).prefill_chunks = 4;
        (*target_ptr).stepped();
    }
    let live = Arc::new(AtomicUsize::new(0));
    let store = Arc::new(Mutex::new(Store::new(
        TestSnaps { bytes: 1, live },
        store_rules(),
        1000,
    )));
    let pb = pb();
    // `a` and `b` kept one at a time on a one-lane host.
    {
        let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
        // Safety: no other engine holds the leaked target here.
        let core = crate::engine::Engine::init(cfg(), unsafe { &mut *target_ptr }, clock);
        let h = LaneHost::new(
            core,
            Info {
                lanes: 1,
                ..Info::default()
            },
        )
        .with_cache(Box::new(SharedStore::new(Arc::clone(&store))))
        .start();
        let h = Arc::new(h);
        for (id, p) in [&PA[..], &pb[..]].into_iter().enumerate() {
            let reply = submitted(
                &h,
                (id + 1) as Id,
                Request {
                    prompt: Box::leak(p.to_vec().into_boxed_slice()),
                    max_tokens: 2,
                    history_len: 8,
                    ..Request::default()
                },
            );
            assert_eq!(Reason::Length, reply.wait());
        }
        h.stop();
    }
    let seen = Arc::new(Mutex::new(Seen::default()));
    let host_slot: Arc<Mutex<Option<Arc<LaneHost>>>> = Arc::new(Mutex::new(None));
    {
        let store_h = Arc::clone(&store);
        let seen_h = Arc::clone(&seen);
        let slot = Arc::clone(&host_slot);
        let pa = PA;
        let pb_h = pb.clone();
        // Safety: the first host's thread stopped and its core is dropped.
        unsafe {
            (*target_ptr).prefill_stream_hook = Some(Box::new(move |s, filled| {
                if filled != 0 {
                    return;
                }
                // Safety: the hook receives the engine's live stream pointer.
                let s = &mut *s;
                let mut g = seen_h.lock().unwrap_or_else(|e| e.into_inner());
                if g.firsts == 0 {
                    if let Some(h) = slot.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
                        g.filling = h.lock().filling.len();
                    }
                }
                g.firsts += 1;
                if !s.reuse.saved.is_null() {
                    s.cached = s.reuse.at; // the backend restores in its first call
                    g.resumed += 1;
                }
                for other in [&pa[..], &pb_h[..]] {
                    if s.prompt()[..4] != other[..4] {
                        let st = store_h.lock().unwrap_or_else(|e| e.into_inner());
                        if let Some(id) = st.find(other, &[], &[]) {
                            g.beside = g.beside.max(st.entry(id).borrowers);
                        }
                    }
                }
            }));
        }
    }
    let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
    // Safety: no other engine holds the leaked target here.
    let core = crate::engine::Engine::init(cfg(), unsafe { &mut *target_ptr }, clock);
    let host = Arc::new(
        LaneHost::new(
            core,
            Info {
                lanes: 2,
                ..Info::default()
            },
        )
        .with_cache(Box::new(SharedStore::new(Arc::clone(&store)))),
    );
    *host_slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(Arc::clone(&host));
    let mut replies = Vec::new();
    for (i, p) in queued.iter().enumerate() {
        replies.push(submitted(
            &host,
            (i + 3) as Id,
            Request {
                prompt: Box::leak(p.clone().into_boxed_slice()),
                max_tokens: 2,
                history_len: 8,
                ..Request::default()
            },
        ));
    }
    drive(&host, &replies);
    host_slot.lock().unwrap_or_else(|e| e.into_inner()).take();
    let out = seen.lock().unwrap_or_else(|e| e.into_inner());
    Seen {
        firsts: out.firsts,
        resumed: out.resumed,
        beside: out.beside,
        filling: out.filling,
    }
}

/// Upstream: `lane_host_admit_borrow_test.zig:122  test "streams admitted together
/// hold no kept state borrowed while another's first call makes room"`.
#[test]
fn streams_admitted_together_hold_no_kept_state_borrowed_while_anothers_first_call_makes_room() {
    let seen = admit_borrow_run(&[PA.to_vec(), pb()]);
    assert_eq!(2, seen.resumed); // both resumed their kept states, borrowed again at their calls
    assert_eq!(0, seen.beside);
}

/// Upstream: `lane_host_admit_borrow_test.zig:128  test "a cache miss queued
/// ahead of a hit opens with the hit's kept state unpinned"`.
#[test]
fn a_cache_miss_queued_ahead_of_a_hit_opens_with_the_hits_kept_state_unpinned() {
    let seen = admit_borrow_run(&[MISS.to_vec(), pb()]);
    assert_eq!(2, seen.firsts);
    assert_eq!(1, seen.resumed); // the hit still resumes
    assert_eq!(0, seen.beside);
}

/// Upstream: `lane_host_admit_borrow_test.zig:135  test "a prompt queued behind a
/// hit not yet begun is admitted with it: no new admission wait"`.
#[test]
fn a_prompt_queued_behind_a_hit_not_yet_begun_is_admitted_with_it() {
    let seen = admit_borrow_run(&[pb(), MISS.to_vec()]);
    assert_eq!(2, seen.filling); // both admitted before either's first call
    assert_eq!(0, seen.beside);
}

/// Upstream: `lane_host_admit_borrow_test.zig:141  test "the store borrows an
/// entry again by its serial, and not once it has expired"`.
#[test]
fn the_store_borrows_an_entry_again_by_its_serial_and_not_once_it_has_expired() {
    let live = Arc::new(AtomicUsize::new(0));
    let mut store = Store::new(TestSnaps { bytes: 1, live }, store_rules(), 1000);
    let e = Entry {
        id: 1,
        serial: 7,
        tokens: PA.to_vec(),
        salt: None,
        decode_spans: Vec::new(),
        at: 8,
        saved: Box::new(SavedTokens {
            tokens: UnsafeCell::new(PA.to_vec()),
        }),
        bytes: 1,
        born: 12,
        used: 0,
        resume_credit: 0,
        last: Vec::new(),
        shared: false,
        seen: Default::default(),
        branched: false,
        rewind: false,
        intermediate: false,
        ext: Vec::new(),
        borrowers: 0,
        images: Vec::new(),
        image_frame: 0,
        image_noted: false,
        expired: false,
        removed_as: crate::prompt_cache_miss::Reason::default(),
        gone: crate::why::Reason::None,
    };
    store.entries.push(e);
    assert_eq!(None, store.reborrow(8)); // no entry has that serial
    assert_eq!(Some(1), store.reborrow(7));
    assert_eq!(1, store.entry(1).borrowers);
    store.entries[0].borrowers = 0;
    store.entries[0].expired = true;
    assert_eq!(None, store.reborrow(7)); // gone from lookups
    assert_eq!(0, store.entry(1).borrowers);
    store.entries.clear();
}
