//! Recurring idle-unload behavior under the synchronized fake-engine fixture.
//!
//! Port of `zig/src/server/idle_unload_cases.zig` (114 lines) and the
//! applicable host tests from `idle_unload_test.zig`, `idle_unload_carry_test.zig`,
//! `idle_unload_deadline_test.zig` and `idle_unload_review_test.zig`. The Zig
//! allocator-backed scratch and failure-injection walks have no safe-Rust
//! counterpart and are not ported.

use super::*;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU32, Ordering};
use std::sync::mpsc;

struct Gate {
    state: Mutex<bool>,
    cond: Condvar,
}

impl Default for Gate {
    fn default() -> Gate {
        Gate::new()
    }
}

impl Gate {
    fn new() -> Gate {
        Gate {
            state: Mutex::new(false),
            cond: Condvar::new(),
        }
    }

    fn set(&self) {
        let mut s = self.state.lock().unwrap();
        *s = true;
        self.cond.notify_all();
    }

    fn reset(&self) {
        let mut s = self.state.lock().unwrap();
        *s = false;
    }

    fn wait(&self) {
        let mut s = self.state.lock().unwrap();
        while !*s {
            s = self.cond.wait(s).unwrap();
        }
    }

    fn wait_for(&self, timeout: Duration) -> bool {
        let deadline = std::time::Instant::now() + timeout;
        let mut s = self.state.lock().unwrap();
        while !*s {
            let left = deadline.saturating_duration_since(std::time::Instant::now());
            if left.is_zero() {
                return false;
            }
            let (guard, _) = self.cond.wait_timeout(s, left).unwrap();
            s = guard;
        }
        true
    }
}

#[derive(Default)]
struct FakeShared {
    opens: AtomicU32,
    closes: AtomicU32,
    replaces: AtomicU32,
    halts: AtomicU32,
    candidate_closes: AtomicU32,
    unsafe_keepalive: AtomicU32,
    unsafe_reads: AtomicU32,
    unsafe_halts: AtomicU32,
    ticks: AtomicU32,
    unsafe_ticks: AtomicU32,
    gate_open: AtomicBool,
    gate_close: AtomicBool,
    gate_status: AtomicBool,
    fail_open: AtomicBool,
    null_open: AtomicBool,
    dead: AtomicBool,
    ledger_parked: AtomicBool,
    open_entered: Gate,
    open_release: Gate,
    close_entered: Gate,
    close_release: Gate,
    status_entered: Gate,
    status_release: Gate,
    tick_seen: Gate,
}

impl FakeShared {
    fn reset_open_gate(&self) {
        self.open_entered.reset();
        self.open_release.reset();
    }
}

struct FakeEngine {
    shared: Arc<FakeShared>,
}

impl Engine for FakeEngine {
    fn info(&self) -> Info {
        Info {
            lanes: 1,
            name: "fake".into(),
            ..Info::default()
        }
    }

    fn submit(
        &self,
        _id: tensorfold_engine::Id,
        _request: Box<Request<'static>>,
        _sink: Box<dyn tensorfold_engine::EventSink + Send>,
    ) -> Result<(), SubmitError> {
        Err(SubmitError::Closed)
    }

    fn cancel(&self, _id: tensorfold_engine::Id) {}

    fn status(&self, _stream_tokens: &mut [u32]) -> Status {
        let s = &self.shared;
        if s.dead.load(Ordering::Acquire) {
            s.unsafe_reads.fetch_add(1, Ordering::AcqRel);
        }
        s.status_entered.set();
        if s.gate_status.load(Ordering::Acquire) {
            s.status_release.wait();
        }
        Status {
            warming: true,
            ..Status::default()
        }
    }

    fn memory(&self, _reset_peak: bool) -> Option<Memory> {
        let s = &self.shared;
        if s.dead.load(Ordering::Acquire) {
            s.unsafe_reads.fetch_add(1, Ordering::AcqRel);
        }
        None
    }

    fn keepalive(&self) -> Option<Arc<dyn Fn() + Send + Sync>> {
        let shared = Arc::clone(&self.shared);
        Some(Arc::new(move || {
            if shared.dead.load(Ordering::Acquire) {
                shared.unsafe_ticks.fetch_add(1, Ordering::AcqRel);
            }
            shared.ticks.fetch_add(1, Ordering::Release);
            shared.tick_seen.set();
        }))
    }
}

struct FakeHost {
    shared: Arc<FakeShared>,
    engine: Arc<FakeEngine>,
    info: Mutex<Info>,
    served: Mutex<Arc<dyn Engine>>,
    keepalive: Mutex<Option<Keepalive>>,
    keep_warm_s: AtomicI64,
    recall_ok: AtomicBool,
}

impl FakeHost {
    fn info_mut(&self) -> MutexGuard<'_, Info> {
        self.info.lock().unwrap()
    }
}

impl Host for FakeHost {
    fn info(&self) -> Info {
        self.info.lock().unwrap().clone()
    }

    fn engine(&self) -> Arc<dyn Engine> {
        Arc::clone(&self.served.lock().unwrap())
    }

    fn open(&self, problem: &mut String) -> Result<Option<Arc<dyn Engine>>, OpenError> {
        let s = &self.shared;
        s.open_entered.set();
        if s.gate_open.load(Ordering::Acquire) {
            s.open_release.wait();
        }
        if s.fail_open.load(Ordering::Acquire) || s.null_open.load(Ordering::Acquire) {
            *problem = "the fake open failed".to_string();
            if s.fail_open.load(Ordering::Acquire) {
                return Err(OpenError::Failed);
            }
            return Ok(None);
        }
        s.dead.store(false, Ordering::Release);
        s.opens.fetch_add(1, Ordering::AcqRel);
        Ok(Some(Arc::clone(&self.engine) as Arc<dyn Engine>))
    }

    fn close_held(&self) {
        let s = &self.shared;
        if self.keepalive.lock().unwrap().is_some() {
            s.unsafe_keepalive.fetch_add(1, Ordering::AcqRel);
        }
        s.close_entered.set();
        if s.gate_close.load(Ordering::Acquire) {
            s.close_release.wait();
        }
        s.dead.store(true, Ordering::Release);
        s.closes.fetch_add(1, Ordering::Release);
    }

    fn replace(&self, _engine: Arc<dyn Engine>) {
        self.shared.replaces.fetch_add(1, Ordering::Release);
        self.shared.dead.store(false, Ordering::Release);
    }

    fn halt_held(&self, _reason: &str) -> bool {
        let s = &self.shared;
        if s.dead.load(Ordering::Acquire) {
            s.unsafe_halts.fetch_add(1, Ordering::AcqRel);
        }
        s.halts.fetch_add(1, Ordering::AcqRel);
        true
    }

    fn attach_recall(&self, _engine: &Arc<dyn Engine>) -> bool {
        self.recall_ok.load(Ordering::Acquire)
    }

    fn close_candidate(&self, _engine: Arc<dyn Engine>) {
        self.shared
            .candidate_closes
            .fetch_add(1, Ordering::AcqRel);
    }

    fn set_engine(&self, engine: Arc<dyn Engine>) {
        *self.served.lock().unwrap() = engine;
    }

    fn publish(&self, engine: Arc<dyn Engine>, info: Info) {
        *self.served.lock().unwrap() = engine;
        *self.info.lock().unwrap() = info;
    }

    fn detach_load(&self, parked: bool) {
        self.shared
            .ledger_parked
            .store(parked, Ordering::Release);
    }

    fn attach_load(&self, _engine: &Arc<dyn Engine>) {
        self.shared.ledger_parked.store(false, Ordering::Release);
    }

    fn mark_parked(&self) {
        self.shared.ledger_parked.store(true, Ordering::Release);
    }

    fn keep_warm_s(&self) -> i64 {
        self.keep_warm_s.load(Ordering::Acquire)
    }

    fn stop_keepalive(&self) {
        if let Some(mut k) = self.keepalive.lock().unwrap().take() {
            k.stop();
        }
    }

    fn set_keepalive(&self, keepalive: Option<Keepalive>) {
        *self.keepalive.lock().unwrap() = keepalive;
    }
}

fn fake_host() -> (Arc<FakeShared>, Arc<FakeHost>) {
    let shared = Arc::new(FakeShared::default());
    let engine = Arc::new(FakeEngine {
        shared: Arc::clone(&shared),
    });
    let info = Info {
        lanes: 1,
        name: "fake".into(),
        ..Info::default()
    };
    let host = Arc::new(FakeHost {
        shared: Arc::clone(&shared),
        served: Mutex::new(Arc::clone(&engine) as Arc<dyn Engine>),
        engine,
        info: Mutex::new(info),
        keepalive: Mutex::new(None),
        keep_warm_s: AtomicI64::new(0),
        recall_ok: AtomicBool::new(true),
    });
    (shared, host)
}

struct Harness {
    shared: Arc<FakeShared>,
    host: Option<Arc<FakeHost>>,
    manager: Option<Arc<Manager>>,
}

impl Harness {
    fn new() -> Harness {
        Harness {
            shared: Arc::new(FakeShared::default()),
            host: None,
            manager: None,
        }
    }

    fn setup(&mut self, idle_s: i64) {
        let (shared, host) = fake_host();
        let (startup, manager) = start_server(idle_s, Some(Arc::clone(&host) as Arc<dyn Host>));
        assert_eq!(startup, Startup::Enabled);
        self.shared = shared;
        self.host = Some(host);
        self.manager = manager.map(Arc::new);
    }

    fn manager(&self) -> &Manager {
        self.manager.as_deref().expect("manager")
    }

    fn host(&self) -> &Arc<FakeHost> {
        self.host.as_ref().expect("host")
    }

    fn deinit(&mut self) {
        // release every gate a callback may be parked on
        self.shared.close_release.set();
        self.shared.open_release.set();
        self.shared.status_release.set();
        if let Some(m) = self.manager.take() {
            m.stop();
        }
        if let Some(host) = self.host.take() {
            host.stop_keepalive();
        }
    }

    fn expire(&self) {
        let m = self.manager();
        let idle = m.inner.idle_s;
        let mut s = m.inner.lock();
        s.last_activity_ns = now_ns() - window_ns(idle) - 1;
        drop(s);
        m.inner.cond.notify_all();
    }

    fn wait_state(&self, want: State, timeout_ms: u64) -> Result<(), ()> {
        let m = self.manager();
        let deadline = std::time::Instant::now() + Duration::from_millis(timeout_ms);
        let mut s = m.inner.lock();
        if s.state == want {
            return Ok(());
        }
        if timeout_ms == 0 {
            return Err(());
        }
        while s.state != want {
            let left = deadline.saturating_duration_since(std::time::Instant::now());
            if left.is_zero() {
                return Err(());
            }
            let (guard, _) = m
                .inner
                .cond
                .wait_timeout(s, left)
                .unwrap_or_else(|e| e.into_inner());
            s = guard;
        }
        Ok(())
    }

    fn wait_parked(&self, timeout_ms: u64) -> Result<(), ()> {
        self.wait_state(State::Unloaded, timeout_ms)
    }

    fn wait_unloaded(&self, timeout_ms: u64) -> Result<(), ()> {
        self.wait_state(State::Unloaded, timeout_ms)
    }

    fn reload(&self, problem: &mut String) -> Result<(), ReloadError> {
        self.manager().reload(problem)
    }

    fn sleep_ms(&self, ms: u64) {
        std::thread::sleep(Duration::from_millis(ms));
    }
}

impl Drop for Harness {
    fn drop(&mut self) {
        self.deinit();
    }
}

/// Mirrors `idle_unload_cases.zig:6  test "the manager stays off for 0 and negative idle seconds"`.
#[test]
fn the_manager_stays_off_for_0_and_negative_idle_seconds() {
    let (_shared, host) = fake_host();
    assert!(Manager::start(Arc::clone(&host) as Arc<dyn Host>, 0).is_none());
    assert!(Manager::start(Arc::clone(&host) as Arc<dyn Host>, -5).is_none());
    let (startup, m) = start_server(0, Some(Arc::clone(&host) as Arc<dyn Host>));
    assert_eq!(startup, Startup::Disabled);
    assert!(m.is_none());
    let (startup, m) = start_server(-1, Some(Arc::clone(&host) as Arc<dyn Host>));
    assert_eq!(startup, Startup::Disabled);
    assert!(m.is_none());
    let (startup, m) = start_server(1, None);
    assert_eq!(startup, Startup::NoReopen);
    assert!(m.is_none());
}

/// Mirrors `idle_unload_cases.zig:17  test "a one-second window parks the engine without a request; the timer does not re-close"`.
#[test]
fn a_one_second_window_parks_the_engine_without_a_request_and_the_timer_does_not_re_close() {
    let mut h = Harness::new();
    h.setup(1);
    h.wait_parked(3000).expect("the park landed");
    assert_eq!(h.shared.closes.load(Ordering::Acquire), 1);
    h.sleep_ms(1100);
    assert_eq!(h.shared.closes.load(Ordering::Acquire), 1);
}

/// Mirrors `idle_unload_cases.zig:26  test "active work prevents the park; its end restarts the window"`.
#[test]
fn active_work_prevents_the_park_and_its_end_restarts_the_window() {
    let mut h = Harness::new();
    h.setup(1);
    h.manager().begin();
    h.sleep_ms(1400);
    assert_eq!(h.shared.closes.load(Ordering::Acquire), 0);
    h.manager().end();
    h.wait_parked(3000).expect("the end re-armed the deadline");
    assert_eq!(h.shared.closes.load(Ordering::Acquire), 1);
}

/// Mirrors `idle_unload_cases.zig:37  test "the wake reloads: the candidate opens, the stub is freed, and a second cycle works"`.
#[test]
fn the_wake_reloads_the_candidate_opens_the_stub_is_freed_and_a_second_cycle_works() {
    let mut h = Harness::new();
    h.setup(1);
    h.wait_unloaded(3000).expect("parked");
    let mut problem = String::new();
    h.reload(&mut problem).expect("first reload");
    assert_eq!(h.shared.opens.load(Ordering::Acquire), 1);
    assert_eq!(h.shared.replaces.load(Ordering::Acquire), 1);
    assert!(!h.manager().is_parked());
    h.wait_unloaded(3000).expect("parked again");
    h.reload(&mut problem).expect("second reload");
    assert_eq!(h.shared.opens.load(Ordering::Acquire), 2);
    assert_eq!(h.shared.closes.load(Ordering::Acquire), 2);
}

/// Mirrors `idle_unload_cases.zig:55  test "concurrent wake requests produce exactly one reload; both find the engine resident"`.
#[test]
fn concurrent_wake_requests_produce_exactly_one_reload_and_both_find_the_engine_resident() {
    let mut h = Harness::new();
    h.setup(1);
    h.wait_unloaded(3000).expect("parked");
    let m = Arc::clone(h.manager.as_ref().unwrap());
    let a = Arc::clone(&m);
    let b = Arc::clone(&m);
    let ta = std::thread::spawn(move || a.reload(&mut String::new()));
    let tb = std::thread::spawn(move || b.reload(&mut String::new()));
    assert_eq!(ta.join().unwrap(), Ok(()));
    assert_eq!(tb.join().unwrap(), Ok(()));
    assert_eq!(h.shared.opens.load(Ordering::Acquire), 1);
    assert!(!h.manager().is_parked());
}

/// Mirrors `idle_unload_cases.zig:76  test "a failed open cleans up and leaves the server parked and retryable"`.
#[test]
fn a_failed_open_cleans_up_and_leaves_the_server_parked_and_retryable() {
    let mut h = Harness::new();
    h.setup(1);
    h.shared.fail_open.store(true, Ordering::Release);
    h.wait_unloaded(3000).expect("parked");
    let mut problem = String::new();
    assert_eq!(h.reload(&mut problem), Err(ReloadError::EngineOpenFailed));
    assert!(h.manager().is_parked());
    h.shared.fail_open.store(false, Ordering::Release);
    h.reload(&mut problem).expect("the retry succeeds");
    assert_eq!(h.shared.opens.load(Ordering::Acquire), 1);
    assert!(!h.manager().is_parked());
}

struct NoopSink;
impl tensorfold_engine::EventSink for NoopSink {
    fn event(&mut self, _id: tensorfold_engine::Id, _event: tensorfold_engine::Event<'_>) {}
}

/// Mirrors `idle_unload_cases.zig:93  test "the parked stub refuses submits and reports unhealthy"`.
#[test]
fn the_parked_stub_refuses_submits_and_reports_unhealthy() {
    let mut h = Harness::new();
    h.setup(1);
    h.wait_parked(3000).expect("parked");
    let engine = h.host().engine();
    assert_eq!(
        engine.submit(1, Box::new(Request::default()), Box::new(NoopSink)),
        Err(SubmitError::Closed)
    );
    let mut stream_tokens = [];
    let status = engine.status(&mut stream_tokens);
    assert!(!status.warming);
    assert!(engine.memory(false).is_none());
    let (status, parked) = h.manager().read_status_parked(&mut []);
    assert!(parked);
    assert!(!status.warming);
    assert_eq!(h.shared.unsafe_reads.load(Ordering::Acquire), 0);
}

/// Mirrors `idle_unload_carry_test.zig:27  test "idle carry: default-off startup has no allocation-failure diagnostic outcome"`.
#[test]
fn idle_carry_default_off_startup_has_no_allocation_failure_diagnostic_outcome() {
    let (_shared, host) = fake_host();
    for seconds in [0, -1] {
        let (startup, m) = start_server(seconds, Some(Arc::clone(&host) as Arc<dyn Host>));
        assert_eq!(startup, Startup::Disabled);
        assert!(m.is_none());
    }
}

/// Mirrors `idle_unload_carry_test.zig:42  test "idle carry: active work parks the timer on its condition and end re-arms the window"`.
#[test]
fn idle_carry_active_work_parks_the_timer_and_end_re_arms_the_window() {
    let mut h = Harness::new();
    h.setup(3600);
    h.manager().begin();
    h.sleep_ms(50);
    assert_eq!(h.shared.closes.load(Ordering::Acquire), 0);
    h.manager().end();
    assert_eq!(h.manager().state(), State::Resident);
    h.expire();
    h.wait_parked(2000).expect("parked");
    assert_eq!(h.shared.closes.load(Ordering::Acquire), 1);
}

/// Mirrors `idle_unload_carry_test.zig:59  test "idle carry: parked publication is not mistaken for completed close"`.
#[test]
fn idle_carry_parked_publication_is_not_mistaken_for_completed_close() {
    let mut h = Harness::new();
    h.setup(3600);
    h.shared.gate_close.store(true, Ordering::Release);
    h.expire();
    assert!(h.shared.close_entered.wait_for(Duration::from_secs(2)));
    assert!(h.manager().is_parked());
    assert_eq!(h.manager().state(), State::Unloading);
    assert_eq!(h.shared.closes.load(Ordering::Acquire), 0);
    assert_eq!(h.wait_unloaded(0), Err(()));
    h.shared.close_release.set();
    h.wait_unloaded(2000).expect("close completed");
    assert_eq!(h.shared.closes.load(Ordering::Acquire), 1);
}

/// Mirrors `idle_unload_carry_test.zig:75  test "idle carry: every one of three engine cycles stops its actual ticker before close"`.
#[test]
fn idle_carry_every_engine_cycle_stops_its_actual_ticker_before_close() {
    let mut h = Harness::new();
    h.setup(3600);
    h.host().keep_warm_s.store(1, Ordering::Release);
    // the startup ticker, as serve arms it outside the manager
    let target = h
        .host()
        .engine()
        .keepalive()
        .expect("the fake engine's target");
    let initial = Keepalive::start(target, Duration::from_secs(1));
    initial.set_interval(Duration::from_millis(5));
    h.host().set_keepalive(Some(initial));
    for cycle in 0..3 {
        assert!(h.shared.tick_seen.wait_for(Duration::from_secs(2)));
        h.expire();
        h.wait_parked(2000).expect("parked");
        assert!(h.host().keepalive.lock().unwrap().is_none());
        assert_eq!(h.shared.unsafe_keepalive.load(Ordering::Acquire), 0);
        assert_eq!(h.shared.unsafe_ticks.load(Ordering::Acquire), 0);
        if cycle != 2 {
            h.shared.tick_seen.reset();
            let mut problem = String::new();
            h.reload(&mut problem).expect("reloaded");
            assert!(h.host().keepalive.lock().unwrap().is_some());
        }
    }
    assert_eq!(h.shared.closes.load(Ordering::Acquire), 3);
}

/// Mirrors `idle_unload_carry_test.zig:102  test "idle carry: deadline halt reaches each resident owner once and never a parked owner"`.
#[test]
fn idle_carry_deadline_halt_reaches_each_resident_owner_once_and_never_a_parked_owner() {
    let mut h = Harness::new();
    h.setup(3600);
    let m = h.manager();
    m.halt_held("restarting");
    m.halt_held("restarting");
    assert_eq!(h.shared.halts.load(Ordering::Acquire), 1);
    h.expire();
    h.wait_parked(2000).expect("parked");
    m.halt_held("restarting");
    assert_eq!(h.shared.halts.load(Ordering::Acquire), 1);
    let mut problem = String::new();
    h.reload(&mut problem).expect("reloaded");
    m.halt_held("restarting");
    m.halt_held("restarting");
    assert_eq!(h.shared.halts.load(Ordering::Acquire), 2);
}

/// Mirrors `idle_unload_review_test.zig:8  test "idle review: an unloading wake keeps its reason and never reaches the stub submit"`.
#[test]
fn idle_review_an_unloading_wake_keeps_its_reason_and_never_reaches_the_stub_submit() {
    let mut h = Harness::new();
    h.setup(3600);
    h.shared.gate_close.store(true, Ordering::Release);
    h.expire();
    assert!(h.shared.close_entered.wait_for(Duration::from_secs(2)));
    assert_eq!(h.manager().state(), State::Unloading);
    let why = h.manager().wake_reload();
    assert_eq!(why, wait_reason::UNLOADING_PROBLEM);
    assert_eq!(h.shared.opens.load(Ordering::Acquire), 0);
    assert_eq!(h.manager().state(), State::Unloading);
    h.shared.close_release.set();
    h.wait_unloaded(2000).expect("close completed");
    let mut problem = String::new();
    h.reload(&mut problem).expect("reloaded");
    assert_eq!(h.manager().state(), State::Resident);
}

/// Mirrors `idle_unload_review_test.zig:27  test "idle review: the ledger reads parked only once the close is done, never while a wake would be refused"`.
#[test]
fn idle_review_the_ledger_reads_parked_only_once_the_close_is_done() {
    let mut h = Harness::new();
    h.setup(3600);
    h.shared.gate_close.store(true, Ordering::Release);
    h.expire();
    assert!(h.shared.close_entered.wait_for(Duration::from_secs(2)));
    assert!(!h.shared.ledger_parked.load(Ordering::Acquire));
    let (_, parked) = h.manager().read_status_parked(&mut []);
    assert!(parked);
    h.shared.close_release.set();
    h.wait_unloaded(2000).expect("close completed");
    assert!(h.shared.ledger_parked.load(Ordering::Acquire));
    let mut problem = String::new();
    h.reload(&mut problem).expect("reloaded");
    assert!(!h.shared.ledger_parked.load(Ordering::Acquire));
}

/// Mirrors `idle_unload_review_test.zig:48  test "idle review: a reload keeps the chat template's thinking facts, which the engine does not report"`.
#[test]
fn idle_review_a_reload_keeps_the_chat_templates_thinking_facts() {
    let mut h = Harness::new();
    h.setup(3600);
    {
        let mut info = h.host().info_mut();
        info.thinking_applicable = true;
        info.thinking_switch = false;
    }
    h.expire();
    h.wait_unloaded(2000).expect("parked");
    let mut problem = String::new();
    h.reload(&mut problem).expect("reloaded");
    assert_eq!(h.manager().state(), State::Resident);
    assert!(!h.host().engine().info().thinking_applicable);
    let info = h.manager().read_info();
    assert!(info.thinking_applicable);
    assert!(!info.thinking_switch);
}

/// Mirrors `idle_unload_deadline_test.zig:106  test "idle reader: a real status lease blocks close and parked reads touch no engine"`.
#[test]
fn idle_reader_a_real_status_lease_blocks_close_and_parked_reads_touch_no_engine() {
    let mut h = Harness::new();
    h.setup(1);
    h.shared.gate_status.store(true, Ordering::Release);
    let m = Arc::clone(h.manager.as_ref().unwrap());
    let reader = std::thread::spawn(move || {
        let (status, parked) = m.read_status_parked(&mut []);
        (status, parked)
    });
    assert!(h.shared.status_entered.wait_for(Duration::from_secs(2)));
    h.sleep_ms(1200); // the idle window expires while the status reader holds the lifetime lock
    assert_eq!(h.shared.closes.load(Ordering::Acquire), 0);
    h.shared.status_release.set();
    let (status, parked) = reader.join().unwrap();
    assert!(!parked);
    assert!(status.warming);
    h.expire();
    h.wait_unloaded(2000).expect("parked");
    let (status, parked) = h.manager().read_status_parked(&mut []);
    assert!(parked);
    assert!(!status.warming);
    assert!(h.manager().read_memory(false).is_none());
    assert_eq!(h.shared.unsafe_reads.load(Ordering::Acquire), 0);
}

/// Mirrors `idle_unload_deadline_test.zig:137  test "idle reader: a request arriving before the stub wins the pending park"`.
#[test]
fn idle_reader_a_request_arriving_before_the_stub_wins_the_pending_park() {
    let mut h = Harness::new();
    h.setup(3600);
    {
        let m = h.manager();
        let mut s = m.inner.lock();
        s.state = State::Unloading;
    }
    h.manager().begin();
    assert_eq!(h.manager().state(), State::Resident);
    assert!(!h.manager().is_parked());
    let (status, parked) = h.manager().read_status_parked(&mut []);
    assert!(!parked);
    assert!(status.warming);
    assert_eq!(h.shared.unsafe_reads.load(Ordering::Acquire), 0);
    h.manager().end();
}

/// Mirrors `idle_unload_deadline_test.zig:53  test "idle deadline: a parked startup engine is never halted"`.
#[test]
fn idle_deadline_a_parked_startup_engine_is_never_halted() {
    let mut h = Harness::new();
    h.setup(3600);
    h.expire();
    h.wait_unloaded(2000).expect("parked");
    h.manager().begin();
    h.manager().halt_held("restarting");
    h.manager().end();
    assert_eq!(h.shared.halts.load(Ordering::Acquire), 0);
    assert_eq!(h.shared.unsafe_halts.load(Ordering::Acquire), 0);
}

/// Mirrors `idle_unload_deadline_test.zig:53  test "idle deadline: a
/// parked startup engine is never halted"`'s `loadingDrain` (called from
/// `serve.zig:558  test "idle deadline: a counted request waits for reload
/// before its drain halt on every cycle"`): a counted request waits for
/// reload before its drain halt on every cycle.
#[test]
fn idle_deadline_halt_waits_for_loading_to_publish_and_then_halts_once() {
    let mut h = Harness::new();
    h.setup(3600);
    for cycle in 0..2u32 {
        h.expire();
        h.wait_unloaded(2000).expect("parked");
        h.shared.gate_open.store(true, Ordering::Release);
        h.shared.reset_open_gate();
        let m = Arc::clone(h.manager.as_ref().unwrap());
        let reloader = std::thread::spawn(move || m.reload(&mut String::new()));
        assert!(h.shared.open_entered.wait_for(Duration::from_secs(2)));
        assert_eq!(h.manager().state(), State::Loading);
        let m2 = Arc::clone(h.manager.as_ref().unwrap());
        let (tx, rx) = mpsc::channel();
        let halter = std::thread::spawn(move || {
            m2.halt_held("restarting");
            let _ = tx.send(());
        });
        h.sleep_ms(50);
        assert!(rx.try_recv().is_err(), "the halt waits while loading");
        assert_eq!(h.shared.halts.load(Ordering::Acquire), cycle);
        h.shared.open_release.set();
        assert_eq!(reloader.join().unwrap(), Ok(()));
        halter.join().unwrap();
        let _ = rx.recv_timeout(Duration::from_secs(1));
        assert_eq!(h.shared.halts.load(Ordering::Acquire), cycle + 1);
        assert_eq!(h.shared.unsafe_halts.load(Ordering::Acquire), 0);
    }
}

/// Mirrors `idle_unload_carry_test.zig:211  test "idle carry: the merged wake helper keeps its failure reason in the caller arena"`.
#[test]
fn idle_carry_the_merged_wake_helper_keeps_its_failure_reason() {
    let mut h = Harness::new();
    h.setup(3600);
    h.expire();
    h.wait_unloaded(2000).expect("parked");
    h.shared.fail_open.store(true, Ordering::Release);
    let problem = h.manager().wake_reload();
    assert_eq!(problem, "the fake open failed");
    assert_eq!(h.manager().state(), State::Unloaded);
    h.shared.fail_open.store(false, Ordering::Release);
    assert_eq!(h.manager().wake_reload(), "");
    assert_eq!(h.manager().state(), State::Resident);
}

/// Mirrors `idle_unload_carry_test.zig:176  test "idle carry: a rejected recall candidate closes once and releases its cycle scratch"` (scratch N/A).
#[test]
fn idle_carry_a_rejected_recall_candidate_closes_once_and_leaves_the_manager_retryable() {
    let mut h = Harness::new();
    h.setup(3600);
    h.expire();
    h.wait_unloaded(2000).expect("parked");
    h.host().recall_ok.store(false, Ordering::Release);
    let mut problem = String::new();
    assert_eq!(h.reload(&mut problem), Err(ReloadError::ReloadFailed));
    assert_eq!(h.shared.candidate_closes.load(Ordering::Acquire), 1);
    assert_eq!(h.manager().state(), State::Unloaded);
    h.host().recall_ok.store(true, Ordering::Release);
    h.reload(&mut problem).expect("retry succeeds");
    assert_eq!(h.manager().state(), State::Resident);
}

/// Mirrors `idle_unload_carry_test.zig:126  test "idle carry: repeated null and throwing reopens release scratch and owned failure reasons"` (scratch N/A).
#[test]
fn idle_carry_repeated_null_and_throwing_reopens_stay_retryable() {
    let mut h = Harness::new();
    h.setup(3600);
    h.expire();
    h.wait_unloaded(2000).expect("parked");
    for i in 0..12 {
        h.shared.fail_open.store(i % 2 == 0, Ordering::Release);
        h.shared.null_open.store(i % 2 != 0, Ordering::Release);
        let mut problem = String::new();
        let got = h.reload(&mut problem);
        if i % 2 == 0 {
            assert_eq!(got, Err(ReloadError::EngineOpenFailed));
        } else {
            assert_eq!(got, Err(ReloadError::ReloadFailed));
            assert!(problem.contains("the engine could not reload"));
        }
        assert_eq!(h.manager().state(), State::Unloaded);
    }
    h.shared.fail_open.store(false, Ordering::Release);
    h.shared.null_open.store(false, Ordering::Release);
    let mut problem = String::new();
    h.reload(&mut problem).expect("retry succeeds");
}
