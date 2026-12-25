//! The lone driver: reclaiming the lane core's last stream between rounds,
//! the driver's fit rules, and a stream it hands back mid-reply.
//!
//! Port of `zig/src/core/lane_host_lone_test.zig`: all walks that fit the
//! port's fake backend. Skipped: the penalized-stream walk (Request carries no
//! `Penalties`/backend penalty slot) and the image opt-out walk (Request has
//! no `images` field).

use super::*;
use crate::backend::{Backend, Feed, FixedClock};
use crate::config::{Config, Cost, Model};
use crate::fake::Fake;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};
use tensorfold_engine::{Event, EventSink, Id, Info, Reason as ApiReason, Request as ApiRequest, Sampling};

const PROMPT: [u32; 8] = [3, 1, 4, 1, 5, 9, 2, 6];

fn drafted_config() -> Config {
    let costs: &'static [Cost] = Box::leak(
        (1..=16)
            .map(|w| Cost { width: w, ms: 5.0 + 0.8 * w as f64 })
            .collect::<Vec<_>>()
            .into_boxed_slice(),
    );
    Config::new(
        &Model {
            exact_width: 16,
            gpu_tokens: true,
            mtp: true,
            speculate: true,
            speculate_early: false,
            drafts: 4,
            window_costs: costs,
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
    .expect("the drafted config")
}

struct Boxed {
    inner: Arc<Mutex<BoxedInner>>,
}

#[derive(Default)]
struct BoxedInner {
    tokens: Vec<u32>,
    done: Option<ApiReason>,
    cached: Option<u32>,
    message: String,
}

impl Boxed {
    fn new() -> Boxed {
        Boxed {
            inner: Arc::new(Mutex::new(BoxedInner::default())),
        }
    }
    fn clone_boxed(&self) -> Boxed {
        Boxed {
            inner: Arc::clone(&self.inner),
        }
    }
    fn wait(&self) -> ApiReason {
        let until = Instant::now() + Duration::from_secs(30);
        loop {
            if let Some(r) = self.inner.lock().unwrap().done {
                return r;
            }
            assert!(Instant::now() < until, "ReplyNeverFinished");
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    fn tokens(&self) -> Vec<u32> {
        self.inner.lock().unwrap().tokens.clone()
    }
}

impl EventSink for Boxed {
    fn event(&mut self, _id: Id, e: Event<'_>) {
        let mut g = self.inner.lock().unwrap();
        match e {
            Event::Prefilled(c) => g.cached = Some(c),
            Event::Tokens(t) => g.tokens.extend_from_slice(t),
            Event::Finished(f) => {
                g.done = Some(f.reason);
                g.message = f.message;
            }
            _ => {}
        }
    }
}

/// The fake backend's pointer carried as a usize so the driver closure is
/// Send; the leaked backend outlives the host (the test-walk alias).
#[derive(Clone, Copy)]
struct Back(u64);
// Safety: the pointer is the leaked Fake owned by the core, used only by the
// lone driver on the engine thread at disjoint times from the core's step.
unsafe impl Send for Back {}

#[derive(Default)]
struct CtlInner {
    opened: u32,
    resumed: u32,
    commits: u32,
    pause_at: u32,
    paused: bool,
    go: bool,
    hold_open: bool,
    open: bool,
}

struct Ctl {
    inner: Mutex<CtlInner>,
    cv: Condvar,
}

impl Ctl {
    fn new() -> Ctl {
        Ctl {
            inner: Mutex::new(CtlInner::default()),
            cv: Condvar::new(),
        }
    }
    fn set(&self, f: impl FnOnce(&mut CtlInner)) {
        let mut g = self.inner.lock().unwrap();
        f(&mut g);
        self.cv.notify_all();
    }
    fn get(&self, f: impl FnOnce(&CtlInner) -> u32) -> u32 {
        f(&self.inner.lock().unwrap())
    }
    fn wait(&self, mut pred: impl FnMut(&CtlInner) -> bool) {
        let mut g = self.inner.lock().unwrap();
        let until = Instant::now() + Duration::from_secs(30);
        while !pred(&g) {
            let left = until.saturating_duration_since(Instant::now());
            assert!(!left.is_zero(), "GateNeverReached");
            let (ng, _) = self.cv.wait_timeout(g, left).unwrap();
            g = ng;
        }
    }
}

fn driver(back: Back, ctl: Arc<Ctl>) -> LoneDriver {
    LoneDriver {
        sampled: false,
        plain: false,
        logprobs: false,
        structures: false,
        images: true,
        min_budget: 0,
        resumes: true,
        run: Box::new(move |s, hooks| {
            // Safety: the leaked fake backend, used alone while the lone
            // driver holds the stream.
            let be = unsafe { &mut *(back.0 as *mut Fake) } as &mut dyn Backend;
            if !hooks.resumed {
                ctl.wait(|c| !c.hold_open || c.open);
                ctl.set(|c| c.opened += 1);
                // Safety: the job's live stream pointer.
                if let Err(e) = unsafe { be.opening(s) } {
                    return Err(match e {
                        crate::Error::Cancelled => LoneFailure::Cancelled,
                        other => LoneFailure::Failed(other.to_string()),
                    });
                }
                (hooks.committed)();
                // Safety: the live stream; the first token is its last committed.
                unsafe {
                    let stream = &mut *s;
                    stream.pending = stream.emitted().last().copied();
                    stream.cache_len = stream.prompt_len as u64;
                }
                return Ok(true);
            }
            ctl.set(|c| c.resumed += 1);
            loop {
                // Safety: the live stream.
                if unsafe { (*s).finished } {
                    break;
                }
                if (hooks.yield_now)() {
                    return Ok(true);
                }
                // Safety: the live stream's pending token and cache length.
                let (pending, len) = unsafe {
                    let stream = &mut *s;
                    stream.cache_len += 1;
                    (stream.pending.expect("a resumed stream holds its pending token"), stream.cache_len)
                };
                let handle = be
                    .queue(s, Feed::Value(pending), len)
                    .map_err(|e| LoneFailure::Failed(e.to_string()))?;
                let token = be
                    .read(handle)
                    .map_err(|e| LoneFailure::Failed(e.to_string()))?;
                // Safety: the live stream.
                unsafe {
                    let stream = &mut *s;
                    stream.commit(&[token], &[]).map_err(|e| LoneFailure::Failed(e.to_string()))?;
                    stream.pending = Some(token);
                }
                (hooks.committed)();
                let pause = {
                    let mut g = ctl.inner.lock().unwrap();
                    g.commits += 1;
                    let pause = g.pause_at > 0 && g.commits == g.pause_at;
                    if pause {
                        g.paused = true;
                        ctl.cv.notify_all();
                        while !g.go {
                            g = ctl.cv.wait(g).unwrap();
                        }
                    }
                    pause
                };
                let _ = pause;
            }
            be.release(s);
            Ok(false)
        }),
    }
}

fn leak_request(r: ApiRequest<'static>) -> &'static ApiRequest<'static> {
    Box::leak(Box::new(r))
}

fn prompt() -> &'static [u32] {
    Box::leak(PROMPT.to_vec().into_boxed_slice())
}

struct Runs {
    opened: u32,
    resumed: u32,
}

fn serve_with(
    request: ApiRequest<'static>,
    resumes: bool,
    plain: bool,
    pause_at: u32,
) -> (Runs, Vec<u32>) {
    let cfg: &'static Config = Box::leak(Box::new(drafted_config()));
    let fake: &'static mut Fake = Box::leak(Box::new(Fake::new()));
    let back = Back(fake as *mut Fake as u64);
    let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
    let core = crate::engine::Engine::init(cfg, fake, clock);
    let ctl = Arc::new(Ctl::new());
    ctl.set(|c| c.pause_at = pause_at);
    let mut d = driver(back, ctl.clone());
    d.resumes = resumes;
    d.plain = plain;
    let host = LaneHost::new(core, Info { lanes: 2, ..Info::default() })
        .with_lone(d)
        .start();
    let boxed = Boxed::new();
    let r = leak_request(request);
    host.submit(1, Box::new(ApiRequest { ..clone_request(r) }), Box::new(boxed.clone_boxed()))
        .expect("the queue");
    assert_eq!(ApiReason::Length, boxed.wait());
    let runs = Runs {
        opened: ctl.get(|c| c.opened),
        resumed: ctl.get(|c| c.resumed),
    };
    host.stop();
    // Verify every token is the fake's rule after the prompt and before it.
    let mut history = request_prompt(r).to_vec();
    let out = boxed.tokens();
    for &t in &out {
        assert_eq!(crate::fake::next(&history, None, history.len() as u64), t);
        history.push(t);
    }
    assert_eq!(history.len() - request_prompt(r).len(), r.max_tokens as usize);
    (runs, out)
}

fn request_prompt(r: &'static ApiRequest<'static>) -> &'static [u32] {
    r.prompt
}

fn clone_request(r: &'static ApiRequest<'static>) -> ApiRequest<'static> {
    ApiRequest {
        prompt: r.prompt,
        max_tokens: r.max_tokens,
        eos: r.eos,
        drafts: r.drafts,
        background: r.background,
        sampling: r.sampling,
        ..ApiRequest::default()
    }
}

fn serve(request: ApiRequest<'static>, resumes: bool) -> (Runs, Vec<u32>) {
    serve_with(request, resumes, false, 0)
}

/// Upstream: `lane_host_lone_test.zig:187  test "the lane core's last stream
/// goes back to the lone driver, its tokens served once each, in order"`.
#[test]
fn the_lane_cores_last_stream_goes_back_to_the_lone_driver() {
    let (runs, out) = serve(
        ApiRequest {
            prompt: prompt(),
            max_tokens: 24,
            ..ApiRequest::default()
        },
        true,
    );
    assert_eq!(1, runs.opened);
    assert_eq!(1, runs.resumed);
    assert_eq!(24, out.len());
}

/// Upstream: `lane_host_lone_test.zig:193  test "a stream the lone driver
/// does not take stays in the lane core to its end"`.
#[test]
fn a_stream_the_lone_driver_does_not_take_stays_in_the_lane_core() {
    let (runs, out) = serve(
        ApiRequest {
            prompt: prompt(),
            max_tokens: 24,
            drafts: false,
            ..ApiRequest::default()
        },
        true,
    );
    assert_eq!(0, runs.opened);
    assert_eq!(0, runs.resumed);
    assert_eq!(24, out.len());
}

/// Upstream: `lane_host_lone_test.zig:207  test "a lone driver that takes
/// plain streams opens one with drafts off"`.
#[test]
fn a_lone_driver_that_takes_plain_streams_opens_one_with_drafts_off() {
    let (runs, out) = serve_with(
        ApiRequest {
            prompt: prompt(),
            max_tokens: 24,
            drafts: false,
            ..ApiRequest::default()
        },
        false,
        true,
        0,
    );
    assert_eq!(1, runs.opened);
    assert_eq!(0, runs.resumed);
    assert_eq!(24, out.len());
}

/// Upstream: `lane_host_lone_test.zig:215  test "a lone driver that only opens
/// streams never gets the lane core's last stream back"`.
#[test]
fn a_lone_driver_that_only_opens_never_gets_the_last_stream_back() {
    let (runs, out) = serve(
        ApiRequest {
            prompt: prompt(),
            max_tokens: 24,
            ..ApiRequest::default()
        },
        false,
    );
    assert_eq!(1, runs.opened);
    assert_eq!(0, runs.resumed);
    assert_eq!(24, out.len());
}

/// Upstream: `lane_host_lone_test.zig:450  test "lone driver: a stream it
/// hands back after tokens of its own goes on from them, as its solo run"`.
#[test]
fn a_stream_the_lone_driver_hands_back_mid_reply_goes_on_from_its_tokens() {
    let cfg: &'static Config = Box::leak(Box::new(drafted_config()));
    let fake: &'static mut Fake = Box::leak(Box::new(Fake::new()));
    let back = Back(fake as *mut Fake as u64);
    let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
    let core = crate::engine::Engine::init(cfg, fake, clock);
    let ctl = Arc::new(Ctl::new());
    ctl.set(|c| c.pause_at = 5);
    let host = LaneHost::new(core, Info { lanes: 2, ..Info::default() })
        .with_lone(driver(back, ctl.clone()))
        .start();
    let a = Boxed::new();
    let b = Boxed::new();
    let ra = leak_request(ApiRequest {
        prompt: prompt(),
        max_tokens: 60,
        ..ApiRequest::default()
    });
    let rb = leak_request(ApiRequest {
        prompt: prompt(),
        max_tokens: 24,
        ..ApiRequest::default()
    });
    host.submit(1, Box::new(clone_request(ra)), Box::new(a.clone_boxed()))
        .expect("the queue");
    ctl.wait(|c| c.paused);
    host.submit(2, Box::new(clone_request(rb)), Box::new(b.clone_boxed()))
        .expect("the queue");
    ctl.set(|c| c.go = true);
    assert_eq!(ApiReason::Length, a.wait());
    assert_eq!(ApiReason::Length, b.wait());
    assert!(ctl.get(|c| c.resumed) >= 1 && ctl.get(|c| c.commits) >= 5);
    for (r, got) in [(ra, a.tokens()), (rb, b.tokens())] {
        let mut history = r.prompt.to_vec();
        for t in &got {
            assert_eq!(crate::fake::next(&history, None, history.len() as u64), *t);
            history.push(*t);
        }
        assert_eq!(r.max_tokens as usize, got.len());
    }
    host.stop();
}

/// Upstream's `takes` rule (`lane_host_lone.zig:15`): a lone driver's options
/// decide which requests it opens, and a scoped request stays in the core.
#[test]
fn lone_takes_matches_the_drivers_options() {
    let host = LaneHost::test_host(1);
    host.set_lone(LoneDriver {
        sampled: false,
        plain: false,
        logprobs: false,
        structures: false,
        images: true,
        min_budget: 0,
        resumes: false,
        run: Box::new(|_, _| Ok(false)),
    });
    let p = prompt();
    let mut job = host.test_job(
        1,
        Box::new(ApiRequest {
            prompt: p,
            max_tokens: 4,
            ..ApiRequest::default()
        }),
    );
    assert!(lone_takes(&host, &job.lock().unwrap()));

    // sampled refused unless the driver drives samples
    job = host.test_job(
        2,
        Box::new(ApiRequest {
            prompt: p,
            max_tokens: 4,
            sampling: Some(Sampling {
                temperature: 0.7,
                ..Sampling::default()
            }),
            ..ApiRequest::default()
        }),
    );
    assert!(!lone_takes(&host, &job.lock().unwrap()));

    // drafts off refused unless plain
    job = host.test_job(
        3,
        Box::new(ApiRequest {
            prompt: p,
            max_tokens: 4,
            drafts: false,
            ..ApiRequest::default()
        }),
    );
    assert!(!lone_takes(&host, &job.lock().unwrap()));

    // scoped refused
    job = host.test_job(
        4,
        Box::new(ApiRequest {
            prompt: p,
            max_tokens: 4,
            scope: 1,
            ..ApiRequest::default()
        }),
    );
    assert!(!lone_takes(&host, &job.lock().unwrap()));

    // thinking budget needs a driver min_budget below it
    job = host.test_job(
        5,
        Box::new(ApiRequest {
            prompt: p,
            max_tokens: 4,
            think_budget: 16,
            ..ApiRequest::default()
        }),
    );
    assert!(!lone_takes(&host, &job.lock().unwrap()));
    host.set_lone(LoneDriver {
        sampled: true,
        plain: true,
        logprobs: false,
        structures: false,
        images: true,
        min_budget: 8,
        resumes: false,
        run: Box::new(|_, _| Ok(false)),
    });
    let mut sampled = host.test_job(
        6,
        Box::new(ApiRequest {
            prompt: p,
            max_tokens: 4,
            sampling: Some(Sampling {
                temperature: 0.7,
                ..Sampling::default()
            }),
            think_budget: 16,
            ..ApiRequest::default()
        }),
    );
    assert!(lone_takes(&host, &sampled.lock().unwrap()));
    sampled = host.test_job(
        7,
        Box::new(ApiRequest {
            prompt: p,
            max_tokens: 4,
            logprobs: Some(1),
            ..ApiRequest::default()
        }),
    );
    assert!(!lone_takes(&host, &sampled.lock().unwrap()));
    // prompt logprob rows stay in the lane core too
    job = host.test_job(
        8,
        Box::new(ApiRequest {
            prompt: p,
            max_tokens: 4,
            prompt_logprobs: Some(1),
            ..ApiRequest::default()
        }),
    );
    assert!(!lone_takes(&host, &job.lock().unwrap()));
}


/// Upstream: `lane_host_lone_test.zig:219  test "halt fails a request in the
/// lone driver's prompt pass with the reason"`.
#[test]
fn halt_fails_a_request_in_the_lone_drivers_prompt_pass_with_the_reason() {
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
    let back = Back(fake as *mut Fake as u64);
    let releases = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    {
        let releases = Arc::clone(&releases);
        fake.release_hook = Some(Box::new(move || {
            releases.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }));
    }
    let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
    let core = crate::engine::Engine::init(cfg, fake, clock);
    // The driver holds its prompt pass until the halt is requested; the pass
    // then finds the host closing, fails opening with Cancelled and releases
    // the stream once.
    struct Held {
        entered: Arc<(Mutex<bool>, Condvar)>,
        go: Arc<(Mutex<bool>, Condvar)>,
    }
    fn wait_flag(gate: &(Mutex<bool>, Condvar), want: bool) {
        let mut g = gate.0.lock().unwrap();
        while *g != want {
            g = gate.1.wait(g).unwrap();
        }
    }
    let entered = Arc::new((Mutex::new(false), Condvar::new()));
    let go = Arc::new((Mutex::new(false), Condvar::new()));
    let held = Held {
        entered: Arc::clone(&entered),
        go: Arc::clone(&go),
    };
    let host = LaneHost::new(core, Info { lanes: 2, ..Info::default() })
        .with_lone(LoneDriver {
            sampled: false,
            plain: false,
            logprobs: false,
            structures: false,
            images: true,
            min_budget: 0,
            resumes: false,
            run: Box::new(move |s, _hooks| {
                {
                    let mut g = held.entered.0.lock().unwrap();
                    *g = true;
                    held.entered.1.notify_all();
                }
                wait_flag(&held.go, true);
                // Safety: the leaked fake backend, used alone while the lone
                // driver holds the live stream.
                let be = unsafe { &mut *(back.0 as *mut Fake) } as &mut dyn Backend;
                // Safety: the job's live stream pointer.
                match unsafe { be.opening(s) } {
                    Ok(_) => Err(LoneFailure::Failed("not cancelled".into())),
                    Err(crate::Error::Cancelled) => Err(LoneFailure::Cancelled),
                    Err(e) => Err(LoneFailure::Failed(e.to_string())),
                }
            }),
        })
        .start();
    let boxed = Boxed::new();
    let request = leak_request(ApiRequest {
        prompt: prompt(),
        max_tokens: 24,
        ..ApiRequest::default()
    });
    host.submit(1, Box::new(clone_request(request)), Box::new(boxed.clone_boxed()))
        .expect("the queue");
    wait_flag(&entered, true);
    let halter = {
        let host = Arc::clone(&host);
        std::thread::spawn(move || host.halt("server restarting: retry shortly"))
    };
    let until = Instant::now() + Duration::from_secs(30);
    while host.halt_reason().is_none() {
        assert!(Instant::now() < until, "HaltNeverRecorded");
        std::thread::sleep(Duration::from_millis(1));
    }
    {
        let mut g = go.0.lock().unwrap();
        *g = true;
        go.1.notify_all();
    }
    halter.join().expect("the halter thread");
    assert_eq!(Some(ApiReason::Failed), boxed.inner.lock().unwrap().done);
    assert_eq!("server restarting: retry shortly", boxed.inner.lock().unwrap().message);
    assert_eq!(0, boxed.tokens().len());
    // Safety: halt joined the engine thread; the pointer is the leaked fake.
    assert_eq!(0, unsafe { &*(back.0 as *const Fake) }.lanes_count());
    assert_eq!(1, releases.load(std::sync::atomic::Ordering::SeqCst));
    host.stop();
}

/// The gated verify's state: a shared round waits at the gate.
struct Gate {
    inner: Mutex<GateInner>,
    cv: Condvar,
}

#[derive(Default)]
struct GateInner {
    held: bool,
    open: bool,
}

impl Gate {
    fn new() -> Gate {
        Gate {
            inner: Mutex::new(GateInner::default()),
            cv: Condvar::new(),
        }
    }
    fn set(&self, f: impl FnOnce(&mut GateInner)) {
        let mut g = self.inner.lock().unwrap();
        f(&mut g);
        self.cv.notify_all();
    }
    fn wait(&self, mut pred: impl FnMut(&GateInner) -> bool, name: &str) {
        let mut g = self.inner.lock().unwrap();
        let until = Instant::now() + Duration::from_secs(60);
        while !pred(&g) {
            let left = until.saturating_duration_since(Instant::now());
            assert!(!left.is_zero(), "{name}");
            let (ng, _) = self.cv.wait_timeout(g, left).unwrap();
            g = ng;
        }
    }
}

struct LogBox {
    inner: Arc<Mutex<LogInner>>,
}

struct LogInner {
    seq: Arc<std::sync::atomic::AtomicUsize>,
    host: Option<Arc<LaneHost>>,
    peer_id: Option<Id>,
    peer_at_first: Option<u64>,
    peer_at_finish: Option<u64>,
    order: usize,
    tokens: Vec<u32>,
    events: Vec<usize>,
    stats: Stats,
    done: Option<ApiReason>,
}

impl LogBox {
    fn new(
        seq: &Arc<std::sync::atomic::AtomicUsize>,
        host: Option<Arc<LaneHost>>,
        peer_id: Option<Id>,
    ) -> LogBox {
        LogBox {
            inner: Arc::new(Mutex::new(LogInner {
                seq: Arc::clone(seq),
                host,
                peer_id,
                peer_at_first: None,
                peer_at_finish: None,
                order: 0,
                tokens: Vec::new(),
                events: Vec::new(),
                stats: Stats::default(),
                done: None,
            })),
        }
    }
    fn clone_boxed(&self) -> LogBox {
        LogBox { inner: Arc::clone(&self.inner) }
    }
    fn peer_rounds(g: &LogInner) -> Option<u64> {
        let host = g.host.as_ref()?;
        let id = g.peer_id?;
        let shared = host.lock();
        for j in &shared.admitted {
            // The sink fires under its own job's lock (lane_host's deliver);
            // skip that job so the peer's lock can be read.
            let Ok(j) = j.try_lock() else { continue };
            if j.id == id {
                return j.stream.as_ref().map(|s| s.rounds);
            }
        }
        None
    }
    fn wait(&self) -> ApiReason {
        let until = Instant::now() + Duration::from_secs(60);
        loop {
            if let Some(r) = self.inner.lock().unwrap().done {
                return r;
            }
            assert!(Instant::now() < until, "ReplyNeverFinished");
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    fn tokens(&self) -> Vec<u32> {
        self.inner.lock().unwrap().tokens.clone()
    }
    fn stats(&self) -> Stats {
        self.inner.lock().unwrap().stats.clone()
    }
    fn order(&self) -> usize {
        self.inner.lock().unwrap().order
    }
    fn events(&self) -> Vec<usize> {
        self.inner.lock().unwrap().events.clone()
    }
    fn peer_at_first(&self) -> Option<u64> {
        self.inner.lock().unwrap().peer_at_first
    }
    fn peer_at_finish(&self) -> Option<u64> {
        self.inner.lock().unwrap().peer_at_finish
    }
}

impl EventSink for LogBox {
    fn event(&mut self, _id: Id, e: Event<'_>) {
        let mut g = self.inner.lock().unwrap();
        match e {
            Event::Tokens(t) => {
                if g.peer_at_first.is_none() {
                    g.peer_at_first = Self::peer_rounds(&g);
                }
                g.tokens.extend_from_slice(t);
                g.events.push(t.len());
            }
            Event::Finished(f) => {
                g.peer_at_finish = Self::peer_rounds(&g);
                g.done = Some(f.reason);
                g.stats = f.stats;
                g.order = g.seq.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            }
            _ => {}
        }
    }
}

fn expect_rule(request: &ApiRequest<'_>, got: &[u32]) {
    let mut history = request.prompt.to_vec();
    for &t in got {
        assert_eq!(crate::fake::next(&history, None, history.len() as u64), t);
        history.push(t);
    }
    assert_eq!(request.max_tokens as usize, got.len());
}

fn expect_solo(request: &'static ApiRequest<'static>, got: &[u32]) {
    let (_, solo) = serve_with(clone_request(request), true, false, 0);
    assert_eq!(solo, got);
}

/// Upstream: `lane_host_lone_test.zig:322  test "lone driver: a third tiny
/// prompt at two lanes starts within two rounds and shares later rounds"`.
#[test]
fn lone_driver_a_third_tiny_prompt_at_two_lanes_starts_within_two_rounds_and_shares_later_rounds() {
    let cfg: &'static Config = Box::leak(Box::new(drafted_config()));
    let fake: &'static mut Fake = Box::leak(Box::new(Fake::new()));
    let back = Back(fake as *mut Fake as u64);
    let gate = Arc::new(Gate::new());
    {
        let gate = Arc::clone(&gate);
        // Upstream wraps the backend's verify: a shared round (2+ windows)
        // waits at the gate until opened.
        fake.verify_hook = Some(Box::new(move |windows| {
            if windows >= 2 {
                let mut g = gate.inner.lock().unwrap();
                if !g.open {
                    g.held = true;
                    gate.cv.notify_all();
                    while !g.open {
                        g = gate.cv.wait(g).unwrap();
                    }
                }
            }
        }));
    }
    let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
    let core = crate::engine::Engine::init(cfg, fake, clock);
    let ctl = Arc::new(Ctl::new());
    ctl.set(|c| c.hold_open = true);
    let host = LaneHost::new(core, Info { lanes: 2, ..Info::default() })
        .with_lone(driver(back, Arc::clone(&ctl)))
        .start();

    let seq = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let a = LogBox::new(&seq, Some(Arc::clone(&host)), Some(2));
    let b = LogBox::new(&seq, None, None);
    let c = LogBox::new(&seq, Some(Arc::clone(&host)), Some(2));
    let d = LogBox::new(&seq, None, None);
    let ra = leak_request(ApiRequest { prompt: prompt(), max_tokens: 200, ..ApiRequest::default() });
    let rb = leak_request(ApiRequest { prompt: prompt(), max_tokens: 400, ..ApiRequest::default() });
    let rc = leak_request(ApiRequest { prompt: prompt(), max_tokens: 24, ..ApiRequest::default() });
    let rd = leak_request(ApiRequest { prompt: prompt(), max_tokens: 8, ..ApiRequest::default() });
    host.submit(1, Box::new(clone_request(ra)), Box::new(a.clone_boxed())).expect("the queue");
    host.submit(2, Box::new(clone_request(rb)), Box::new(b.clone_boxed())).expect("the queue");
    host.submit(3, Box::new(clone_request(rc)), Box::new(c.clone_boxed())).expect("the queue");
    ctl.set(|c| c.open = true);

    // A and B's first shared round waits at the gate: both lanes held, C
    // queued alone.
    gate.wait(|g| g.held, "GateNeverReached");
    {
        let shared = host.lock();
        assert_eq!(1, shared.queued.len());
        let j = shared.queued[0].lock().unwrap();
        assert_eq!(3, j.id);
        assert_eq!(tensorfold_core::wait_reason::Wait::EngineBusy, j.wait_reason);
    }
    // A fourth request joins behind C and must not pass it.
    host.submit(4, Box::new(clone_request(rd)), Box::new(d.clone_boxed())).expect("the queue");
    {
        let shared = host.lock();
        assert_eq!(2, shared.queued.len());
        assert_eq!(3, shared.queued[0].lock().unwrap().id);
        assert_eq!(4, shared.queued[1].lock().unwrap().id);
    }
    gate.set(|g| g.open = true);
    assert_eq!(ApiReason::Length, a.wait());
    assert_eq!(ApiReason::Length, c.wait());
    assert_eq!(ApiReason::Length, d.wait());
    assert_eq!(ApiReason::Length, b.wait());
    let cs = c.stats();
    assert!(cs.queued_seconds > 0.0);
    assert!(cs.rounds > 0);
    assert!(c.order() < d.order());

    // Survivor rounds are global scheduling evidence: C must neither wait past
    // two rounds nor be skipped thereafter.
    let (a_finish, c_first, c_finish) = (
        a.peer_at_finish().expect("A's peer rounds at finish"),
        c.peer_at_first().expect("C's peer rounds at first token"),
        c.peer_at_finish().expect("C's peer rounds at finish"),
    );
    let rounds_to_first = c_first - a_finish;
    assert!(rounds_to_first <= 2, "rounds_to_first {rounds_to_first}");
    let survivor_rounds = c_finish - c_first;
    assert!(survivor_rounds <= cs.rounds + 1);
    let c_tokens = c.tokens();
    assert!(cs.rounds <= 2 * c_tokens.len() as u64 + 2);

    expect_rule(rc, &c_tokens);
    assert!(c.events().len() >= 2);
    let (at, bt, dt) = (a.tokens(), b.tokens(), d.tokens());
    for (req, got) in [(ra, &at), (rb, &bt), (rd, &dt)] {
        expect_rule(req, got);
    }
    for (req, got) in [(ra, &at), (rb, &bt), (rc, &c_tokens), (rd, &dt)] {
        expect_solo(req, got);
    }
    host.stop();
}
