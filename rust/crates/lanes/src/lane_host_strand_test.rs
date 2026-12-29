//! Requests that end without finishing, 200 in a row down each path: every
//! lane, page and slot comes back.
//!
//! Port of `zig/src/core/lane_host_strand_test.zig` (600 lines, 6 tests at
//! `:504`, `:513`, `:550`, `:560`, `:573`, `:583`). Labelled adaptations:
//! the backend wrapper is a Rust `Backend` delegating to `Fake` (upstream
//! copies the vtable) and owns the page reservations around prefill/release;
//! the host's paged ledger is wired through `ByteLedger::from_pages` over a
//! shared `CountedPool` view of the test pool (the pool's own page gate stands
//! in for upstream's raw `pool.ledger` want closure, no reclaim stores are
//! joined in this walk); the server `Ledger` read is a capture `LoadProducer`
//! like the existing `lane_host_load_test`; the allocator OOM gate for `busy`
//! is the host's refusing weight restore (the only safe `Busy` seam); the
//! health source is the safe `with_health` closure; stale is set on the
//! host's crate-visible atomic; the event box holds a `Weak<LaneHost>` to
//! cancel at the first token instead of upstream's engine value.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::Duration;

use tensorfold_core::kv_ledger::{CountedPool, Pages as LedgerPages};
use tensorfold_core::load_ledger::{Capacity, LoadProducer, Mode, Pool as LoadPool, Requests};
use tensorfold_core::memory_pressure::{Governor, Level, Log, Source};
use tensorfold_core::kv_pool::{Layout, Lease, Pool as KvPool};

use crate::backend::{
    Backend, Begun, DecideError, DraftRequest, Feed, Features, FixedClock, Piece, Verified, Window,
};
use crate::config::{Config, Model};
use crate::fake::Fake;
use crate::lane_activity::WeightRelease;
use crate::lane_host::LaneHost;
use crate::lane_host_ledger::ByteLedger;
use crate::stream::{Held, Stream};
use crate::Error;
use tensorfold_engine::{
    Engine as _, Event, EventSink, Feature, Id, Info, Reason, Request, Span, SubmitError,
};

const RUNS: usize = 200;
const LANES_N: u32 = 2;
const POOL_PAGES: usize = 8192;
const LONG_REPLY: u32 = 4096; // pages(8 + 4096 + 1) = 1027: fits the pool twice over
const HUGE_REPLY: u32 = 40000; // pages(8 + 40000 + 1) = 10003: more than the whole pool
const LAYOUT: Layout = Layout {
    fixed_bytes: 0,
    token_bytes: 1,
    page_tokens: 4,
    snap_bytes: 1,
    run_bytes: 0,
    full_layers: 0,
    window: None,
};
const WINDOW: u64 = 1;
const PAUSE_WORD: u32 = 2; // a prompt starting with it pauses in its prompt pass

static PROMPT: [u32; 8] = [3, 1, 4, 1, 5, 9, 2, 6];
static PAUSED_PROMPT: [u32; 8] = [PAUSE_WORD, 7, 1, 8, 2, 8, 1, 8];
static BAD_SPANS: [Span; 1] = [Span { start: 3, end: 1 }];

fn plain_request() -> Request<'static> {
    Request {
        prompt: &PROMPT,
        max_tokens: 12,
        ..Request::default()
    }
}
fn running_request() -> Request<'static> {
    Request {
        prompt: &PROMPT,
        max_tokens: LONG_REPLY,
        ..Request::default()
    }
}
fn huge_request() -> Request<'static> {
    Request {
        prompt: &PROMPT,
        max_tokens: HUGE_REPLY,
        ..Request::default()
    }
}
fn holder_request() -> Request<'static> {
    Request {
        prompt: &PAUSED_PROMPT,
        max_tokens: LONG_REPLY,
        ..Request::default()
    }
}
fn spanned_request() -> Request<'static> {
    Request {
        prompt: &PROMPT,
        max_tokens: 12,
        decode_spans: &BAD_SPANS,
        ..Request::default()
    }
}

/// A backend's page pool actor: a stream's lease at its prefill, back at its
/// release. The core `Pool` is not `Send` (its reclaim chain and retire credit
/// are single-threaded), so a safe command thread owns it and the test/driver
/// reach its counts through channels (labelled port adaptation; no unsafe).
enum PoolCmd {
    Take {
        key: usize,
        need: usize,
        reply: std::sync::mpsc::Sender<bool>,
    },
    Give {
        key: usize,
        reply: std::sync::mpsc::Sender<()>,
    },
    Census {
        reply: std::sync::mpsc::Sender<(usize, tensorfold_core::kv_pool::Census)>,
    },
    Idle {
        reply: std::sync::mpsc::Sender<bool>,
    },
    Pages {
        reply: std::sync::mpsc::Sender<LedgerPages>,
    },
}

struct PoolActor {
    tx: Mutex<std::sync::mpsc::Sender<PoolCmd>>,
}

impl PoolActor {
    fn start() -> Arc<PoolActor> {
        let (tx, rx) = std::sync::mpsc::channel::<PoolCmd>();
        std::thread::spawn(move || {
            let mut pool = KvPool::init(POOL_PAGES, 4);
            let mut leases: HashMap<usize, Lease> = HashMap::new();
            while let Ok(cmd) = rx.recv() {
                match cmd {
                    PoolCmd::Take { key, need, reply } => {
                        if leases.contains_key(&key) {
                            let _ = reply.send(true);
                            continue;
                        }
                        let mut l = Lease::default();
                        if pool.promise(&mut l, need).is_err() {
                            let _ = reply.send(false);
                            continue;
                        }
                        if pool.cover(&mut l, need, None).is_err() {
                            pool.finish(&mut l);
                            let _ = reply.send(false);
                            continue;
                        }
                        leases.insert(key, l);
                        let _ = reply.send(true);
                    }
                    PoolCmd::Give { key, reply } => {
                        if let Some(mut l) = leases.remove(&key) {
                            pool.finish(&mut l);
                        }
                        let _ = reply.send(());
                    }
                    PoolCmd::Census { reply } => {
                        let _ = reply.send((leases.len(), pool.census()));
                    }
                    PoolCmd::Idle { reply } => {
                        let _ = reply.send(pool.idle());
                    }
                    PoolCmd::Pages { reply } => {
                        let _ = reply.send(LedgerPages {
                            total: pool.total(),
                            available: pool.available(),
                            reclaimable: pool.reclaimable(),
                            unit: pool.unit(),
                        });
                    }
                }
            }
        });
        Arc::new(PoolActor {
            tx: Mutex::new(tx),
        })
    }

    fn take(&self, key: usize, need: usize) -> bool {
        let (tx, rx) = std::sync::mpsc::channel();
        self.tx
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .send(PoolCmd::Take {
                key,
                need,
                reply: tx,
            })
            .expect("the pool thread lives");
        rx.recv().expect("the pool answers")
    }
    fn give(&self, key: usize) {
        let (tx, rx) = std::sync::mpsc::channel();
        self.tx
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .send(PoolCmd::Give { key, reply: tx })
            .expect("the pool thread lives");
        rx.recv().expect("the pool answers");
    }
    fn census(&self) -> (usize, tensorfold_core::kv_pool::Census) {
        let (tx, rx) = std::sync::mpsc::channel();
        self.tx
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .send(PoolCmd::Census { reply: tx })
            .expect("the pool thread lives");
        rx.recv().expect("the pool answers")
    }
    fn idle(&self) -> bool {
        let (tx, rx) = std::sync::mpsc::channel();
        self.tx
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .send(PoolCmd::Idle { reply: tx })
            .expect("the pool thread lives");
        rx.recv().expect("the pool answers")
    }
    fn pages(&self) -> LedgerPages {
        let (tx, rx) = std::sync::mpsc::channel();
        self.tx
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .send(PoolCmd::Pages { reply: tx })
            .expect("the pool thread lives");
        rx.recv().expect("the pool answers")
    }
}

struct PageCount(Arc<PoolActor>);

impl CountedPool for PageCount {
    fn read(&self) -> LedgerPages {
        self.0.pages()
    }
    fn detach(&mut self) {}
}

const MODE_SERVE: u8 = 0;
const MODE_CANCEL_PROMPT: u8 = 1;
const MODE_FAIL_PROMPT: u8 = 2;

struct DriverShared {
    mode: AtomicU8,
    id: AtomicU64,
    engine: Mutex<Option<Weak<LaneHost>>>,
    pages: Arc<PoolActor>,
    lanes: Mutex<HashSet<usize>>,
    rounds: AtomicU64,
    fail_round: AtomicU64,
}

impl DriverShared {
    fn mode(&self) -> u8 {
        self.mode.load(Ordering::Acquire)
    }
    fn set_mode(&self, m: u8) {
        self.mode.store(m, Ordering::Release);
    }
    fn reserve(&self, s: *mut Stream<'_>) -> Result<(), Error> {
        // Safety: the engine's live stream pointer.
        let (prompt_len, max_new) = unsafe { ((*s).prompt_len as u64, u64::from((*s).max_new)) };
        let need = LAYOUT.need(prompt_len, max_new, WINDOW);
        if self.pages.take(s as usize, need) {
            Ok(())
        } else {
            Err(Error::LaneMemory)
        }
    }
    fn prefilled(&self, s: *mut Stream<'_>) {
        self.lanes.lock().unwrap_or_else(|e| e.into_inner()).insert(s as usize);
    }
}

/// The fake target wrapped with the prompt/round failure injections and the
/// pool reservation hook (upstream's `Driver` vtable copy + fake `reserve`).
struct Driver {
    inner: Fake,
    shared: Arc<DriverShared>,
}

impl Driver {
    fn gpu_failed() -> Error {
        Error::Backend("GpuFailed".into())
    }
}

impl Backend for Driver {
    fn prefill(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        self.shared.reserve(s)?;
        self.inner.prefill(s)?;
        self.shared.prefilled(s);
        if self.shared.mode() == MODE_FAIL_PROMPT {
            return Err(Self::gpu_failed());
        }
        Ok(())
    }

    fn prefill_step(&mut self, s: *mut Stream<'_>, max_rows: u32) -> Result<Option<bool>, Error> {
        self.shared.reserve(s)?;
        let stepped = self.inner.has_fill_step();
        let done = self.inner.prefill_step(s, max_rows)?;
        if stepped && done.is_some() {
            self.shared.prefilled(s);
        }
        if self.shared.mode() == MODE_FAIL_PROMPT && done.is_some() {
            return Err(Self::gpu_failed());
        }
        Ok(done)
    }

    fn verify(&mut self, windows: &[Window<'_>], out: &mut [Verified<'_>]) -> Result<(), Error> {
        let round = self.shared.rounds.fetch_add(1, Ordering::AcqRel) + 1;
        let target = self.shared.fail_round.load(Ordering::Acquire);
        if target != 0 && round == target {
            return Err(Self::gpu_failed());
        }
        self.inner.verify(windows, out)
    }

    fn release(&mut self, s: *mut Stream<'_>) {
        self.shared
            .lanes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&(s as usize));
        self.shared.pages.give(s as usize);
        self.inner.release(s);
    }

    fn first(&mut self, s: *mut Stream<'_>, position: u64) -> Result<u64, Error> {
        self.inner.first(s, position)
    }
    fn queue(&mut self, s: *mut Stream<'_>, feed: Feed, position: u64) -> Result<u64, Error> {
        self.inner.queue(s, feed, position)
    }
    fn first_masked(
        &mut self,
        s: *mut Stream<'_>,
        position: u64,
        mask: &[u32],
    ) -> Result<u64, Error> {
        self.inner.first_masked(s, position, mask)
    }
    fn read(&mut self, handle: u64) -> Result<u32, Error> {
        self.inner.read(handle)
    }
    fn keep(&mut self, windows: &[Window<'_>], paths: &[&[u32]]) -> Result<(), Error> {
        self.inner.keep(windows, paths)
    }
    fn draft(&mut self, requests: &[DraftRequest<'_, '_>]) -> Result<(), Error> {
        self.inner.draft(requests)
    }
    fn first_row(&mut self, s: *mut Stream<'_>) -> Result<tensorfold_engine::LogprobRow, Error> {
        self.inner.first_row(s)
    }
    fn features(
        &mut self,
        s: *mut Stream<'_>,
        taps: &[u32],
        start: u64,
        count: u32,
    ) -> Result<Features, Error> {
        self.inner.features(s, taps, start, count)
    }
    fn cancel_prefill(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        self.inner.cancel_prefill(s)
    }
    fn reports_fill(&self) -> bool {
        self.inner.reports_fill()
    }
    fn first_before_draft(&self) -> bool {
        self.inner.first_before_draft()
    }
    fn defer_lone_draft(&self) -> bool {
        self.inner.defer_lone_draft()
    }
    fn keep_full_lone(&self) -> bool {
        self.inner.keep_full_lone()
    }
    fn penalties(&self) -> bool {
        self.inner.penalties()
    }
    fn warm_images(&self) -> bool {
        self.inner.warm_images()
    }
    fn has_prefill_many(&self) -> bool {
        self.inner.has_prefill_many()
    }
    fn prefill_many(&mut self, ss: &[*mut Stream<'_>]) -> Result<bool, Error> {
        self.inner.prefill_many(ss)
    }
    fn many_rows(&self) -> u32 {
        self.inner.many_rows()
    }
    fn has_grow(&self) -> bool {
        self.inner.has_grow()
    }
    fn grow(&mut self, w: Window<'_>) -> bool {
        self.inner.grow(w)
    }
    fn has_pieces(&self) -> bool {
        self.inner.has_pieces()
    }
    fn has_join(&self) -> bool {
        self.inner.has_join()
    }
    fn has_pieces_run(&self) -> bool {
        self.inner.has_pieces_run()
    }
    fn has_finals(&self) -> bool {
        self.inner.has_finals()
    }
    fn begin(&mut self, s: *mut Stream<'_>) -> Result<Begun, Error> {
        self.inner.begin(s)
    }
    fn piece(
        &mut self,
        s: *mut Stream<'_>,
        start: u64,
        end: u64,
        save: bool,
    ) -> Result<(), Error> {
        self.inner.piece(s, start, end, save)
    }
    fn finish(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        self.inner.finish(s)
    }
    fn join(&mut self, s: *mut Stream<'_>) -> Result<bool, Error> {
        self.inner.join(s)
    }
    fn pieces(&mut self, list: &[Piece<'_>]) -> Result<(), Error> {
        self.inner.pieces(list)
    }
    fn has_features(&self) -> bool {
        self.inner.has_features()
    }
    fn has_cancel_prefill(&self) -> bool {
        self.inner.has_cancel_prefill()
    }
    fn has_draft_capacity(&self) -> bool {
        self.inner.has_draft_capacity()
    }
    fn draft_capacity(&mut self, s: *mut Stream<'_>) -> u32 {
        self.inner.draft_capacity(s)
    }
    fn has_held(&self) -> bool {
        self.inner.has_held()
    }
    fn held_drafts(
        &mut self,
        s: *mut Stream<'_>,
        out: &mut [&mut [u32]],
    ) -> Result<bool, Error> {
        self.inner.held_drafts(s, out)
    }
    fn has_first_row(&self) -> bool {
        self.inner.has_first_row()
    }
    fn has_first_masked(&self) -> bool {
        self.inner.has_first_masked()
    }
    fn has_fill_step(&self) -> bool {
        self.inner.has_fill_step()
    }
    fn chunk_invariant(&self) -> bool {
        self.inner.chunk_invariant()
    }
    fn has_embedding(&self) -> bool {
        self.inner.has_embedding()
    }
    fn has_readout_finish(&self) -> bool {
        self.inner.has_readout_finish()
    }
    fn score(
        &mut self,
        prompt: &[u32],
        labels: &[u32],
        logits: &mut [f64],
        mass: bool,
    ) -> Result<f64, Error> {
        self.inner.score(prompt, labels, logits, mass)
    }
    fn decide(
        &mut self,
        trunk: &[u32],
        branches: &[&[u32]],
        counts: &[usize],
        labels: &[u32],
        logits: &mut [f64],
    ) -> Result<(), DecideError> {
        self.inner.decide(trunk, branches, counts, labels, logits)
    }
    fn has_score(&self) -> bool {
        self.inner.has_score()
    }
    fn has_decide(&self) -> bool {
        self.inner.has_decide()
    }
}

/// One request's events; `cancel` cancels it at its first tokens.
#[derive(Clone, Default)]
struct SinkBox {
    inner: Arc<Mutex<SinkInner>>,
}

#[derive(Default)]
struct SinkInner {
    done: Option<Reason>,
    message: String,
    tokens: usize,
    events: usize,
    cancel: Option<Weak<LaneHost>>,
}

impl SinkBox {
    fn new() -> SinkBox {
        SinkBox::default()
    }
    fn state(&self) -> (usize, Option<Reason>) {
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        (g.tokens, g.done)
    }
    fn events(&self) -> usize {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).events
    }
    fn message(&self) -> String {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).message.clone()
    }
    fn wait_for(&self, ms: usize) -> Option<Reason> {
        for _ in 0..ms {
            if self.state().1.is_some() {
                return self.state().1;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        self.state().1
    }
    fn starts_within(&self, ms: usize) -> bool {
        for _ in 0..ms {
            if self.state().0 > 0 {
                return true;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        self.state().0 > 0
    }
}

impl EventSink for SinkBox {
    fn event(&mut self, id: Id, e: Event<'_>) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.events += 1;
        let mut stop: Option<Arc<LaneHost>> = None;
        match e {
            Event::Tokens(ids) => {
                g.tokens += ids.len();
                stop = g.cancel.take().and_then(|w| w.upgrade());
            }
            Event::Finished(f) => {
                g.done = Some(f.reason);
                g.message = f.message.clone();
            }
            _ => {}
        }
        drop(g);
        if let Some(engine) = stop {
            engine.cancel(id);
        }
    }
}

#[derive(Clone)]
struct Capture(Arc<Mutex<Captured>>);

#[derive(Default)]
struct Captured {
    requests: Option<Requests>,
    capacity: Option<Capacity>,
    pool: Option<LoadPool>,
}

impl Capture {
    fn read(&self) -> (Option<Requests>, Option<Capacity>, Option<LoadPool>) {
        let g = self.0.lock().unwrap_or_else(|e| e.into_inner());
        (g.requests, g.capacity, g.pool)
    }
}

impl LoadProducer for Capture {
    fn publish(
        &self,
        requests: Option<Requests>,
        _work: Option<tensorfold_core::load_ledger::Work>,
        capacity: Option<Capacity>,
    ) {
        let mut g = self.0.lock().unwrap_or_else(|e| e.into_inner());
        g.requests = requests;
        g.capacity = capacity;
    }
    fn publish_pool(&self, pool: LoadPool) {
        let mut g = self.0.lock().unwrap_or_else(|e| e.into_inner());
        g.pool = Some(pool);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct HostSide {
    queued: usize,
    admitted: usize,
    filling: usize,
    cancels: usize,
    running: u32,
    waiting: u32,
    filling_left: Option<u64>,
    lanes_free: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BackendSide {
    live: usize,
    lanes: usize,
    leases: usize,
    pages_free: usize,
    pages_promised: usize,
    pages_leased: usize,
    kv_free: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Counts {
    host: HostSide,
    backend: Option<BackendSide>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Whole,
    Stepped,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Path {
    Served,
    Busy,
    Closed,
    Stale,
    Pressure,
    Invalid,
    Spans,
    CancelAtOnce,
    CancelPrompt,
    CancelDecode,
    FailPrompt,
    FailRound,
    NoMemory,
}

fn refusal(path: Path) -> bool {
    matches!(
        path,
        Path::Busy | Path::Closed | Path::Stale | Path::Pressure | Path::Invalid | Path::Spans
    )
}

struct Rig {
    host: Arc<LaneHost>,
    pages: Arc<PoolActor>,
    shared: Arc<DriverShared>,
    capture: Capture,
    health_up: Arc<AtomicBool>,
    busy: Arc<AtomicBool>,
    dial: Arc<AtomicU8>,
    boxed: SinkBox,
    next: Id,
    base: Counts,
    stopped: bool,
}

fn level_from_u8(v: u8) -> Level {
    match v {
        0 => Level::Normal,
        1 => Level::Warning,
        _ => Level::Critical,
    }
}

impl Rig {
    fn init(kind: Kind, governed: bool) -> Rig {
        let pages = PoolActor::start();
        let shared = Arc::new(DriverShared {
            mode: AtomicU8::new(MODE_SERVE),
            id: AtomicU64::new(0),
            engine: Mutex::new(None),
            pages: Arc::clone(&pages),
            lanes: Mutex::new(HashSet::new()),
            rounds: AtomicU64::new(0),
            fail_round: AtomicU64::new(0),
        });
        let hook_shared = Arc::clone(&shared);
        let mut fake = Fake::new();
        fake.prefill_chunks = 2;
        fake.prefill_stream_hook = Some(Box::new(move |s: *mut Stream<'_>, chunk| {
            if chunk != 0 {
                return;
            }
            // Safety: the hook receives the engine's live stream.
            let stream = unsafe { &mut *s };
            if stream.prompt().first().copied() == Some(PAUSE_WORD) {
                stream.paused = true;
            }
            if hook_shared.mode() == MODE_CANCEL_PROMPT {
                let host = hook_shared
                    .engine
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .as_ref()
                    .and_then(Weak::upgrade);
                if let Some(host) = host {
                    host.cancel(hook_shared.id.load(Ordering::Acquire));
                }
            }
        }));
        if kind == Kind::Stepped {
            fake.stepped();
        }
        let driver: &'static mut Driver = Box::leak(Box::new(Driver {
            inner: fake,
            shared: Arc::clone(&shared),
        }));
        let model = Model {
            exact_width: 8,
            hidden_rows: true,
            ..Model::default()
        };
        let cfg: &'static Config =
            Box::leak(Box::new(Config::new(&model, 8, 7).expect("the pinned shape")));
        let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
        let core = crate::engine::Engine::init(cfg, driver, clock);
        let health_up = Arc::new(AtomicBool::new(true));
        let health = Arc::clone(&health_up);
        let busy = Arc::new(AtomicBool::new(false));
        let busy_restore = Arc::clone(&busy);
        let dial = Arc::new(AtomicU8::new(Level::Normal as u8));
        let dial_governor = Arc::clone(&dial);
        let mut host = LaneHost::new(
            core,
            Info {
                lanes: LANES_N,
                ..Info::default()
            },
        )
        .with_capacity(Mode::Paged)
        .with_health(move || health.load(Ordering::Acquire))
        .with_weight_release(WeightRelease::new(
            move || {
                if busy_restore.load(Ordering::Acquire) {
                    Err("busy".into())
                } else {
                    Ok(())
                }
            },
            || {},
        ));
        if governed {
            host = host.with_pressure(Governor {
                source: Source::from_fn(move || {
                    Some(level_from_u8(dial_governor.load(Ordering::Acquire)))
                }),
                percent: 50,
                calm_ns: 0,
                every_ns: 0,
                log: Log::record(|_, _| {}), // the walk's log level stays quiet
                ..Governor::default()
            });
        }
        // countPool: the host's ledger reads the pool's page counts (cost 0:
        // the paged family promises through its pool, not Info.ledger).
        *host.kv.lock().unwrap_or_else(|e| e.into_inner()) = Some(ByteLedger::from_pages(
            Box::new(PageCount(Arc::clone(&pages))),
            |_, _| 0,
        ));
        let capture = Capture(Arc::new(Mutex::new(Captured::default())));
        let host = host.start();
        host.attach_load(Some(Arc::new(capture.clone())));
        crate::lane_host_load::pool_changed(
            &host,
            LoadPool {
                capacity: POOL_PAGES as u64 * 4,
                available: POOL_PAGES as u64 * 4,
                ..LoadPool::default()
            },
        );
        *shared.engine.lock().unwrap_or_else(|e| e.into_inner()) = Some(Arc::downgrade(&host));
        Rig {
            host,
            pages,
            shared,
            capture,
            health_up,
            busy,
            dial,
            boxed: SinkBox::new(),
            next: 1,
            base: Counts {
                host: HostSide {
                    queued: 0,
                    admitted: 0,
                    filling: 0,
                    cancels: 0,
                    running: 0,
                    waiting: 0,
                    filling_left: Some(0),
                    lanes_free: LANES_N,
                },
                backend: None,
            },
            stopped: false,
        }
    }

    fn id(&mut self) -> Id {
        self.next += 1;
        self.next
    }

    fn engine(&self) -> &Arc<LaneHost> {
        &self.host
    }

    fn counts(&self, backend: bool) -> Counts {
        let (requests, capacity, _pool) = self.capture.read();
        let req = requests.expect("NoRequestsGroup");
        let cap = capacity.expect("NoCapacityGroup");
        let (live, lanes, leases, pages_free, pages_promised, pages_leased, kv_free) = if backend {
            let live = self
                .host
                .core
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .live
                .len();
            let lanes = self
                .shared
                .lanes
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .len();
            let (leases, c) = self.pages.census();
            let (pages_free, pages_promised, pages_leased) = (c.free, c.promised, c.leased);
            let kv_free = {
                let g = self.host.kv.lock().unwrap_or_else(|e| e.into_inner());
                g.as_ref().map_or(0, |hl| hl.ledger.free())
            };
            (
                live,
                lanes,
                leases,
                pages_free,
                pages_promised,
                pages_leased,
                kv_free,
            )
        } else {
            (0, 0, 0, 0, 0, 0, 0)
        };
        let shared = self.host.lock();
        let host = HostSide {
            queued: shared.queued.len(),
            admitted: shared.admitted.len(),
            filling: shared.filling.len(),
            cancels: shared.cancels.len(),
            running: req.running,
            waiting: req.waiting,
            filling_left: req.filling_left,
            lanes_free: cap.lanes_free,
        };
        drop(shared);
        Counts {
            host,
            backend: backend.then_some(BackendSide {
                live,
                lanes,
                leases,
                pages_free,
                pages_promised,
                pages_leased,
                kv_free,
            }),
        }
    }

    /// The start values every path must come back to, checked against an idle
    /// host first.
    fn mark(&mut self) {
        self.base = self.counts(true);
        let b = self.base.backend.expect("backend counts");
        assert_eq!(
            0,
            self.base.host.admitted + self.base.host.queued + b.live
        );
        assert_eq!(LANES_N, self.base.host.lanes_free);
        assert_eq!(POOL_PAGES, b.pages_free);
        assert_eq!(POOL_PAGES as u64 * 4, b.kv_free);
    }

    /// Stops the host, then the pool shows nothing promised, leased or held.
    fn close(&mut self) {
        self.host.attach_load(None);
        self.host.stop();
        self.stopped = true;
        assert!(self.pages.idle());
        assert_eq!(0, self.pages.census().0);
        assert_eq!(
            0,
            self.shared
                .lanes
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .len()
        );
    }

    /// Waits up to 2 s for the counts to equal `want`, then checks them.
    fn settle(&self, want: Counts) {
        let backend = want.backend.is_some();
        let mut now = self.counts(backend);
        for _ in 0..2000 {
            if now == want {
                return;
            }
            std::thread::sleep(Duration::from_millis(1));
            now = self.counts(backend);
        }
        assert_eq!(want, now);
    }

    /// Waits for the engine thread to govern at `want`, waking it from its
    /// idle wait to read the dial.
    fn reach(&self, want: Level) {
        for _ in 0..4000 {
            let now = {
                let _g = self.host.lock();
                let now = self.host.pressure_level();
                if now != Some(want) {
                    self.host.notify_all();
                }
                now
            };
            if now == Some(want) {
                return;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        panic!("LevelNotReached");
    }

    fn set_stale(&self, on: bool) {
        self.host.stale.store(on, Ordering::Release);
    }

    fn set_fail_round(&self, on: bool) {
        let _g = self.host.lock();
        if on {
            let next = self.shared.rounds.load(Ordering::Acquire) + 1;
            self.shared.fail_round.store(next, Ordering::Release);
        } else {
            self.shared.fail_round.store(0, Ordering::Release);
        }
    }

    fn set_dial(&self, level: Level) {
        self.dial.store(level as u8, Ordering::Release);
    }

    /// One request down `path`, its end checked; the counts are the caller's
    /// to check.
    fn drive(&mut self, path: Path) {
        let n = self.id();
        self.boxed = SinkBox::new();
        let sink = self.boxed.clone();
        let e = Arc::clone(&self.host);
        match path {
            Path::Served => {
                e.submit(n, Box::new(plain_request()), Box::new(sink.clone()))
                    .expect("the queue");
                assert_eq!(Some(Reason::Length), self.boxed.wait_for(5000));
                assert_eq!(12, self.boxed.state().0);
            }
            Path::Busy => {
                self.busy.store(true, Ordering::Release);
                let got = e.submit(n, Box::new(plain_request()), Box::new(sink.clone()));
                self.busy.store(false, Ordering::Release);
                assert_eq!(Err(SubmitError::Busy), got);
            }
            Path::Closed => {
                self.health_up.store(false, Ordering::Release);
                let got = e.submit(n, Box::new(plain_request()), Box::new(sink.clone()));
                self.health_up.store(true, Ordering::Release);
                assert_eq!(Err(SubmitError::Closed), got);
            }
            Path::Stale => {
                self.set_stale(true);
                let got = e.submit(n, Box::new(plain_request()), Box::new(sink.clone()));
                self.set_stale(false);
                assert_eq!(Err(SubmitError::Stale), got);
            }
            Path::Pressure => {
                self.set_dial(Level::Critical);
                self.reach(Level::Critical);
                let got = e.submit(n, Box::new(plain_request()), Box::new(sink.clone()));
                assert_eq!(Err(SubmitError::MemoryPressure), got);
                self.set_dial(Level::Normal);
                self.reach(Level::Normal);
            }
            Path::Invalid => {
                let embed = Request {
                    prompt: &PROMPT,
                    max_tokens: 0,
                    drafts: false,
                    embedding: Some(Feature::new(())),
                    ..Request::default()
                };
                let got = e.submit(n, Box::new(embed), Box::new(sink.clone()));
                assert_eq!(Err(SubmitError::InvalidRequest), got);
            }
            Path::Spans => {
                let got = e.submit(n, Box::new(spanned_request()), Box::new(sink.clone()));
                assert_eq!(Err(SubmitError::InvalidSpans), got);
            }
            Path::CancelAtOnce => {
                e.submit(n, Box::new(holder_request()), Box::new(sink.clone()))
                    .expect("the queue");
                e.cancel(n);
                assert_eq!(Some(Reason::Cancelled), self.boxed.wait_for(5000));
            }
            Path::CancelPrompt => {
                self.shared.id.store(n, Ordering::Release);
                self.shared.set_mode(MODE_CANCEL_PROMPT);
                let r = e.submit(n, Box::new(running_request()), Box::new(sink.clone()));
                r.expect("the queue");
                let reason = self.boxed.wait_for(5000);
                self.shared.set_mode(MODE_SERVE);
                assert_eq!(Some(Reason::Cancelled), reason);
                assert_eq!(0, self.boxed.state().0);
            }
            Path::CancelDecode => {
                self.boxed
                    .inner
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .cancel = Some(Arc::downgrade(&self.host));
                e.submit(n, Box::new(running_request()), Box::new(sink.clone()))
                    .expect("the queue");
                assert_eq!(Some(Reason::Cancelled), self.boxed.wait_for(5000));
                assert!(self.boxed.state().0 > 0);
            }
            Path::FailPrompt => {
                self.shared.set_mode(MODE_FAIL_PROMPT);
                let r = e.submit(n, Box::new(running_request()), Box::new(sink.clone()));
                r.expect("the queue");
                let reason = self.boxed.wait_for(5000);
                self.shared.set_mode(MODE_SERVE);
                assert_eq!(Some(Reason::Failed), reason);
                assert_eq!("GpuFailed", self.boxed.message());
            }
            Path::FailRound => {
                self.set_fail_round(true);
                e.submit(n, Box::new(running_request()), Box::new(sink.clone()))
                    .expect("the queue");
                let reason = self.boxed.wait_for(5000);
                self.set_fail_round(false);
                assert_eq!(Some(Reason::Failed), reason);
                assert_eq!("GpuFailed", self.boxed.message());
            }
            Path::NoMemory => {
                e.submit(n, Box::new(huge_request()), Box::new(sink.clone()))
                    .expect("the queue");
                assert_eq!(Some(Reason::Failed), self.boxed.wait_for(5000));
                assert!(
                    self.boxed.message().contains("no memory"),
                    "message: {}",
                    self.boxed.message()
                );
            }
        }
        if refusal(path) {
            // a refused request never reaches its sink
            assert_eq!(0, self.boxed.events());
        }
    }

    /// `RUNS` requests down `path`, each followed by the start counts; then a
    /// normal request is served.
    fn strand(&mut self, path: Path) {
        for _ in 0..RUNS {
            self.drive(path);
            self.settle(self.base);
        }
        self.drive(Path::Served);
        self.settle(self.base);
    }
}

impl Drop for Rig {
    fn drop(&mut self) {
        if !self.stopped {
            self.host.attach_load(None);
            self.host.stop();
        }
    }
}

fn rigged(kind: Kind, governed: bool) -> Rig {
    let mut r = Rig::init(kind, governed);
    r.mark();
    r
}

/// Upstream: `lane_host_strand_test.zig:504  test "lane strand: 200 refusals
/// of each code take no lane, page or slot, and the next request is served"`.
#[test]
fn lane_strand_200_refusals_of_each_code_take_no_lane_page_or_slot_and_the_next_request_is_served() {
    let mut r = rigged(Kind::Whole, true);
    for path in [
        Path::Busy,
        Path::Closed,
        Path::Stale,
        Path::Pressure,
        Path::Invalid,
        Path::Spans,
    ] {
        r.strand(path);
    }
    let (requests, _, _) = r.capture.read();
    assert_eq!(6, requests.expect("requests group").started); // only the six served requests were queued
    r.close();
}

/// Upstream: `lane_host_strand_test.zig:513  test "lane strand: 200 cancels
/// while queued behind full lanes give every count back"`.
#[test]
fn lane_strand_200_cancels_while_queued_behind_full_lanes_give_every_count_back() {
    let mut r = rigged(Kind::Whole, false);
    let e = Arc::clone(r.engine());
    let mut ids = [0u64; LANES_N as usize];
    let mut blockers = Vec::new();
    for (i, id) in ids.iter_mut().enumerate() {
        let _ = i;
        let n = r.id();
        *id = n;
        let b = SinkBox::new();
        e.submit(n, Box::new(holder_request()), Box::new(b.clone()))
            .expect("the queue");
        blockers.push(b);
    }
    for b in &blockers {
        assert!(b.starts_within(5000), "BlockerNeverStarted");
    }
    let mut held = Counts {
        host: r.base.host,
        backend: None,
    };
    held.host.admitted = LANES_N as usize;
    held.host.running = LANES_N;
    held.host.lanes_free = 0;
    r.settle(held);
    let mut waiting = held;
    waiting.host.queued = 1;
    waiting.host.waiting = 1;
    for _ in 0..RUNS {
        let n = r.id();
        r.boxed = SinkBox::new();
        e.submit(n, Box::new(plain_request()), Box::new(r.boxed.clone()))
            .expect("the queue");
        r.settle(waiting); // it waits: no lane is free
        e.cancel(n);
        assert_eq!(Some(Reason::Cancelled), r.boxed.wait_for(5000));
        assert_eq!(0, r.boxed.state().0);
        r.settle(held);
    }
    for n in ids {
        e.cancel(n);
    }
    for b in &blockers {
        assert_eq!(Some(Reason::Cancelled), b.wait_for(5000));
    }
    r.settle(r.base);
    r.drive(Path::Served);
    r.settle(r.base);
    r.close();
}

/// Upstream: `lane_host_strand_test.zig:550  test "lane strand: 200 cancels
/// at once, mid-prompt and mid-decode, whole and stepped prompts"`.
#[test]
fn lane_strand_200_cancels_at_once_mid_prompt_and_mid_decode_whole_and_stepped_prompts() {
    for kind in [Kind::Whole, Kind::Stepped] {
        let mut r = rigged(kind, false);
        for path in [Path::CancelAtOnce, Path::CancelPrompt, Path::CancelDecode] {
            r.strand(path);
        }
        r.close();
    }
}

/// Upstream: `lane_host_strand_test.zig:560  test "lane strand: 200 backend
/// errors in the prompt pass and in a round, whole and stepped prompts"`.
#[test]
fn lane_strand_200_backend_errors_in_the_prompt_pass_and_in_a_round_whole_and_stepped_prompts() {
    for kind in [Kind::Whole, Kind::Stepped] {
        let mut r = rigged(kind, false);
        for path in [Path::FailPrompt, Path::FailRound] {
            r.strand(path);
        }
        r.close();
    }
}

/// Upstream: `lane_host_strand_test.zig:573  test "lane strand: 200 requests
/// with no lane memory and nothing else running, whole and stepped prompts"`.
#[test]
fn lane_strand_200_requests_with_no_lane_memory_and_nothing_else_running_whole_and_stepped_prompts() {
    for kind in [Kind::Whole, Kind::Stepped] {
        let mut r = rigged(kind, false);
        r.strand(Path::NoMemory);
        r.close();
    }
}

/// Upstream: `lane_host_strand_test.zig:583  test "lane strand: 200 requests
/// mixing every path, whole and stepped prompts"`.
#[test]
fn lane_strand_200_requests_mixing_every_path_whole_and_stepped_prompts() {
    let every = [
        Path::Served,
        Path::CancelPrompt,
        Path::Busy,
        Path::FailRound,
        Path::CancelDecode,
        Path::Closed,
        Path::NoMemory,
        Path::FailPrompt,
        Path::Stale,
        Path::CancelAtOnce,
        Path::Invalid,
        Path::Pressure,
        Path::Spans,
    ];
    for kind in [Kind::Whole, Kind::Stepped] {
        let mut r = rigged(kind, true);
        for i in 0..RUNS {
            r.drive(every[(i * 5) % every.len()]);
            r.settle(r.base);
        }
        r.drive(Path::Served);
        r.settle(r.base);
        r.close();
    }
}

// Keep the Held type import tied to the backend trait's optional surface.
fn _held_shape(_: Held) {}
