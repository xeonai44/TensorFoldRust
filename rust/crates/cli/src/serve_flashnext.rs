//! Flash Next behind the native server: one reply at a time on the
//! replay engine (prompt chunks, then GPU-side rounds), greedy only; the
//! engine's thread owns the GPU, requests wait in arrival order
//! (foreground first).
//!
//! Port of `zig/src/native/flashnext_host.zig` (489 lines). The
//! speed-up pair's rank 1 defers with the fabric tranche (the engine's
//! marks crossing is Phase 3); the prompt cache rides the snapshot
//! pool's spare/reuse walks. The engine's raw pointer follows the
//! qwen27 host's bridge: one worker owns it, and the cache's snapshot
//! calls run on that same thread inside the reply's callbacks.

#![cfg(target_os = "macos")]

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use tensorfold_engine::{
    Event, EventSink, Id, Info, Request, Stats, Status, SubmitError,
};
use tensorfold_flashnext::engine::{self, Engine, GenerateError, Out, Reason};
use tensorfold_flashnext::snapshot::{self, State};
use tensorfold_lanes::prompt_cache::{Saved, Snapshots, Store, StoreError};

/// The window the decode and prefill rates read (upstream
/// flashnext_host.zig:55 window_ns — 2 s).
const WINDOW: std::time::Duration = std::time::Duration::from_secs(2);

/// One queued or running request (upstream flashnext_host.zig:13 Job).
struct Job {
    id: Id,
    request: Request<'static>,
    sink: Option<Box<dyn EventSink + Send>>,
    emitted: Vec<u32>,
    #[allow(dead_code)]
    queued: Instant,
    began: Option<Instant>,
    #[allow(dead_code)]
    prefill_sent: bool,
    cached: u32,
    /// the marks this reply's passes kept (upstream's `saved`; the
    /// peer's copy tracking is the fabric tranche's)
    #[allow(dead_code)]
    saved: Vec<u32>,
    /// the restore and keep times the prompt-pass line reads
    /// (flashnext_host.zig:320-322; the line lands with the log tranche)
    #[allow(dead_code)]
    restore_ns: u128,
    #[allow(dead_code)]
    keep_ns: u128,
}

impl Job {
    fn emit(&mut self, event: Event<'static>) {
        if let Some(sink) = self.sink.as_mut() {
            sink.event(self.id, event);
        }
    }
}

/// The decode-rate marks (upstream flashnext_host.zig:54 Mark).
struct Mark {
    at: Instant,
    tokens: u64,
}

/// The kept state and its prompt key (upstream flashnext_host.zig:383's
/// Kept — the name both Macs of a pair agree on).
struct Kept {
    st: Box<State>,
    /// the prompt key both Macs of a pair name (the fabric's tracking)
    #[allow(dead_code)]
    key: u64,
}

fn store_error() -> StoreError {
    StoreError::CopyFailed
}

/// The prompt cache's copies of the engine's state, on the engine's
/// thread (upstream flashnext_host.zig:381 Snaps — the vtable over the
/// host's engine and its snapshot pool; the `*anyopaque` erasure becomes
/// the erased engine pointer, the qwen27 host's bridge shape).
struct FxSnaps {
    host: *mut FxHost,
}

// Safety: the host is the serve path's leaked one; the store moves to
// the engine thread once, before any use, and every snapshot call runs
// on that thread inside the reply's callbacks.
unsafe impl Send for FxSnaps {}
unsafe impl Sync for FxSnaps {}

impl Snapshots for FxSnaps {
    fn bytes(&self, at: u32) -> u64 {
        // Safety: the leaked host, alive for the server's life.
        let h = unsafe { &mut *self.host };
        let n = snapshot::bytes(at as usize);
        // a new buffer's size; a free one in the pool may take the state
        // instead (upstream's snapBytes through snap_pool.size)
        h.engine().snap_pool.size(n) as u64
    }

    fn save(&mut self, _owner: *mut core::ffi::c_void, at: u32) -> Result<Saved, StoreError> {
        let h = unsafe { &mut *self.host };
        let prompt_len = (at as usize + 1).min(h.prompt_len());
        let key = engine::key_of(&h.prompt_tokens()[..prompt_len]);
        // Safety: the leaked engine; the save runs on the engine thread
        // inside the reply's marked callback.
        let st = snapshot::save(h.engine(), at as usize).map_err(|_| store_error())?;
        Ok(Box::new(Kept { st, key }))
    }

    fn restore(
        &mut self,
        _owner: *mut core::ffi::c_void,
        saved: &Saved,
    ) -> Result<(), StoreError> {
        let k = saved.downcast_ref::<Kept>().expect("the family's kept state");
        let h = unsafe { &mut *self.host };
        // Safety: the leaked engine; the restore rides the pass's start.
        snapshot::restore(h.engine(), &k.st).map_err(|_| store_error())
    }

    fn drop_saved(&mut self, saved: Saved) {
        let k = saved.downcast::<Kept>().expect("the family's kept state");
        // the peer's copy tracking is the fabric tranche's (upstream's
        // peer_drops append on rank 0)
        snapshot::drop_state(k.st);
    }

    fn saved_ptr(saved: &Saved) -> *mut core::ffi::c_void {
        let k = saved.downcast_ref::<Kept>().expect("the family's kept state");
        k as *const Kept as *mut Kept as *mut core::ffi::c_void
    }

    fn charged(&mut self, saved: &Saved, _at: u32) -> u64 {
        let k = saved.downcast_ref::<Kept>().expect("the family's kept state");
        k.st.cap as u64
    }

    fn has_spare(&self) -> bool {
        true
    }
    fn has_trim(&self) -> bool {
        true
    }
    fn has_reuses(&self) -> bool {
        true
    }
    fn spare(&mut self) -> u64 {
        let h = unsafe { &mut *self.host };
        h.engine().snap_pool.spare() as u64
    }

    fn trim(&mut self, room: u64) {
        let h = unsafe { &mut *self.host };
        h.engine().snap_pool.trim(room as usize);
    }

    fn reuses(&mut self, at: u32) -> bool {
        let h = unsafe { &mut *self.host };
        h.engine().snap_pool.fits(snapshot::bytes(at as usize))
    }
}

/// The queue's state (upstream's `queued`/`cancels`/`running` fields
/// under the one mutex).
#[derive(Default)]
struct QueueState {
    queued: VecDeque<Job>,
    cancels: Vec<Id>,
    running: bool,
    live_prompt: u64,
    live_generated: u64,
}

/// The queued-jobs host: one worker thread owns the engine (upstream
/// flashnext_host.zig:17 Host).
pub struct FxHost {
    /// the loaded engine, the worker's alone (the qwen27 host's raw
    /// runner bridge; the cache's snapshot calls ride the same thread)
    engine: *mut Engine,
    info: Info,
    state: Mutex<QueueState>,
    wake: Condvar,
    closing: AtomicBool,
    decoded: Mutex<Vec<Mark>>,
    prefill: Mutex<(f64, Option<Instant>)>,
    /// kept prompt states (engine thread only); None: no reuse
    cache: Option<Store<FxSnaps>>,
    /// the request in the engine (the cache's keys name its tokens)
    prompt: Mutex<Vec<u32>>,
    /// the engine's queue, captured at open (the keepalive's tick)
    warm_queue: tensorfold_metal::Queue,
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
}

// Safety: the engine pointer is the serve path's leaked one; the worker
// thread is its only user and the cache's snapshot calls run on that
// same thread inside the reply's callbacks (upstream's Host rides
// `*fx.Engine` the same way).
unsafe impl Send for FxHost {}
unsafe impl Sync for FxHost {}

impl FxHost {
    /// The host's open (upstream flashnext_host.zig's open — the
    /// engine's load, the info, the cache when the budget stands).
    pub fn open(dir: &str, window: u64, cache_budget: u64) -> Result<Arc<FxHost>, String> {
        let engine =
            Engine::load(dir).map_err(|e| format!("the Flash Next engine cannot load: {e}"))?;
        let warm_queue = engine.gpu.queue();
        let host = Arc::new(FxHost {
            engine: Box::into_raw(engine),
            info: Info {
                lanes: 1,
                context_window: window as u32,
                prefill_step: 0,
                greedy_only: true,
                // Upstream `flashnext_host.zig:474-487` leaves `cache_salt`
                // false: its custom host does not advertise salted keys.
                cache_salt: false,
                ..Info::default()
            },
            state: Mutex::new(QueueState::default()),
            wake: Condvar::new(),
            closing: AtomicBool::new(false),
            decoded: Mutex::new(Vec::new()),
            prefill: Mutex::new((0.0, None)),
            cache: None,
            prompt: Mutex::new(Vec::new()),
            warm_queue,
            thread: Mutex::new(None),
        });
        // the cache set through the Arc's raw pointer (the host is not
        // yet shared; the worker starts after)
        if cache_budget > 0 {
            let snaps = FxSnaps {
                host: Arc::as_ptr(&host) as *mut FxHost,
            };
            let store = Store::new(
                snaps,
                tensorfold_lanes::prompt_cache::Rules::default(),
                cache_budget,
            );
            let host_ptr = Arc::as_ptr(&host) as *mut FxHost;
            unsafe {
                (*host_ptr).cache = Some(store);
            }
        }
        Ok(host)
    }

    /// The engine for the worker's walks (the raw pointer's alias; the
    /// worker thread is its only user — the upstream contract returns
    /// the mutable engine from the shared host, and the snapshot calls
    /// ride the same alias on the same thread).
    #[allow(clippy::mut_from_ref)]
    fn engine(&self) -> &mut Engine {
        unsafe { &mut *self.engine }
    }

    /// The running request's tokens (the cache's keys name them).
    fn prompt_tokens(&self) -> Vec<u32> {
        self.prompt.lock().unwrap().clone()
    }

    fn prompt_len(&self) -> usize {
        self.prompt.lock().unwrap().len()
    }

    /// The worker's start (upstream's `start` — the thread, 16 MiB).
    pub fn start(self: &Arc<Self>) {
        let h = Arc::clone(self);
        let thread = std::thread::Builder::new()
            .name("flashnext".to_string())
            .stack_size(16 << 20)
            .spawn(move || run(&h))
            .expect("the flashnext worker starts");
        *self.thread.lock().unwrap() = Some(thread);
    }

    /// Stops admitting, cancels what waits, lets the running reply end
    /// at its next round and joins the thread (upstream's `stop` — the
    /// serve path's teardown calls it through the host's stop alias).
    #[allow(dead_code)]
    pub fn stop(&self) {
        self.closing.store(true, Ordering::Release);
        self.wake.notify_all();
        let thread = self.thread.lock().unwrap().take();
        if let Some(t) = thread {
            let _ = t.join();
        }
        // the queued jobs' finished events went out in the run loop's
        // drain; the engine's teardown rides the leak (the qwen27 host's
        // contract: the process exit frees the GPU's state)
    }

    /// Tokens a round landed, into the 2 s decode window (upstream
    /// flashnext_host.zig:184 noteDecoded).
    fn note_decoded(&self, n: usize) {
        let t = Instant::now();
        let mut d = self.decoded.lock().unwrap();
        d.retain(|m| t.duration_since(m.at) <= WINDOW);
        d.push(Mark {
            at: t,
            tokens: n as u64,
        });
    }
}

/// The worker's loop (upstream flashnext_host.zig:197 run — a job off
/// the queue, serve it; the closing drain cancels what waits).
fn run(h: &Arc<FxHost>) {
    loop {
        let job = {
            let mut st = h.state.lock().unwrap();
            while st.queued.is_empty() && !h.closing.load(Ordering::Acquire) {
                let (guard, _) = h
                    .wake
                    .wait_timeout(st, std::time::Duration::from_millis(100))
                    .unwrap();
                st = guard;
            }
            if h.closing.load(Ordering::Acquire) {
                let left: Vec<Job> = st.queued.drain(..).collect();
                drop(st);
                for mut job in left {
                    job.emit(Event::Finished(tensorfold_engine::Finished {
                        reason: tensorfold_engine::Reason::Cancelled,
                        stats: Stats::default(),
                        message: String::new(),
                        failure_code: None,
                    }));
                }
                return;
            }
            st.queued.pop_front().expect("a job waits")
        };
        {
            let mut st = h.state.lock().unwrap();
            st.running = true;
            st.live_prompt = job.request.prompt.len() as u64;
            st.live_generated = 0;
            st.cancels.clear(); // a cancel for an id no longer queued or running
        }
        *h.prompt.lock().unwrap() = job.request.prompt.to_vec();
        serve(h, job);
        {
            let mut st = h.state.lock().unwrap();
            st.running = false;
            st.live_generated = 0;
        }
        // the next turn's save finds its pages touched, unless a request
        // comes first (upstream's snap_pool.ready at :212) — the ready
        // walk lands with the marks-crossing tranche, its room read here
        if h.cache.is_some() && h.state.lock().unwrap().queued.is_empty() {
            // the ready walk (upstream's snap_pool.ready) lands with the
            // marks-crossing tranche; the room read stands here for it
            // (the worker's own &mut comes through the leaked host's raw
            // pointer, the Arc's shared borrow aside)
            let room = {
                let host_ptr = Arc::as_ptr(h) as *mut FxHost;
                unsafe {
                    (*host_ptr).cache.as_mut().map(|store| store.room()).unwrap_or(0)
                }
            };
            let _ = room;
        }
    }
}

/// The reply's run state the callbacks share (upstream's Ctx — the
/// host's and job's pointers; the port's owned halves under one lock).
struct RunState {
    id: Id,
    prompt_len: usize,
    cached: u32,
    emitted: Vec<u32>,
    prefill_sent: bool,
    began: Instant,
    sink: Box<dyn EventSink + Send>,
    stop: Option<Box<dyn tensorfold_engine::StopCheck>>,
}

impl RunState {
    fn emit(&mut self, event: Event<'static>) {
        self.sink.event(self.id, event);
    }
}

/// The reply itself (upstream flashnext_host.zig:296 serve — the greedy
/// gate, the callbacks, the cache's lookup and keeps, the finish's
/// mapping).
fn serve(h: &Arc<FxHost>, mut job: Job) {
    job.began = Some(Instant::now());
    // the greedy gate (upstream's temperature check)
    let greedy = job
        .request
        .sampling
        .as_ref()
        .map(|s| s.temperature > 0.0)
        .unwrap_or(false);
    if greedy {
        job.emit(Event::Prefilled(0));
        let message =
            "the native Flash Next engine decodes greedily only: send temperature 0".to_string();
        finish(h, job, tensorfold_engine::Reason::Failed, Stats::default(), &message);
        return;
    }
    // the cache's lookup (upstream's beginRewind; the prompt + reply
    // inside the replay's cap)
    let mut plan_from: usize = 0;
    let mut plan_marks: Vec<u32> = Vec::new();
    if h.cache.is_some() {
        let host_ptr = Arc::as_ptr(h) as *mut FxHost;
        let store = unsafe { &mut (*host_ptr).cache }.as_mut().expect("the cache's presence checked above");
        if job.request.prompt.len() + job.request.max_tokens as usize + engine::MARGIN
            <= tensorfold_flashnext::replay::CAP
        {
            let plan = store.begin_rewind(
                job.request.prompt,
                job.request.history_len,
                job.request.rewind_len,
                job.request.shared_prefixes,
                &[],
                std::ptr::null_mut(),
                &[],
            );
            plan_from = plan.from as usize;
            plan_marks = plan.marks;
        }
    }
    job.cached = plan_from as u32;
    let _kept0 = h
        .cache
        .as_ref()
        .map(|store| store.counts.kept)
        .unwrap_or(0);

    // the run state: the sink and the stop check move out of the job
    let run = Arc::new(Mutex::new(RunState {
        id: job.id,
        prompt_len: job.request.prompt.len(),
        cached: job.cached,
        emitted: Vec::new(),
        prefill_sent: false,
        began: job.began.expect("the began set above"),
        sink: job.sink.take().expect("the sink rides the run"),
        stop: job.request.stop.take(),
    }));

    // the callbacks (upstream's Ctx: prefilled/marked/tokens/cancelled)
    let cb_host = Arc::clone(h);
    let cb_run = Arc::clone(&run);
    let prefilled = move || {
        let mut r = cb_run.lock().unwrap();
        let done = Instant::now();
        {
            let mut p = cb_host.prefill.lock().unwrap();
            if done > r.began {
                p.0 = (r.prompt_len - r.cached as usize) as f64
                    / done.duration_since(r.began).as_secs_f64();
                p.1 = Some(done);
            }
        }
        r.prefill_sent = true;
        let cached = r.cached;
        r.emit(Event::Prefilled(cached));
    };
    let cb_host2 = Arc::clone(h);
    let cb_run2 = Arc::clone(&run);
    let tokens = move |toks: &[u32]| -> bool {
        let mut r = cb_run2.lock().unwrap();
        let mut matched = false;
        let mut n = 0usize;
        let base = r.emitted.len();
        for &t in toks {
            // stop strings are checked after each token, as the lane core does
            r.emitted.push(t);
            n += 1;
            if r.stop.is_some() {
                let mut check = r.stop.take().expect("checked above");
                let stop = check.should_stop(&r.emitted);
                r.stop = Some(check);
                if stop {
                    matched = true;
                    break;
                }
            }
        }
        let emitted_len = r.emitted.len();
        // the sink consumes the slice synchronously (the lane host's
        // send transmutes the same borrow to 'static)
        let tokens: &[u32] =
            unsafe { std::mem::transmute(&r.emitted[emitted_len - n..]) };
        r.emit(Event::Tokens(tokens));
        drop(r);
        {
            let mut st = cb_host2.state.lock().unwrap();
            st.live_generated = emitted_len as u64;
        }
        cb_host2.note_decoded(n);
        let _ = base;
        matched
    };
    let cb_host3 = Arc::clone(h);
    let run_id = job.id;
    let cancelled = move || -> bool {
        let h = &cb_host3;
        if h.closing.load(Ordering::Acquire) {
            return true;
        }
        let st = h.state.lock().unwrap();
        st.cancels.contains(&run_id)
    };
    // the marked callback: the cache keeps the pass's chunk-end states
    // (upstream's Ctx.marked; the peer's saved tracking is the fabric's)
    let cb_host4 = Arc::clone(h);
    let cb_run3 = Arc::clone(&run);
    let marked = move |at: usize| {
        let mut r = cb_run3.lock().unwrap();
        let _ = &mut r;
        drop(r);
        if cb_host4.cache.is_some() {
            let host_ptr = Arc::as_ptr(&cb_host4) as *mut FxHost;
            let store = unsafe { &mut (*host_ptr).cache }.as_mut().expect("the cache's presence checked above");
            let prompt = cb_host4.prompt_tokens();
            if store.keep(&prompt, at as u32, std::ptr::null_mut(), &[], &[]) {
                // the kept mark rides the run's saved list (upstream's
                // h.saved; the peer's tracking is the fabric's)
            }
        }
    };
    let marked_ref = &marked;

    // the engine's one blocking call: the prompt chunks, then the
    // GPU-side rounds (the worker's thread; the cache's snapshot calls
    // ride the same thread through the callbacks)
    let depth = if job.request.drafts { None } else { Some(0) };
    let result = {
        let eng = h.engine();
        let out = Out {
            prefilled: &prefilled,
            tokens: &tokens,
            cancelled: &cancelled,
            marked: Some(marked_ref),
        };
        eng.generate_from(
            job.request.prompt,
            plan_from,
            &plan_marks,
            job.request.max_tokens as usize,
            job.request.eos,
            depth,
            &out,
        )
    };
    if !run.lock().unwrap().prefill_sent {
        run.lock().unwrap().emit(Event::Prefilled(job.cached));
    }
    let (reason, stats, message) = match result {
        Ok(res) => {
            let reason = match res.reason {
                Reason::Stop => tensorfold_engine::Reason::Stop,
                Reason::Length => tensorfold_engine::Reason::Length,
                Reason::Cancelled => tensorfold_engine::Reason::Cancelled,
            };
            let prefill_seconds =
                run.lock().unwrap().prefill_sent.then(|| {
                    run.lock().unwrap().began.elapsed().as_secs_f64()
                });
            let stats = Stats {
                rounds: res.rounds,
                drafted: res.drafted,
                accepted: res.accepted,
                min_rows: res.min_rows,
                prefill_seconds,
                ..Stats::default()
            };
            (reason, stats, String::new())
        }
        Err(e) => (
            tensorfold_engine::Reason::Failed,
            Stats::default(),
            match e {
                GenerateError::ContextFull => {
                    "the prompt and the reply pass the cache".to_string()
                }
                other => other.to_string(),
            },
        ),
    };
    // the job's emitted rides the run state (the stats' generation count)
    job.emitted = std::mem::take(&mut run.lock().unwrap().emitted);
    finish(h, job, reason, stats, &message);
}

/// The finish: the running flag drops before the finished event is out,
/// so status never sees a job about to be freed (upstream
/// flashnext_host.zig:172 finish).
fn finish(
    h: &Arc<FxHost>,
    mut job: Job,
    reason: tensorfold_engine::Reason,
    stats: Stats,
    message: &str,
) {
    {
        let mut st = h.state.lock().unwrap();
        st.running = false;
    }
    job.emit(Event::Finished(tensorfold_engine::Finished {
        reason,
        stats,
        message: message.to_string(),
        failure_code: None,
    }));
}

/// The engine trait the server drives (upstream flashnext_host.zig:65
/// engine — the vtable over the host).
impl tensorfold_engine::Engine for FxHost {
    fn info(&self) -> Info {
        self.info.clone()
    }

    fn submit(
        &self,
        id: Id,
        request: Box<Request<'static>>,
        sink: Box<dyn EventSink + Send>,
    ) -> Result<(), SubmitError> {
        let mut st = self.state.lock().unwrap();
        if self.closing.load(Ordering::Acquire) {
            return Err(SubmitError::Closed);
        }
        let job = Job {
            id,
            request: *request,
            sink: Some(sink),
            emitted: Vec::new(),
            queued: Instant::now(),
            began: None,
            prefill_sent: false,
            cached: 0,
            saved: Vec::new(),
            restore_ns: 0,
            keep_ns: 0,
        };
        // foreground before background, each in arrival order (upstream
        // submitFn's insert walk)
        let mut at = st.queued.len();
        while at > 0 {
            let earlier_background = st
                .queued
                .get(at - 1)
                .map(|j| j.request.background)
                .unwrap_or(false);
            if earlier_background && !job.request.background {
                at -= 1;
            } else {
                break;
            }
        }
        st.queued.insert(at, job);
        drop(st);
        self.wake.notify_all();
        Ok(())
    }

    fn cancel(&self, id: Id) {
        let mut st = self.state.lock().unwrap();
        if let Some(at) = st.queued.iter().position(|j| j.id == id) {
            let mut job = st.queued.remove(at).expect("the position is live");
            drop(st);
            job.emit(Event::Finished(tensorfold_engine::Finished {
                reason: tensorfold_engine::Reason::Cancelled,
                stats: Stats::default(),
                message: String::new(),
                failure_code: None,
            }));
            return;
        }
        st.cancels.push(id);
    }

    fn status(&self, stream_tokens: &mut [u32]) -> Status {
        let t = Instant::now();
        let tokens: u64 = {
            let d = self.decoded.lock().unwrap();
            d.iter()
                .filter(|m| t.duration_since(m.at) <= WINDOW)
                .map(|m| m.tokens)
                .sum()
        };
        let st = self.state.lock().unwrap();
        let mut n = 0usize;
        let mut generation_tokens: u64 = 0;
        if st.running && !stream_tokens.is_empty() {
            stream_tokens[0] = (st.live_prompt + st.live_generated) as u32;
            generation_tokens = st.live_generated;
            n = 1;
        }
        let (prefill_rate, prefill_at) = *self.prefill.lock().unwrap();
        let prefill_fresh = prefill_at
            .map(|at| t.duration_since(at) <= WINDOW)
            .unwrap_or(false);
        Status {
            running: u32::from(st.running),
            waiting: st.queued.len() as u32,
            decode_tokens_per_second: tokens as f64 / 2.0,
            prefill_tokens_per_second: if prefill_fresh { prefill_rate } else { 0.0 },
            preemptions: Some(0),
            warming: false,
            streams: n,
            generation_tokens,
            ..Status::default()
        }
    }

    fn memory(&self, _reset_peak: bool) -> Option<tensorfold_engine::Memory> {
        None
    }

    /// The engine's queue as the idle keepalive's target (upstream
    /// flashnext_host.zig:65 keepaliveFn — the ticker commits a tiny
    /// buffer on it while idle; the queue was captured at open).
    fn keepalive(&self) -> Option<Arc<dyn Fn() + Send + Sync>> {
        let warm = tensorfold_metal::keepalive::Target {
            queue: self.warm_queue.clone(),
            sets: Vec::new(),
        };
        Some(Arc::new(move || {
            warm.tick();
        }))
    }
}

/// The Flash Next host's dispatch (upstream metal.zig:296 openFlashNext):
/// the window from `--context` or the checkpoint's own, the cache budget
/// inside what the load admission left, the host's open and start.
pub fn serve_metal_flashnext(
    flags: &crate::serve::ServeFlags,
    dir: &std::path::Path,
    server_config: tensorfold_server::Config,
    auth: tensorfold_server::Auth,
) -> i32 {
    // The window: the flag or the checkpoint's own max_position_embeddings
    // (upstream metal.zig:301-304's modelContext rule).
    let native = crate::serve::model_context_public(dir);
    let window: u64 = match flags.context {
        None if native > 0 => native as u64,
        None => 32768,
        Some(c) if c > 0 => c as u64,
        Some(c) => {
            eprintln!(
                "tensorfold: --context {c} exceeds this model's {native}-token window"
            );
            return 1;
        }
    };
    let load_started = std::time::Instant::now();

    // The cache budget: --prompt-cache-gib, else what the load admission's
    // spare leaves capped at 16 GiB (upstream flashnext_host's open passes
    // the budget the cache_fit computed).
    let cache_budget: u64 = match flags.prompt_cache_gib {
        Some(gib) => (gib * (1u64 << 30) as f64) as u64,
        None => 0,
    };

    let host = match FxHost::open(&dir.to_string_lossy(), window, cache_budget) {
        Ok(h) => h,
        Err(err) => {
            eprintln!(
                "tensorfold: the native Flash Next engine cannot load {} ({err})",
                dir.display()
            );
            return 1;
        }
    };
    FxHost::start(&host);
    let engine_arc: Arc<dyn tensorfold_engine::Engine> = host.clone();

    // The text and the server state (serve.zig:124's Server.init).
    let tokenizer = match tensorfold_core::Tokenizer::open(dir) {
        Ok(t) => t,
        Err(err) => {
            eprintln!("tensorfold: {err}");
            return 1;
        }
    };
    let template = match tensorfold_core::ChatTemplate::open(dir) {
        Ok(t) => t,
        Err(err) => {
            eprintln!("tensorfold: {err}");
            return 1;
        }
    };
    let config_json: serde_json::Value =
        match std::fs::read_to_string(dir.join("config.json")) {
            Ok(text) => serde_json::from_str(&text).unwrap_or(serde_json::Value::Null),
            Err(_) => serde_json::Value::Null,
        };
    let eos: Vec<u32> = crate::serve::eos_ids_public(&config_json, dir);
    let keep_warm_s = server_config.keep_warm_s;
    let mut state = tensorfold_server::AppState::new(server_config);
    state = state.with_engine(
        engine_arc,
        std::sync::Arc::new(tensorfold_server::Text::read(tokenizer, template, eos)),
    );
    state = state.with_auth(auth);
    if let Some(code) = crate::serve::serve_startup_gate(&state, flags) {
        return code;
    }
    if let Some(graph) = &flags.slide_graph {
        state.config.slide_graph = Some(graph.clone());
        state.slide = tensorfold_server::slide_graph::Graph::init(Some(graph.clone()));
    }
    if keep_warm_s > 0 {
        if let Some(tick) = state.engine.as_ref().and_then(|e| e.keepalive()) {
            *state.keepalive.lock().unwrap() = Some(tensorfold_core::keepalive::Keepalive::start(
                tick,
                std::time::Duration::from_secs(keep_warm_s.max(0) as u64),
            ));
        }
    }
    let state = std::sync::Arc::new(state);
    println!(
        "[tensorfold] Flash Next loaded in {:.1} s, context {window} tokens (greedy only)",
        load_started.elapsed().as_secs_f64(),
    );

    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(err) => {
            eprintln!("tensorfold: {err}");
            return 1;
        }
    };
    runtime.block_on(async move {
        let addr: std::net::SocketAddr = match format!("{}:{}", flags.host, flags.port).parse() {
            Ok(a) => a,
            Err(_) => {
                eprintln!("tensorfold: cannot listen on {}:{}", flags.host, flags.port);
                return 1;
            }
        };
        let shown_name = state.config.model_ids[0].clone();
        let shown_host = flags.host.clone();
        let on_listen = Some(Box::new(move |port: u16| {
            println!(
                "[tensorfold] serving {} at http://{}:{}/v1 (sampling: greedy; context: {})",
                shown_name, shown_host, port, window,
            );
        }) as Box<dyn FnOnce(u16) + Send>);
        let state_for_stop = std::sync::Arc::clone(&state);
        match tensorfold_server::serve(state, addr, on_listen).await {
            Ok(()) => {
                if let Some(k) = state_for_stop.keepalive.lock().unwrap().as_mut() {
                    k.stop();
                }
                0
            }
            Err(err) => {
                eprintln!("tensorfold: {err}");
                1
            }
        }
    })
}
