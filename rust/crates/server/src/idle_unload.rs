//! The server-side idle unload: after `--idle-unload` seconds idle, close the
//! engine; the next request reloads it.
//!
//! Port of `zig/src/server/idle_unload.zig` (385 lines). The Zig `*Server`
//! pointer and the `Reopen` callback table become an owned [`Host`] trait
//! object: the host owns the served engine slot, its info, its load-ledger
//! attachment and its keepalive, so every swap is safe and no allocator
//! crosses the boundary. The timer runs on an owned thread and is joined by
//! [`Manager::stop`].

use crate::wait_reason;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::Duration;
use tensorfold_core::keepalive::Keepalive;
use tensorfold_engine::{Engine, Info, Memory, Request, Status, SubmitError};

/// The engine's lifetime: resident serves; unloading closes; unloaded waits;
/// loading reopens; stopped ends the server.
///
/// Upstream: `idle_unload.zig:29  pub const State`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    Resident,
    Unloading,
    Unloaded,
    Loading,
    Stopped,
}

/// Why an engine reopen failed; the host's `problem` carries the words.
///
/// Upstream: `idle_unload.zig:236  error.EngineOpenFailed`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpenError {
    Failed,
}

/// Why a reload did not publish a resident engine.
///
/// Upstream: `idle_unload.zig:236  error{ OutOfMemory, ReloadFailed, EngineOpenFailed }`
/// (out-of-memory is infallible in safe Rust).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReloadError {
    ReloadFailed,
    EngineOpenFailed,
}

/// The startup result, as upstream's `Startup`.
///
/// Upstream: `idle_unload.zig:149  pub const Startup`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Startup {
    Disabled,
    Enabled,
    NoReopen,
    OutOfMemory,
}

/// How the manager opens, closes and swaps the engine: the safe seam for
/// upstream's `Reopen` callback table plus the fields of `Server` the manager
/// reaches (engine, info, load ledger, keepalive and witness).
///
/// Upstream: `idle_unload.zig:14  pub const Reopen` and the `srv.*` reads.
pub trait Host: Send + Sync {
    /// The served info (what the parked stub advertises).
    fn info(&self) -> Info;
    /// The served engine handle.
    fn engine(&self) -> Arc<dyn Engine>;
    /// Open a candidate engine; `problem` says why when it fails or is None.
    ///
    /// Upstream: `Reopen.open` (`idle_unload.zig:17`).
    fn open(&self, problem: &mut String) -> Result<Option<Arc<dyn Engine>>, OpenError>;
    /// Close the current process-owned engine once.
    ///
    /// Upstream: `Reopen.close_held` (`idle_unload.zig:19`).
    fn close_held(&self);
    /// Adopt the freshly opened engine as the process-owned one.
    ///
    /// Upstream: `Reopen.replace` (`idle_unload.zig:21`).
    fn replace(&self, engine: Arc<dyn Engine>);
    /// Halt the current owner at the drain deadline; false when the host has
    /// no halt hook (so `halt_sent` is not claimed).
    ///
    /// Upstream: `Reopen.halt_held` (`idle_unload.zig:23`).
    fn halt_held(&self, _reason: &str) -> bool {
        false
    }
    /// Re-apply the startup recall attachment to a candidate; false closes it.
    ///
    /// Upstream: `idle_unload.zig:255  if (srv.recall) |record| ... attachRecall`.
    fn attach_recall(&self, _engine: &Arc<dyn Engine>) -> bool {
        true
    }
    /// Close a candidate that was not published (the reopened owner's close).
    fn close_candidate(&self, _engine: Arc<dyn Engine>) {}
    /// Install the served engine handle (park swaps in the stub).
    fn set_engine(&self, engine: Arc<dyn Engine>);
    /// Publish the reopened engine and its info under the manager's lock.
    fn publish(&self, engine: Arc<dyn Engine>, info: Info);
    /// The load ledger's attach/detach/parked seam.
    ///
    /// Upstream: `srv.load.detach(false)` / `attach(engine)` / `markParked`.
    fn detach_load(&self, _parked: bool) {}
    fn attach_load(&self, _engine: &Arc<dyn Engine>) {}
    fn mark_parked(&self) {}
    /// The execution witness bump on a reload (upstream `w.witness.bump(info)`).
    fn witness_bump(&self, _info: &Info) {}
    /// Keepalive window in seconds; 0 keeps the ticker off.
    fn keep_warm_s(&self) -> i64 {
        0
    }
    /// Stop and take the current keepalive before the engine closes.
    fn stop_keepalive(&self) {}
    /// Adopt the candidate's freshly started keepalive.
    fn set_keepalive(&self, _keepalive: Option<Keepalive>) {}
}

struct InnerState {
    state: State,
    active: u32,
    stopped: bool,
    halt_sent: bool,
    parked: bool,
    last_activity_ns: i128,
}

struct Inner {
    host: Arc<dyn Host>,
    idle_s: i64,
    mutex: Mutex<InnerState>,
    cond: Condvar,
}

impl Inner {
    fn lock(&self) -> MutexGuard<'_, InnerState> {
        self.mutex.lock().unwrap_or_else(|e| e.into_inner())
    }
}

fn now_ns() -> i128 {
    crate::clock::now_ns()
}

fn window_ns(idle_s: i64) -> i128 {
    (idle_s as i128).saturating_mul(1_000_000_000).max(0)
}

/// The state `serve.run` keeps across unload/reload cycles; one mutex guards
/// the engine's lifetime.
///
/// Upstream: `idle_unload.zig:32  pub const Manager`.
pub struct Manager {
    inner: Arc<Inner>,
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl Manager {
    /// Starts the idle timer for `idle_s` seconds; 0 and negative keep the
    /// manager off.
    ///
    /// Upstream: `idle_unload.zig:131  pub fn start`.
    pub fn start(host: Arc<dyn Host>, idle_s: i64) -> Option<Manager> {
        if idle_s <= 0 {
            return None;
        }
        let inner = Arc::new(Inner {
            host,
            idle_s,
            mutex: Mutex::new(InnerState {
                state: State::Resident,
                active: 0,
                stopped: false,
                halt_sent: false,
                parked: false,
                last_activity_ns: now_ns(),
            }),
            cond: Condvar::new(),
        });
        let timer_inner = Arc::clone(&inner);
        let thread = std::thread::Builder::new()
            .name("tf-idle-unload".into())
            .spawn(move || timer(timer_inner))
            .ok()?;
        Some(Manager {
            inner,
            thread: Mutex::new(Some(thread)),
        })
    }

    /// The manager's host.
    pub fn host(&self) -> Arc<dyn Host> {
        Arc::clone(&self.inner.host)
    }

    /// A request starts engine work: raises `active` and refreshes the idle
    /// deadline; the route's `end` must follow.
    ///
    /// Upstream: `idle_unload.zig:72  pub fn begin`.
    pub fn begin(&self) {
        let mut s = self.inner.lock();
        if s.state == State::Unloading && !s.parked {
            s.state = State::Resident;
        }
        s.active += 1;
        s.last_activity_ns = now_ns();
    }

    /// The request ended, any outcome: drops `active` and restarts the idle window.
    ///
    /// Upstream: `idle_unload.zig:81  pub fn end`.
    pub fn end(&self) {
        let mut s = self.inner.lock();
        s.active = s.active.saturating_sub(1);
        s.last_activity_ns = now_ns();
        self.inner.cond.notify_all();
    }

    /// Whether the server's engine is the parked stub; this check alone does
    /// not lease the engine.
    ///
    /// Upstream: `idle_unload.zig:90  pub fn isParked`.
    pub fn is_parked(&self) -> bool {
        self.inner.lock().parked
    }

    /// The resident engine's status read under the manager's lock, so the park
    /// cannot close it mid-read; parked: the default status.
    ///
    /// Upstream: `idle_unload.zig:97  pub fn readStatus`.
    pub fn read_status(&self, stream_tokens: &mut [u32]) -> Status {
        self.read_status_parked(stream_tokens).0
    }

    /// `read_status`, and whether the parked stub answered it: its zero
    /// counts describe no engine, even while it closes.
    ///
    /// Upstream: `idle_unload.zig:103  pub fn readStatusParked`.
    pub fn read_status_parked(&self, stream_tokens: &mut [u32]) -> (Status, bool) {
        let s = self.inner.lock();
        if s.parked {
            return (Status::default(), true);
        }
        let engine = self.inner.host.engine();
        (engine.status(stream_tokens), false)
    }

    /// The resident engine's memory read under the manager's lock; parked:
    /// None (the stub holds no weights).
    ///
    /// Upstream: `idle_unload.zig:117  pub fn readMemory`.
    pub fn read_memory(&self, reset_peak: bool) -> Option<Memory> {
        let s = self.inner.lock();
        if s.parked {
            return None;
        }
        let engine = self.inner.host.engine();
        engine.memory(reset_peak)
    }

    /// Copies the loaded benchmark inventory while unload is excluded; a
    /// parked engine cannot attest a loaded world.
    ///
    /// Upstream: `idle_unload.zig:110  pub fn readBenchmark`.
    pub fn read_benchmark(&self) -> tensorfold_core::benchmark_info::Snapshot {
        let s = self.inner.lock();
        if s.parked {
            return tensorfold_core::benchmark_info::Snapshot::default();
        }
        let info = self.inner.host.info();
        tensorfold_core::benchmark_info::Snapshot {
            ranks: info.benchmark_ranks,
            group: info.benchmark_group,
        }
    }

    /// The resident engine's info under the manager's lock; the reload swaps
    /// `srv.info` under the same lock.
    ///
    /// Upstream: `idle_unload.zig:128  pub fn readInfo`.
    pub fn read_info(&self) -> Info {
        let _guard = self.inner.lock();
        self.inner.host.info()
    }

    /// The current lifecycle state (test/observability seam).
    pub fn state(&self) -> State {
        self.inner.lock().state
    }

    /// Engine-using requests currently active (test/observability seam).
    pub fn active(&self) -> u32 {
        self.inner.lock().active
    }

    /// A request's reload: the parked request drives the reopen; every
    /// fallible step runs before the engine publishes.
    ///
    /// Upstream: `idle_unload.zig:236  pub fn reload`.
    pub fn reload(&self, problem: &mut String) -> Result<(), ReloadError> {
        let mut s = self.inner.lock();
        while s.state == State::Loading {
            s = self
                .inner
                .cond
                .wait(s)
                .unwrap_or_else(|e| e.into_inner());
            if s.state == State::Resident {
                return Ok(());
            }
            if s.state == State::Unloaded {
                break;
            }
        }
        if s.state == State::Resident {
            return Ok(());
        }
        if s.state != State::Unloaded {
            *problem = wait_reason::UNLOADING_PROBLEM.to_string();
            return Err(ReloadError::ReloadFailed);
        }
        s.state = State::Loading;
        drop(s);
        let opened = match self.inner.host.open(problem) {
            Ok(Some(engine)) => engine,
            Ok(None) => {
                *problem = format!(
                    "the engine could not reload ({problem}); send the request again"
                );
                fail_reload(&self.inner);
                return Err(ReloadError::ReloadFailed);
            }
            Err(OpenError::Failed) => {
                fail_reload(&self.inner);
                return Err(ReloadError::EngineOpenFailed);
            }
        };
        if !self.inner.host.attach_recall(&opened) {
            self.inner.host.close_candidate(opened);
            *problem =
                "the reopened engine does not draft from the recall record; send the request again"
                    .to_string();
            fail_reload(&self.inner);
            return Err(ReloadError::ReloadFailed);
        }
        let mut info = opened.info();
        let old = self.inner.host.info();
        info.thinking_switch = old.thinking_switch; // the chat template's facts, read once at start-up
        info.thinking_applicable = old.thinking_applicable;
        let keep_warm_s = self.inner.host.keep_warm_s();
        let keepalive = if keep_warm_s > 0 {
            opened.keepalive().map(|target| {
                Keepalive::start(
                    target,
                    Duration::from_secs(keep_warm_s.max(0) as u64),
                )
            })
        } else {
            None
        };
        let mut s = self.inner.lock();
        if s.state == State::Stopped {
            // the server stopped while the weights loaded: close the
            // candidate at once
            drop(s);
            if let Some(mut k) = keepalive {
                k.stop();
            }
            self.inner.host.close_candidate(opened);
            return Err(ReloadError::ReloadFailed);
        }
        s.parked = false; // the swap publishes the resident engine: the stub reads end here
        s.state = State::Resident;
        s.halt_sent = false;
        s.last_activity_ns = now_ns();
        self.inner.host.publish(Arc::clone(&opened), info.clone());
        self.inner.host.witness_bump(&info);
        self.inner.host.attach_load(&opened);
        self.inner.host.set_keepalive(keepalive);
        self.inner.host.replace(opened);
        drop(s);
        self.inner.cond.notify_all();
        crate::log::line("idle reload: the model is resident again");
        Ok(())
    }

    /// A request's wake: reloads the parked server; empty means resident, else
    /// the reason.
    ///
    /// Upstream: `idle_unload.zig:316  pub fn wakeReload`.
    pub fn wake_reload(&self) -> String {
        let mut problem = String::new();
        match self.reload(&mut problem) {
            Ok(()) => String::new(),
            Err(_) => {
                if problem.is_empty() {
                    problem = "the engine could not reload; send the request again".to_string();
                }
                crate::log::line(&format!("idle reload failed: {problem}"));
                problem
            }
        }
    }

    /// The drain waits for a transition, then halts only the resident current
    /// owner under its lifetime lock.
    ///
    /// Upstream: `idle_unload.zig:331  pub fn haltHeld`.
    pub fn halt_held(&self, reason: &str) {
        let mut s = self.inner.lock();
        while s.state == State::Loading || s.state == State::Unloading {
            s = self
                .inner
                .cond
                .wait(s)
                .unwrap_or_else(|e| e.into_inner());
        }
        if s.state != State::Resident || s.parked || s.halt_sent {
            return;
        }
        if self.inner.host.halt_held(reason) {
            s.halt_sent = true;
        }
    }

    /// Stops and joins only the timer; the parked stub remains valid until all
    /// server readers end.
    ///
    /// Upstream: `idle_unload.zig:345  pub fn stopTimer`.
    pub fn stop_timer(&self) {
        {
            let mut s = self.inner.lock();
            s.stopped = true;
            self.inner.cond.notify_all();
        }
        let handle = self.thread.lock().unwrap().take();
        if let Some(thread) = handle {
            let _ = thread.join();
        }
    }

    /// Stops the timer and marks the manager stopped after the caller has
    /// joined every request and reload user.
    ///
    /// Upstream: `idle_unload.zig:356  pub fn stop`.
    pub fn stop(&self) {
        self.stop_timer();
        let mut s = self.inner.lock();
        s.state = State::Stopped;
        self.inner.cond.notify_all();
    }
}

impl Drop for Manager {
    fn drop(&mut self) {
        self.stop_timer();
    }
}

/// Sets up the manager without owning the caller's serving scope.
///
/// Upstream: `idle_unload.zig:156  pub fn startServer`.
pub fn start_server(idle_s: i64, host: Option<Arc<dyn Host>>) -> (Startup, Option<Manager>) {
    if idle_s <= 0 {
        return (Startup::Disabled, None);
    }
    let Some(host) = host else {
        return (Startup::NoReopen, None);
    };
    match Manager::start(host, idle_s) {
        Some(manager) => (Startup::Enabled, Some(manager)),
        None => (Startup::OutOfMemory, None),
    }
}

fn fail_reload(inner: &Inner) {
    let mut s = inner.lock();
    if s.state == State::Loading {
        s.state = State::Unloaded;
    }
    drop(s);
    inner.cond.notify_all();
}

/// The idle timer: re-arms after every activity; parks when a whole window
/// passed with no request.
///
/// Upstream: `idle_unload.zig:167  fn timer`.
fn timer(inner: Arc<Inner>) {
    loop {
        let mut s = inner.lock();
        while !s.stopped && (s.state != State::Resident || s.active > 0) {
            s = inner
                .cond
                .wait(s)
                .unwrap_or_else(|e| e.into_inner());
        }
        if s.stopped {
            return;
        }
        let window = window_ns(inner.idle_s);
        while !s.stopped && s.state == State::Resident && s.active == 0 {
            let elapsed = now_ns().wrapping_sub(s.last_activity_ns);
            if elapsed >= window {
                break;
            }
            let remaining = (window - elapsed).max(1);
            let wait = Duration::from_nanos(
                u64::try_from(remaining.min(100_000_000)).unwrap_or(100_000_000),
            );
            let (guard, _) = inner
                .cond
                .wait_timeout(s, wait)
                .unwrap_or_else(|e| e.into_inner());
            s = guard;
        }
        if s.stopped {
            return;
        }
        if s.active > 0 || s.state != State::Resident || now_ns().wrapping_sub(s.last_activity_ns) < window
        {
            continue;
        }
        s.state = State::Unloading;
        drop(s);
        park(&inner);
    }
}

/// Closes the resident engine and swaps the stand-in in; the timer thread is
/// the only caller.
///
/// Upstream: `idle_unload.zig:196  fn park`.
fn park(inner: &Arc<Inner>) {
    let host = &inner.host;
    let mut s = inner.lock();
    if s.state != State::Unloading {
        return; // a request began: it wins, the window restarts
    }
    if !s.parked {
        let stub: Arc<dyn Engine> = Arc::new(Stub { info: host.info() });
        host.detach_load(false); // the resident engine stops writing before it closes; unknown, not parked, until closed
        host.set_engine(stub);
        host.stop_keepalive(); // each resident cycle owns a fresh ticker; it must stop before this engine closes
        s.parked = true;
    }
    drop(s);
    host.close_held(); // the weights leave here, outside the lock: the reload opens with them gone
    let mut s = inner.lock();
    if s.state == State::Unloading {
        s.state = State::Unloaded;
        host.mark_parked(); // a request can reload from here, so a shaper may send its wake from here
    }
    drop(s);
    inner.cond.notify_all();
    crate::log::line("idle unload: the engine is closed; the next request reloads it");
}

/// The parked stand-in: refuses every submit, reports the server unavailable,
/// holds no weights.
///
/// Upstream: `idle_unload.zig:370  const Stub`.
struct Stub {
    info: Info,
}

impl Engine for Stub {
    fn info(&self) -> Info {
        self.info.clone()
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
        // the parked stub's answer, no closed-engine read
        Status::default()
    }

    fn memory(&self, _reset_peak: bool) -> Option<Memory> {
        None
    }
}

#[cfg(test)]
#[path = "idle_unload_cases.rs"]
mod cases;
