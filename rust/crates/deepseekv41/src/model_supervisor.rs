//! An owned host thread turns a published context fault into fail-fast without
//! waiting for an HTTP health poll.
//!
//! Port of `zig/src/families/deepseek_v41/model_supervisor.zig` (82 lines) and
//! the host-testable cases of `model_supervisor_test.zig` (288 lines). The
//! Zig `ctx`/function-pointer pair becomes the [`Host`] trait, and `anyerror`
//! becomes [`SupervisorError`]. The POSIX stop-signal handler
//! (`installStopSignals`) is not ported: no signal FFI is used, so
//! [`STOP_SIGNAL`] is set by in-process callers only (tests pass their own
//! flag through [`Supervisor::with_signal`]).

use crate::round_progress::Progress;
use std::fmt;
use std::io;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

/// Set by `installStopSignals`' handler (tf-dsv41 follow / generate); every
/// supervisor reads it, nothing waits on it (`model_supervisor.zig:5  pub var
/// stop_signal`).
pub static STOP_SIGNAL: AtomicBool = AtomicBool::new(false);

/// An error the supervisor reports: the upstream names plus an owned carrier
/// for any other transport error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SupervisorError {
    StopRequested,
    CudaContextLost,
    StalledRound,
    BackendFailed,
    CudaFailed,
    /// Any other error's name (`@errorName`), preserved as the first report.
    Other(String),
}

impl SupervisorError {
    /// The upstream error's name.
    pub fn name(&self) -> &str {
        match self {
            SupervisorError::StopRequested => "StopRequested",
            SupervisorError::CudaContextLost => "CudaContextLost",
            SupervisorError::StalledRound => "StalledRound",
            SupervisorError::BackendFailed => "BackendFailed",
            SupervisorError::CudaFailed => "CudaFailed",
            SupervisorError::Other(name) => name,
        }
    }
}

impl fmt::Display for SupervisorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for SupervisorError {}

/// The model-side callbacks the supervisor polls: readiness and the one-time
/// failure notification (`model_supervisor.zig:28` field pair `healthy`/`fail`).
pub trait Host: Send + Sync {
    /// Whether the backend context is still healthy.
    fn healthy(&self) -> bool;
    /// Called once with the failure that ended supervision.
    fn fail(&self, err: &SupervisorError);
}

impl<T: Host + ?Sized> Host for Arc<T> {
    fn healthy(&self) -> bool {
        (**self).healthy()
    }

    fn fail(&self, err: &SupervisorError) {
        (**self).fail(err);
    }
}

struct State<H: Host> {
    host: H,
    progress: Option<Arc<Progress>>,
    stall_ns: u64,
    signal: Option<Arc<AtomicBool>>,
    stopping: AtomicBool,
    failed: AtomicBool,
    notified: AtomicBool,
    pending: Mutex<Option<SupervisorError>>,
}

/// The supervisor state machine and its owned host thread
/// (`model_supervisor.zig:25  pub const Supervisor`).
pub struct Supervisor<H: Host + 'static> {
    state: Arc<State<H>>,
    /// The owned poll thread, present from [`Supervisor::start`] until
    /// [`Supervisor::stop`] joins it.
    pub thread: Option<JoinHandle<()>>,
}

impl<H: Host + 'static> Supervisor<H> {
    /// A supervisor reading the global stop flag, with no progress and no
    /// stall timeout.
    pub fn new(host: H) -> Self {
        Supervisor {
            state: Arc::new(State {
                host,
                progress: None,
                stall_ns: 0,
                signal: None,
                stopping: AtomicBool::new(false),
                failed: AtomicBool::new(false),
                notified: AtomicBool::new(false),
                pending: Mutex::new(None),
            }),
            thread: None,
        }
    }

    /// Sets the progress source polled for stalled owned work.
    ///
    /// # Panics
    /// When called after [`Supervisor::start`] has shared the state with the
    /// poll thread.
    pub fn with_progress(mut self, progress: Arc<Progress>) -> Self {
        Arc::get_mut(&mut self.state)
            .expect("supervisor configuration must be set before start")
            .progress = Some(progress);
        self
    }

    /// Sets the stall timeout in nanoseconds (`0` disables it).
    ///
    /// # Panics
    /// When called after [`Supervisor::start`] has shared the state with the
    /// poll thread.
    pub fn with_stall_ns(mut self, stall_ns: u64) -> Self {
        Arc::get_mut(&mut self.state)
            .expect("supervisor configuration must be set before start")
            .stall_ns = stall_ns;
        self
    }

    /// Reads `signal` instead of the global [`STOP_SIGNAL`].
    ///
    /// # Panics
    /// When called after [`Supervisor::start`] has shared the state with the
    /// poll thread.
    pub fn with_signal(mut self, signal: Arc<AtomicBool>) -> Self {
        Arc::get_mut(&mut self.state)
            .expect("supervisor configuration must be set before start")
            .signal = Some(signal);
        self
    }

    /// `model_supervisor.zig:42  pub fn start`.
    ///
    /// # Errors
    /// The OS thread-spawn error.
    ///
    /// # Panics
    /// When a thread is already running (upstream's `assert(s.thread ==
    /// null)`).
    pub fn start(&mut self) -> io::Result<()> {
        assert!(self.thread.is_none(), "supervisor thread already started");
        let state = Arc::clone(&self.state);
        let handle = thread::Builder::new()
            .name("model-supervisor".to_owned())
            .spawn(move || run(state))?;
        self.thread = Some(handle);
        Ok(())
    }

    /// The model joins this before its TP session, context or callback owner
    /// can be destroyed (`model_supervisor.zig:47  pub fn stop`).
    pub fn stop(&mut self) {
        self.state.stopping.store(true, Ordering::Release);
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }

    /// Fatal backend errors withdraw readiness immediately; the owned thread
    /// performs the potentially blocking exit (`model_supervisor.zig:55  pub fn
    /// report`).
    pub fn report(&self, err: SupervisorError) {
        {
            let mut pending = self
                .state
                .pending
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if pending.is_none() {
                *pending = Some(err);
            }
        }
        self.state.failed.store(true, Ordering::Release);
    }

    /// Publish failure before notification; readiness refuses even while the
    /// exit callback is blocked (`model_supervisor.zig:73  pub fn check`).
    pub fn check(&self) -> bool {
        check(&self.state)
    }

    /// The sticky failure flag (upstream's `failed` atomic).
    pub fn failed(&self) -> bool {
        self.state.failed.load(Ordering::Acquire)
    }

    /// The configured stall timeout in nanoseconds (`0` disables it).
    pub fn stall_ns(&self) -> u64 {
        self.state.stall_ns
    }
}

fn failure<H: Host>(state: &State<H>) -> Option<SupervisorError> {
    {
        let pending = state.pending.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(err) = pending.as_ref() {
            return Some(err.clone());
        }
    }
    let signal = state.signal.as_deref().unwrap_or(&STOP_SIGNAL);
    if signal.load(Ordering::Acquire) {
        return Some(SupervisorError::StopRequested);
    }
    if !state.host.healthy() {
        return Some(SupervisorError::CudaContextLost);
    }
    let progress = state.progress.as_ref()?;
    let phase = progress.stalled(state.stall_ns)?;
    #[cfg(not(test))]
    eprintln!("DeepSeek: no progress in {phase}; withdrawing readiness and exiting");
    let _ = phase;
    Some(SupervisorError::StalledRound)
}

fn check<H: Host>(state: &State<H>) -> bool {
    let Some(err) = failure(state) else {
        return false;
    };
    state.failed.store(true, Ordering::Release);
    if !state.notified.swap(true, Ordering::AcqRel) {
        state.host.fail(&err);
    }
    true
}

fn run<H: Host>(state: Arc<State<H>>) {
    while !state.stopping.load(Ordering::Acquire) {
        if check(&state) {
            return;
        }
        thread::sleep(Duration::from_millis(100));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::round_progress::Phase;
    use std::sync::atomic::AtomicU32;
    use std::time::Instant;

    struct Case {
        healthy: AtomicBool,
        calls: AtomicU32,
        before_health: AtomicBool,
        failure: Mutex<Option<SupervisorError>>,
    }

    impl Default for Case {
        fn default() -> Self {
            Case {
                healthy: AtomicBool::new(true),
                calls: AtomicU32::new(0),
                before_health: AtomicBool::new(false),
                failure: Mutex::new(None),
            }
        }
    }

    impl Host for Case {
        fn healthy(&self) -> bool {
            self.healthy.load(Ordering::Acquire)
        }

        fn fail(&self, err: &SupervisorError) {
            self.before_health
                .store(self.healthy.load(Ordering::Acquire), Ordering::Release);
            *self.failure.lock().unwrap_or_else(|e| e.into_inner()) = Some(err.clone());
            self.calls.fetch_add(1, Ordering::AcqRel);
        }
    }

    fn failure_of(c: &Case) -> Option<SupervisorError> {
        c.failure
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    fn wait(c: &Case) {
        let until = Instant::now() + Duration::from_secs(5);
        while c.calls.load(Ordering::Acquire) == 0 {
            if Instant::now() >= until {
                panic!("MissingFailureNotification");
            }
            thread::sleep(Duration::from_millis(1));
        }
    }

    /// Mirrors model_supervisor_test.zig:27: a sticky context fault reaches the
    /// callback once after health is withdrawn. The `tp.Fate` per-rank
    /// notification and the child exit counter are skipped (no transport /
    /// fail-fast Fate layer).
    #[test]
    fn model_supervisor_a_sticky_context_fault_reaches_the_callback_once_after_health_is_withdrawn() {
        let c = Arc::new(Case::default());
        let s = Supervisor::new(Arc::clone(&c));
        assert!(!s.check());
        c.healthy.store(false, Ordering::Release);
        assert!(s.check());
        assert!(s.check());
        assert_eq!(c.calls.load(Ordering::Acquire), 1);
        assert!(!c.before_health.load(Ordering::Acquire));
        assert_eq!(failure_of(&c), Some(SupervisorError::CudaContextLost));
    }

    /// Mirrors model_supervisor_test.zig:45.
    #[test]
    fn model_supervisor_a_stop_signal_is_reported_once_as_stop_requested_ahead_of_a_context_fault() {
        let c = Arc::new(Case::default());
        let sig = Arc::new(AtomicBool::new(false));
        let s = Supervisor::new(Arc::clone(&c)).with_signal(Arc::clone(&sig));
        assert!(!s.check());
        sig.store(true, Ordering::Release);
        c.healthy.store(false, Ordering::Release);
        assert!(s.check());
        assert!(s.check());
        assert_eq!(c.calls.load(Ordering::Acquire), 1);
        assert_eq!(failure_of(&c), Some(SupervisorError::StopRequested));
        assert!(s.failed());
    }

    /// Mirrors model_supervisor_test.zig:57: skipped, needs the `tp` socket /
    /// `tp.Fate` fail-fast collective abort across two ranks.
    #[test]
    #[ignore = "requires tp.bootstrap socket listener and tp.Fate collective abort (not ported)"]
    fn model_supervisor_a_stop_on_rank_1_aborts_both_ranks_collectives_and_ends_both_through_fail_fast()
    {
    }

    /// Mirrors model_supervisor_test.zig:95: skipped, needs POSIX
    /// fork/pipe/sigaction and `model_supervisor.installStopSignals`.
    #[test]
    #[ignore = "requires posix fork/sigaction signal handlers (signal FFI deliberately not ported)"]
    fn model_supervisor_the_stop_handler_raises_the_flag_the_supervisor_reads_and_a_second_signal_kills()
    {
    }

    /// Mirrors model_supervisor_test.zig:124.
    #[test]
    fn model_supervisor_a_live_independent_thread_notices_a_fault_without_a_health_poll() {
        let c = Arc::new(Case::default());
        let mut s = Supervisor::new(Arc::clone(&c));
        s.start().expect("thread spawn");
        c.healthy.store(false, Ordering::Release);
        wait(&c);
        assert_eq!(c.calls.load(Ordering::Acquire), 1);
        s.stop();
    }

    /// Mirrors model_supervisor_test.zig:135.
    #[test]
    fn model_supervisor_a_healthy_idle_owner_stops_and_joins_without_firing() {
        let c = Arc::new(Case::default());
        let mut s = Supervisor::new(Arc::clone(&c));
        s.start().expect("thread spawn");
        s.stop();
        assert!(s.thread.is_none());
        c.healthy.store(false, Ordering::Release);
        assert_eq!(c.calls.load(Ordering::Acquire), 0);
    }

    /// Mirrors model_supervisor_test.zig:144.
    #[test]
    fn model_supervisor_stalled_owned_work_exits_without_health_polling_while_healthy_idle_work_stays_alive()
    {
        let c = Arc::new(Case::default());
        let p = Arc::new(Progress::new());
        let mut s = Supervisor::new(Arc::clone(&c))
            .with_progress(Arc::clone(&p))
            .with_stall_ns(1_000_000);
        assert!(!s.check());
        let work = p.begin_at(Phase::Round, 0);
        s.start().expect("thread spawn");
        wait(&c);
        assert_eq!(failure_of(&c), Some(SupervisorError::StalledRound));
        assert!(s.failed());
        s.stop();
        work.end();
    }

    /// Mirrors model_supervisor_test.zig:162: skipped, needs `lanes.Engine`,
    /// `engine_api.LaneHost`, `cuda.Model` and `model_health.serving`.
    #[test]
    #[ignore = "requires lanes engine admission, engine_api LaneHost, cuda Model and model_health (not ported)"]
    fn model_supervisor_an_expired_work_scope_withdraws_native_readiness_and_admission_before_failure_handling()
    {
    }

    /// Mirrors model_supervisor_test.zig:207: skipped, needs Linux fork and
    /// `_exit(70)` exit-status inspection.
    #[test]
    #[ignore = "requires linux fork and child exit-status wait (OS host walk skipped)"]
    fn model_supervisor_the_owned_fatal_callback_exits_a_real_child_with_fail_fast_status_70() {}

    /// Mirrors model_supervisor_test.zig:235.
    #[test]
    fn model_supervisor_fatal_transport_reports_preserve_the_first_error_and_withdraw_readiness_before_notification()
    {
        let c = Arc::new(Case::default());
        let s = Supervisor::new(Arc::clone(&c));
        s.report(SupervisorError::BackendFailed);
        s.report(SupervisorError::CudaFailed);
        assert!(s.failed());
        assert_eq!(c.calls.load(Ordering::Acquire), 0);
        assert!(s.check());
        assert!(s.check());
        assert_eq!(failure_of(&c), Some(SupervisorError::BackendFailed));
        assert_eq!(c.calls.load(Ordering::Acquire), 1);
    }

    /// Mirrors model_supervisor_test.zig:251: skipped, needs Linux fork, the
    /// `cuda.nccl` callback FFI, `cuda_model.Model` and `model_health.failed`.
    #[test]
    #[ignore = "requires linux fork, cuda.nccl FFI, cuda_model and model_health (not ported)"]
    fn model_supervisor_the_real_model_fatal_callback_exits_without_synchronous_nccl_abort_when_fate_is_absent()
    {
    }
}
