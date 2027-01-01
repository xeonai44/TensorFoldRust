//! Readiness and process failure share the same owned model supervisor on
//! every rank.
//!
//! Port of `zig/src/families/deepseek_v41/model_health.zig` (44 lines) and
//! the host-testable cases of `model_health_test.zig` (103 lines):
//! `serving`, `context`, `failed`, `watch`, `attach`, `beginActivity`,
//! `endActivity` and `executionFailed`. The third upstream walk ("a failed
//! boot joins the supervisor before the session can close") drives the
//! unported CUDA mock driver and `Model.bootAborted`; it stays with the
//! device/runtime gap.
//!
//! Labelled adaptations:
//! - `ctx: *anyopaque` context pointers and `LaneHost` function-pointer pairs
//!   become a host [`Model`] record plus marker hooks [`Activity`]/[`Failure`]
//!   whose `begin`/`end`/`call` methods dispatch with an explicit `&Model`
//!   argument; the supervisor is a [`Supervisor`] trait implemented for the
//!   real [`crate::model_supervisor::Supervisor`] through a read-only
//!   `stall_ns` accessor.
//! - `session.fate` presence is a `fate` boolean on [`Model`]; the actual
//!   `tp.Fate` collective is not ported. [`failed`] takes `Option<&mut dyn
//!   Fate>` and returns the upstream fail-fast exit status [`EXIT_CODE`] (70)
//!   instead of calling `std.c._exit(70)`, so callers own the process exit.
//! - `anyerror` comparisons become error-name strings (`@errorName`), matching
//!   the crate's `lockstep::is_fatal` convention; reporting maps names to
//!   [`SupervisorError`] and preserves unknown names as `Other`.

use crate::lockstep;
use crate::model_supervisor::{Host, SupervisorError};
use crate::round_progress::{Phase, Progress};

/// The upstream fail-fast exit status (`std.c._exit(70)` in `failed`).
pub const EXIT_CODE: i32 = 70;

/// The supervisor facts and notification `model_health` reads
/// (`model_health.zig` `m.supervisor`).
pub trait Supervisor {
    /// Whether a fatal failure has already been published.
    fn failed(&self) -> bool;
    /// The stall timeout in nanoseconds (`0` disables the watchdog).
    fn stall_ns(&self) -> u64;
    /// Reports a fatal execution error to the supervisor.
    fn report(&self, err: SupervisorError);
}

impl<H: Host + 'static> Supervisor for crate::model_supervisor::Supervisor<H> {
    fn failed(&self) -> bool {
        crate::model_supervisor::Supervisor::failed(self)
    }

    fn stall_ns(&self) -> u64 {
        crate::model_supervisor::Supervisor::stall_ns(self)
    }

    fn report(&self, err: SupervisorError) {
        crate::model_supervisor::Supervisor::report(self, err)
    }
}

/// The process-failure sink (`session.fate.fatal` in `model_health.failed`).
pub trait Fate {
    /// Publishes the fatal reason and error name.
    fn fatal(&mut self, reason: &str, err: &str);
}

/// The host-visible part of `cuda_model.Model` that model health touches.
pub struct Model<'a> {
    /// `m.ctx.healthy()`: whether the backend context is healthy.
    pub healthy: bool,
    /// `m.progress`: owned round/prefill progress.
    pub progress: Progress,
    /// `m.runner.progress != null`: launches are timed by `m.progress`.
    pub runner_progress: bool,
    /// `m.f.progress != null`: the forward's progress pointer (follows the runner).
    pub f_progress: bool,
    /// `m.session.fate != null`: a fail-fast fate is attached.
    pub fate: bool,
    /// `m.supervisor`: the optional owned supervisor.
    pub supervisor: Option<&'a dyn Supervisor>,
}

/// `engine_api.LaneHost`'s activity hook (`model_health.zig:32 attach`).
///
/// Upstream stores a context pointer and `beginActivity`/`endActivity`
/// callbacks; here the hook is a marker and the methods take the model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Activity;

impl Activity {
    /// `beginActivity` (`model_health.zig:35`): opens a round scope.
    pub fn begin(&self, m: &Model<'_>) {
        begin_activity(m);
    }

    /// `endActivity` (`model_health.zig:39`): closes the scope without its guard.
    pub fn end(&self, m: &Model<'_>) {
        end_activity(m);
    }
}

/// `engine_api.LaneHost`'s failure hook (`model_health.zig:33 attach`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Failure;

impl Failure {
    /// `executionFailed` (`model_health.zig:43`): reports fatal lane errors.
    pub fn call(&self, m: &Model<'_>, err: &str) {
        execution_failed(m, err);
    }
}

/// The host side of `engine_api.LaneHost` that `attach` writes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LaneHost {
    pub activity: Option<Activity>,
    pub failure: Option<Failure>,
}

/// Whether requests may be served: the context is healthy and the
/// supervisor has not failed (`model_health.zig:8  pub fn serving`).
#[must_use]
pub fn serving(m: &Model<'_>) -> bool {
    m.healthy && m.supervisor.is_none_or(|s| !s.failed())
}

/// Whether the backend context itself is healthy
/// (`model_health.zig:12  pub fn context`).
#[must_use]
pub fn context(m: &Model<'_>) -> bool {
    m.healthy
}

/// The fatal reason text `failed` publishes (`model_health.zig:17`).
#[must_use]
pub fn failure_reason(err: &str) -> &'static str {
    match err {
        "CudaContextLost" => "CUDA context",
        "StalledRound" => "round progress",
        "StopRequested" => "a stop signal (SIGTERM or SIGINT)",
        _ => "execution",
    }
}

/// Publishes the fatal error to the session fate when one is attached, then
/// returns the upstream `_exit(70)` status (`model_health.zig:15  pub fn
/// failed`).
///
/// The caller performs the process exit; this host module never terminates
/// the test process.
pub fn failed(fate: Option<&mut dyn Fate>, err: &str) -> i32 {
    if let Some(f) = fate {
        f.fatal(failure_reason(err), err);
    }
    EXIT_CODE
}

/// The stall watchdog's scopes reach the runner and follower only when it is
/// on; off, a launch costs one null check (`model_health.zig:25  pub fn watch`).
pub fn watch(m: &mut Model<'_>) {
    let on = m.supervisor.is_some_and(|s| s.stall_ns() > 0);
    m.runner_progress = on;
    m.f_progress = m.runner_progress;
}

/// The lane host's work scopes follow the watchdog; its fatal round errors
/// reach the supervisor only under fail-fast (`model_health.zig:32  pub fn
/// attach`).
pub fn attach(m: &Model<'_>, h: &mut LaneHost) {
    h.activity = if m.runner_progress {
        Some(Activity)
    } else {
        None
    };
    h.failure = if m.fate { Some(Failure) } else { None };
}

/// `model_health.zig:35  fn beginActivity`.
fn begin_activity(m: &Model<'_>) {
    m.progress.begin_detached(Phase::Round);
}

/// `model_health.zig:39  fn endActivity`.
fn end_activity(m: &Model<'_>) {
    m.progress.end_detached();
}

/// Maps an error name to the supervisor's owned error (`@errorName` in Zig).
fn supervisor_error(name: &str) -> SupervisorError {
    match name {
        "StopRequested" => SupervisorError::StopRequested,
        "CudaContextLost" => SupervisorError::CudaContextLost,
        "StalledRound" => SupervisorError::StalledRound,
        "BackendFailed" => SupervisorError::BackendFailed,
        "CudaFailed" => SupervisorError::CudaFailed,
        other => SupervisorError::Other(other.to_owned()),
    }
}

/// `model_health.zig:43  fn executionFailed`.
fn execution_failed(m: &Model<'_>, err: &str) {
    if lockstep::is_fatal(err) {
        if let Some(s) = m.supervisor {
            s.report(supervisor_error(err));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model_supervisor::Supervisor as ModelSupervisor;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

    struct Case {
        healthy: AtomicBool,
        calls: AtomicU32,
    }

    impl Case {
        fn new() -> Self {
            Case {
                healthy: AtomicBool::new(true),
                calls: AtomicU32::new(0),
            }
        }
    }

    impl Host for Case {
        fn healthy(&self) -> bool {
            self.healthy.load(Ordering::Acquire)
        }

        fn fail(&self, _err: &SupervisorError) {
            self.calls.fetch_add(1, Ordering::AcqRel);
        }
    }

    struct CaseFate {
        calls: Vec<(String, String)>,
    }

    impl Fate for CaseFate {
        fn fatal(&mut self, reason: &str, err: &str) {
            self.calls.push((reason.to_owned(), err.to_owned()));
        }
    }

    fn hosted<'a>(m: &mut Model<'a>, host: &mut LaneHost) {
        watch(m);
        attach(m, host);
    }

    /// Mirrors `model_health_test.zig:32`: with the watchdog off and no Fate,
    /// no launch, lane round or fatal error reaches the supervisor.
    #[test]
    fn with_the_watchdog_off_and_no_fate_no_launch_lane_round_or_fatal_error_reaches_the_supervisor()
     {
        let case = Arc::new(Case::new());
        let supervisor = ModelSupervisor::new(Arc::clone(&case)).with_stall_ns(0);
        let mut m = Model {
            healthy: true,
            progress: Progress::new(),
            runner_progress: true,
            f_progress: true,
            fate: false,
            supervisor: Some(&supervisor),
        };
        let mut host = LaneHost::default();
        hosted(&mut m, &mut host);
        assert!(!m.runner_progress && !m.f_progress);
        assert!(host.activity.is_none() && host.failure.is_none());
        if let Some(f) = host.failure {
            f.call(&m, "CudaFailed");
        }
        assert!(!supervisor.check());
        assert_eq!(0, case.calls.load(Ordering::Acquire));
    }

    /// Mirrors `model_health_test.zig:54`: an enabled watchdog owns launches
    /// and lane rounds, and a Fate takes fatal errors only.
    #[test]
    fn an_enabled_watchdog_owns_launches_and_lane_rounds_and_a_fate_takes_fatal_errors_only() {
        let case = Arc::new(Case::new());
        let supervisor = ModelSupervisor::new(Arc::clone(&case)).with_stall_ns(1_000_000_000);
        let mut m = Model {
            healthy: true,
            progress: Progress::new(),
            runner_progress: true,
            f_progress: true,
            fate: true,
            supervisor: Some(&supervisor),
        };
        let mut host = LaneHost::default();
        hosted(&mut m, &mut host);
        assert!(m.runner_progress && m.f_progress);
        let activity = host.activity.expect("activity hook");
        activity.begin(&m);
        assert_eq!(1, m.progress.active());
        activity.end(&m);
        assert_eq!(0, m.progress.active());
        let failure = host.failure.expect("failure hook");
        failure.call(&m, "GpuFailed");
        assert!(!supervisor.failed());
        failure.call(&m, "CudaFailed");
        assert!(supervisor.failed());
        assert!(supervisor.check());
        assert_eq!(1, case.calls.load(Ordering::Acquire));
    }

    /// Port-added: readiness reads context health first and then supervisor
    /// failure; `failed` maps each upstream error name to its reason text and
    /// returns status 70 after notifying the fate.
    #[test]
    fn port_added_serving_context_and_failure_reason_mapping() {
        let case = Arc::new(Case::new());
        let supervisor = ModelSupervisor::new(Arc::clone(&case)).with_stall_ns(0);
        let mut m = Model {
            healthy: true,
            progress: Progress::new(),
            runner_progress: false,
            f_progress: false,
            fate: false,
            supervisor: Some(&supervisor),
        };
        assert!(serving(&m) && context(&m));
        m.healthy = false;
        assert!(!serving(&m) && !context(&m));
        m.healthy = true;
        supervisor.report(SupervisorError::CudaFailed);
        assert!(!serving(&m) && context(&m));

        let mut fate = CaseFate { calls: Vec::new() };
        assert_eq!(EXIT_CODE, failed(None, "anything"));
        assert_eq!(EXIT_CODE, failed(Some(&mut fate), "CudaContextLost"));
        assert_eq!(EXIT_CODE, failed(Some(&mut fate), "StalledRound"));
        assert_eq!(EXIT_CODE, failed(Some(&mut fate), "StopRequested"));
        assert_eq!(EXIT_CODE, failed(Some(&mut fate), "GpuFailed"));
        assert_eq!(
            fate.calls,
            [
                ("CUDA context".to_owned(), "CudaContextLost".to_owned()),
                ("round progress".to_owned(), "StalledRound".to_owned()),
                (
                    "a stop signal (SIGTERM or SIGINT)".to_owned(),
                    "StopRequested".to_owned()
                ),
                ("execution".to_owned(), "GpuFailed".to_owned()),
            ]
        );
        assert_eq!(failure_reason("OutOfMemory"), "execution");
    }

    /// Port-added: every fatal lockstep name reports through the supervisor
    /// only when one is attached, and non-fatal names never report.
    #[test]
    fn port_added_execution_failed_reports_only_fatal_names_with_a_supervisor() {
        let case = Arc::new(Case::new());
        let supervisor = ModelSupervisor::new(Arc::clone(&case)).with_stall_ns(0);
        let m = Model {
            healthy: true,
            progress: Progress::new(),
            runner_progress: false,
            f_progress: false,
            fate: false,
            supervisor: Some(&supervisor),
        };
        for name in ["NotInRam", "PoolExhausted", "GpuFailed", "CudaFailed"] {
            execution_failed(&m, name);
        }
        assert!(supervisor.failed());
        assert!(supervisor.check());
        assert_eq!(1, case.calls.load(Ordering::Acquire));
        // Without a supervisor, every fatal name is ignored safely.
        let other = Arc::new(Case::new());
        let none = ModelSupervisor::new(Arc::clone(&other)).with_stall_ns(0);
        let mut no_supervisor = Model {
            healthy: true,
            progress: Progress::new(),
            runner_progress: false,
            f_progress: false,
            fate: false,
            supervisor: None,
        };
        for name in lockstep::FATAL {
            execution_failed(&no_supervisor, name);
        }
        assert!(no_supervisor.supervisor.is_none());
        assert!(!none.check());
        assert_eq!(0, other.calls.load(Ordering::Acquire));
        // A name outside the fatal set never reports, even with a supervisor.
        no_supervisor.supervisor = Some(&none);
        execution_failed(&no_supervisor, "Mystery");
        assert!(!none.failed());
        assert!(!none.check());
        assert_eq!(0, other.calls.load(Ordering::Acquire));
    }
}
