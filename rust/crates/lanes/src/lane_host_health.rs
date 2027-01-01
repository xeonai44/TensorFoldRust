//! Host health and staleness admission for the lane host.
//!
//! Port of the health fields of `zig/src/core/lane_host_status.zig:47-49` and
//! the submit refusal order of `zig/src/core/lane_host.zig:219-222`, with the
//! host walk `zig/src/core/lane_host_health_test.zig:10`. The core crate's
//! `engine_status::HealthSource` carries the read/reason/stop source; this
//! module maps it into the status health triple and the admission refusal
//! order. Labelled adaptation: the port's `LaneHost` keeps a safe readiness
//! closure (`with_health`) and its `tensorfold_engine::Status` has no health
//! fields yet, so this helper exposes the triple explicitly without editing
//! the reserved `lane_host.rs`.

use tensorfold_core::engine_status::{HealthSource, Status as CoreStatus};
use tensorfold_engine::SubmitError;

/// The health fields of a lane host status read.
///
/// Upstream: `engine_status.zig:33`'s `healthy`, `failure` and `stop`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HealthFields {
    pub healthy: bool,
    pub failure: Option<&'static str>,
    pub stop: Option<&'static str>,
}

impl HealthFields {
    /// Build the status health triple: closing or stale makes the host
    /// unhealthy, and an attached backend source contributes its readiness and
    /// its failure/stop reasons.
    ///
    /// Upstream: `lane_host_status.zig:47-49`
    /// (`healthy = !closing and !stale and health.read`, then `failure` and
    /// `stop` from the source's optional readers).
    #[must_use]
    pub fn of(closing: bool, stale: bool, health: Option<&HealthSource>) -> HealthFields {
        HealthFields {
            healthy: !closing && !stale && health.is_none_or(HealthSource::is_healthy),
            failure: health.and_then(HealthSource::reason),
            stop: health.and_then(HealthSource::stop),
        }
    }

    /// Write the triple into a core status record.
    pub fn apply(&self, status: &mut CoreStatus) {
        status.healthy = self.healthy;
        status.failure = self.failure;
        status.stop = self.stop;
    }
}

/// The refusal order for a submission: closing/unhealthy is `Closed`, then
/// `Stale`, then `MemoryPressure`.
///
/// Upstream: `lane_host.zig:219-222` (`unavailable = closing or !health.read`,
/// then `Closed`, `Stale`, `MemoryPressure` in that order).
#[must_use]
pub fn submit_refusal(
    closing: bool,
    stale: bool,
    healthy: bool,
    memory_pressure: bool,
) -> Option<SubmitError> {
    let unavailable = closing || !healthy;
    if unavailable {
        Some(SubmitError::Closed)
    } else if stale {
        Some(SubmitError::Stale)
    } else if memory_pressure {
        Some(SubmitError::MemoryPressure)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::FixedClock;
    use crate::config::{Config, Model};
    use crate::fake::Fake;
    use crate::lane_host::LaneHost;
    use std::sync::atomic::{AtomicBool, Ordering};
    use tensorfold_engine::{Engine as _, Info, Request};

    static WALK_AVAILABLE: AtomicBool = AtomicBool::new(true);
    static WALK_REASON: AtomicBool = AtomicBool::new(true);
    static WALK_STOP: AtomicBool = AtomicBool::new(false);
    static STATUS_AVAILABLE: AtomicBool = AtomicBool::new(true);
    static STATUS_REASON: AtomicBool = AtomicBool::new(false);
    static STATUS_STOP: AtomicBool = AtomicBool::new(false);

    fn walk_read(_: *mut std::ffi::c_void) -> bool {
        WALK_AVAILABLE.load(Ordering::Acquire)
    }
    fn walk_reason(_: *mut std::ffi::c_void) -> Option<&'static str> {
        WALK_REASON
            .load(Ordering::Acquire)
            .then_some("backend unavailable")
    }
    fn walk_stop(_: *mut std::ffi::c_void) -> Option<&'static str> {
        WALK_STOP.load(Ordering::Acquire).then_some("draining")
    }
    fn status_read(_: *mut std::ffi::c_void) -> bool {
        STATUS_AVAILABLE.load(Ordering::Acquire)
    }
    fn status_reason(_: *mut std::ffi::c_void) -> Option<&'static str> {
        STATUS_REASON
            .load(Ordering::Acquire)
            .then_some("backend unavailable")
    }
    fn status_stop(_: *mut std::ffi::c_void) -> Option<&'static str> {
        STATUS_STOP.load(Ordering::Acquire).then_some("draining")
    }

    struct Sink;
    impl tensorfold_engine::EventSink for Sink {
        fn event(&mut self, _: u64, _: tensorfold_engine::Event<'_>) {}
    }

    fn host_with_health() -> LaneHost {
        let cfg: &'static Config = Box::leak(Box::new(
            Config::new(&Model::default(), 1, 0).expect("the test config"),
        ));
        let fake: &'static mut Fake = Box::leak(Box::new(Fake::new()));
        let clock: &'static mut FixedClock = Box::leak(Box::new(FixedClock::default()));
        let core = crate::engine::Engine::init(cfg, fake, clock);
        LaneHost::new(
            core,
            Info {
                lanes: 1,
                ..Info::default()
            },
        )
        .with_health(|| WALK_AVAILABLE.load(Ordering::Acquire))
    }

    /// Mirrors `lane_host_health_test.zig:10`: an unhealthy backend fails
    /// health and refuses a request before queue admission, with stale and
    /// unhealthy keeping their distinct refusal errors.
    #[test]
    fn an_unhealthy_backend_fails_health_and_refuses_a_request_before_queue_admission() {
        WALK_AVAILABLE.store(true, Ordering::Release);
        WALK_REASON.store(true, Ordering::Release);
        WALK_STOP.store(false, Ordering::Release);
        let source = HealthSource {
            ctx: std::ptr::null_mut(),
            read: walk_read,
            reason: Some(walk_reason),
            stop: Some(walk_stop),
        };
        let host = host_with_health();
        let status = host.status(&mut []);
        assert_eq!((status.running, status.waiting), (0, 0));
        let fields = HealthFields::of(false, host.stale.load(Ordering::Acquire), None);
        assert!(fields.healthy);
        let fields = HealthFields::of(false, host.stale.load(Ordering::Acquire), Some(&source));
        assert!(fields.healthy);
        assert_eq!(fields.failure, Some("backend unavailable"));
        assert_eq!(fields.stop, None);

        let request = || -> Box<Request<'static>> {
            let prompt: &'static [u32] = Box::leak(vec![1u32].into_boxed_slice());
            Box::new(Request {
                prompt,
                max_tokens: 1,
                ..Request::default()
            })
        };
        host.stale.store(true, Ordering::Release);
        let fields = HealthFields::of(false, host.stale.load(Ordering::Acquire), Some(&source));
        assert!(!fields.healthy);
        assert_eq!(
            host.submit(1, request(), Box::new(Sink)),
            Err(SubmitError::Stale)
        );
        host.stale.store(false, Ordering::Release);
        WALK_AVAILABLE.store(false, Ordering::Release);
        let fields = HealthFields::of(false, host.stale.load(Ordering::Acquire), Some(&source));
        assert!(!fields.healthy);
        assert_eq!(
            host.submit(2, request(), Box::new(Sink)),
            Err(SubmitError::Closed)
        );
        assert!(host.lock().queued.is_empty());
        assert!(host.lock().admitted.is_empty());
        let status = host.status(&mut []);
        assert_eq!((status.running, status.waiting), (0, 0));
        host.stop();
        WALK_AVAILABLE.store(true, Ordering::Release);
    }

    /// Port-added: the status health triple reports closing/stale/readiness
    /// and the source's failure/stop reasons, and refusal order is Closed,
    /// Stale, then MemoryPressure.
    #[test]
    fn health_fields_and_submit_refusal_order_follow_the_host_status_contract() {
        STATUS_AVAILABLE.store(true, Ordering::Release);
        STATUS_REASON.store(false, Ordering::Release);
        STATUS_STOP.store(false, Ordering::Release);
        let source = HealthSource {
            ctx: std::ptr::null_mut(),
            read: status_read,
            reason: Some(status_reason),
            stop: Some(status_stop),
        };
        let open = HealthFields::of(false, false, None);
        assert_eq!(
            open,
            HealthFields {
                healthy: true,
                failure: None,
                stop: None
            }
        );
        let healthy = HealthFields::of(false, false, Some(&source));
        assert_eq!(
            healthy,
            HealthFields {
                healthy: true,
                failure: None,
                stop: None
            }
        );
        STATUS_REASON.store(true, Ordering::Release);
        STATUS_STOP.store(true, Ordering::Release);
        let failing = HealthFields::of(false, false, Some(&source));
        assert!(failing.healthy);
        assert_eq!(failing.failure, Some("backend unavailable"));
        assert_eq!(failing.stop, Some("draining"));
        let mut status = CoreStatus::default();
        failing.apply(&mut status);
        assert!(status.healthy);
        assert_eq!(status.failure, Some("backend unavailable"));
        assert_eq!(status.stop, Some("draining"));

        assert!(!HealthFields::of(true, false, Some(&source)).healthy);
        assert!(!HealthFields::of(false, true, Some(&source)).healthy);
        STATUS_AVAILABLE.store(false, Ordering::Release);
        assert!(!HealthFields::of(false, false, Some(&source)).healthy);
        assert!(
            HealthFields::of(false, false, Some(&source))
                .failure
                .is_some()
        );
        STATUS_AVAILABLE.store(true, Ordering::Release);
        STATUS_REASON.store(false, Ordering::Release);
        STATUS_STOP.store(false, Ordering::Release);

        for closing in [false, true] {
            for stale in [false, true] {
                for healthy in [false, true] {
                    for pressure in [false, true] {
                        let want = if closing || !healthy {
                            Some(SubmitError::Closed)
                        } else if stale {
                            Some(SubmitError::Stale)
                        } else if pressure {
                            Some(SubmitError::MemoryPressure)
                        } else {
                            None
                        };
                        assert_eq!(
                            submit_refusal(closing, stale, healthy, pressure),
                            want,
                            "{closing} {stale} {healthy} {pressure}"
                        );
                    }
                }
            }
        }
    }
}
