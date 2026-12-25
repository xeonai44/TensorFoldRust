//! Sticky pair failure publication and the existing transport's atomic
//! peer-down observation.
//!
//! Port of `zig/src/core/peer_failure.zig` (111 lines). Upstream's
//! duck-typed `anytype` state becomes [`FailureState`], whose associated
//! [`FailureError`] maps the failure back to the u32 code stored in the
//! quarantine word. The allocator-free `Probe` carries a safe closure in
//! place of the `{ ctx, down }` pair of function pointers. Upstream's
//! `state` helper builds `tp_host_wait.State`'s record; its consumer is
//! not ported yet, so the pair's quarantine, probe, check, timeout, poll
//! and health walks are ported here.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;

/// What a failed link can be named as; upstream's `@intFromError` /
/// `@errorName` round trip over the global error set.
pub trait FailureError: Sized {
    /// Upstream `T.failure_default`.
    const FAILURE_DEFAULT: Self;
    /// Upstream `T.silent_error`.
    const SILENT_ERROR: Self;
    /// Upstream `T.down_error`.
    const DOWN_ERROR: Self;
    /// The code stored in the failure word (`@intFromError`).
    fn code(&self) -> u32;
    /// The error a stored code names (`@errorFromInt`).
    fn from_code(code: u32) -> Self;
    /// The error's name (`@errorName`).
    fn error_name(&self) -> &'static str;
    /// Whether this is the transport's peer-down notice (`error.PeerDown`).
    fn is_peer_down(&self) -> bool {
        false
    }
}

/// The state `peer_failure` reads: upstream's duck-typed `t.*` fields.
pub trait FailureState {
    type Error: FailureError;
    /// Upstream `failure_code: std.atomic.Value(u32)`.
    fn failure_code_cell(&self) -> &AtomicU32;
    /// Upstream `failed: std.atomic.Value(bool)`.
    fn failed_cell(&self) -> &AtomicBool;
    /// Upstream `follower_done: std.atomic.Value(bool)`.
    fn follower_done_cell(&self) -> &AtomicBool;
    /// Upstream `rank: u32`.
    fn rank(&self) -> u32;
    /// Upstream `peer_probe`: the transport's peer-down observation.
    fn down(&self) -> bool {
        false
    }
}

/// The existing transport's peer-down observation (upstream
/// `peer_failure.zig:3  Probe`).
#[derive(Clone)]
pub struct Probe {
    down: Arc<dyn Fn() -> bool + Send + Sync>,
}

impl Probe {
    /// A probe over a safe closure that reports whether the peer is down.
    pub fn new(f: impl Fn() -> bool + Send + Sync + 'static) -> Probe {
        Probe {
            down: Arc::new(f),
        }
    }

    /// Whether the peer is down (upstream `p.down(p.ctx)`).
    pub fn down(&self) -> bool {
        (self.down)()
    }
}

impl std::fmt::Debug for Probe {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Probe")
    }
}

/// The first failure, named by what happened: the transport's notice or a
/// failed post is the peer down.
///
/// Upstream: `peer_failure.zig:19  note`.
pub fn note<T: FailureState>(t: &T, err: &T::Error) {
    let why = if err.is_peer_down() || t.down() {
        T::Error::DOWN_ERROR.code()
    } else {
        err.code()
    };
    let _ = t
        .failure_code_cell()
        .compare_exchange(0, why, Ordering::AcqRel, Ordering::Acquire);
    t.failed_cell().store(true, Ordering::Release);
}

/// Upstream: `peer_failure.zig:29  timeout`.
pub fn timeout<T: FailureState>(t: &T) -> T::Error {
    let silent = T::Error::SILENT_ERROR;
    note(t, &silent);
    recorded(t)
}

/// Upstream: `peer_failure.zig:33  cause`.
pub fn cause<E: FailureError>(code: u32, fallback: E) -> E {
    if code != 0 { E::from_code(code) } else { fallback }
}

fn recorded<T: FailureState>(t: &T) -> T::Error {
    let code = t.failure_code_cell().load(Ordering::Acquire);
    cause(code, T::Error::FAILURE_DEFAULT)
}

/// Upstream: `peer_failure.zig:39  name`.
pub fn name<T: FailureState>(t: &T) -> Option<&'static str> {
    if !t.failed_cell().load(Ordering::Acquire) {
        return None;
    }
    Some(recorded(t).error_name())
}

/// The quarantine alone, for a hot path: no transport call.
///
/// Upstream: `peer_failure.zig:44  checkFailed`.
pub fn check_failed<T: FailureState>(t: &T) -> Result<(), T::Error> {
    if t.failed_cell().load(Ordering::Acquire) {
        return Err(recorded(t));
    }
    Ok(())
}

/// The quarantine, then the transport's peer status; a down peer is
/// quarantined by its name.
///
/// Upstream: `peer_failure.zig:48  check`.
pub fn check<T: FailureState>(t: &T) -> Result<(), T::Error> {
    check_failed(t)?;
    if t.down() {
        let down = T::Error::DOWN_ERROR;
        note(t, &down);
        return Err(recorded(t));
    }
    Ok(())
}

/// A request's error after a pair failure is that failure's name; a failed
/// post quarantines the pair first.
///
/// Upstream: `peer_failure.zig:56  named`.
pub fn named<T: FailureState>(t: &T, err: T::Error) -> T::Error {
    if err.is_peer_down() {
        note(t, &err);
    }
    if t.failed_cell().load(Ordering::Acquire) {
        recorded(t)
    } else {
        err
    }
}

/// Waits read the transport's peer status at most once a millisecond of
/// waiting: a short healthy handoff never does.
///
/// Upstream: `peer_failure.zig:61  Gate`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Gate {
    at_ns: u64,
}

impl Gate {
    /// Upstream `Gate.every_ns`.
    pub const EVERY_NS: u64 = 1_000_000;

    /// Upstream: `peer_failure.zig:64  due`.
    pub fn due(&mut self, elapsed_ns: u64) -> bool {
        if elapsed_ns.wrapping_sub(self.at_ns) < Self::EVERY_NS {
            return false;
        }
        self.at_ns = elapsed_ns;
        true
    }
}

/// Set when a teardown keeps GPU backing after an incomplete command
/// buffer: the process exits without freeing it.
///
/// Upstream: `peer_failure.zig:71  retained`.
#[allow(non_upper_case_globals)]
pub static retained: AtomicBool = AtomicBool::new(false);

/// Observe peer loss and release the last GPU exchange only after
/// quarantine; healthy words stay untouched.
///
/// Upstream: `peer_failure.zig:73  poll`.
pub fn poll<T: FailureState>(t: &T, word: &AtomicU64, value: u32) -> Option<T::Error> {
    let mut why = None;
    if !t.failed_cell().load(Ordering::Acquire) {
        if let Err(err) = check(t) {
            why = Some(err);
        }
    }
    if t.failed_cell().load(Ordering::Acquire) {
        let seen = word.load(Ordering::Acquire) as u32;
        if (seen.wrapping_sub(value) as i32) < 0 {
            word.store(u64::from(value), Ordering::Release);
        }
    }
    why
}

/// The health interface a server reads (upstream `failure.health`'s
/// `Source`).
pub trait HealthSource {
    fn read(&self) -> bool;
    fn reason(&self) -> Option<&'static str>;
    fn stop(&self) -> Option<&'static str>;
}

/// The health source over a failure state.
///
/// Upstream: `peer_failure.zig:84  health`.
pub struct Health<'a, T: FailureState> {
    state: &'a T,
}

impl<T: FailureState> Health<'_, T> {
    /// Rank 0 also reads the transport: an idle peer's goodbye is a 503 at
    /// once; rank 1 leaves it to its follower.
    pub fn read(&self) -> bool {
        if self.state.rank() == 0 {
            let _ = check(self.state);
        }
        name(self.state).is_none()
    }

    pub fn reason(&self) -> Option<&'static str> {
        name(self.state)
    }

    pub fn stop(&self) -> Option<&'static str> {
        if self.state.rank() != 1 {
            return None;
        }
        if let Some(why) = name(self.state) {
            return Some(why);
        }
        if self.state.follower_done_cell().load(Ordering::Acquire) {
            Some("PairLeadClosed")
        } else {
            None
        }
    }
}

impl<T: FailureState> HealthSource for Health<'_, T> {
    fn read(&self) -> bool {
        Health::read(self)
    }

    fn reason(&self) -> Option<&'static str> {
        Health::reason(self)
    }

    fn stop(&self) -> Option<&'static str> {
        Health::stop(self)
    }
}

/// Upstream: `peer_failure.zig:84  health`.
pub fn health<T: FailureState>(t: &T) -> Health<'_, T> {
    Health { state: t }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum TestError {
        Default,
        Silent,
        Down,
        Timeout,
        Unexpected,
    }

    impl FailureError for TestError {
        const FAILURE_DEFAULT: TestError = TestError::Default;
        const SILENT_ERROR: TestError = TestError::Silent;
        const DOWN_ERROR: TestError = TestError::Down;

        fn code(&self) -> u32 {
            match self {
                TestError::Default => 1,
                TestError::Silent => 2,
                TestError::Down => 3,
                TestError::Timeout => 4,
                TestError::Unexpected => 5,
            }
        }

        fn from_code(code: u32) -> TestError {
            match code {
                1 => TestError::Default,
                2 => TestError::Silent,
                3 => TestError::Down,
                4 => TestError::Timeout,
                5 => TestError::Unexpected,
                _ => TestError::Default,
            }
        }

        fn error_name(&self) -> &'static str {
            match self {
                TestError::Default => "TpPeerFailed",
                TestError::Silent => "TpPeerSilent",
                TestError::Down => "TpPeerDown",
                TestError::Timeout => "TpTimeout",
                TestError::Unexpected => "Unexpected",
            }
        }

        fn is_peer_down(&self) -> bool {
            matches!(self, TestError::Down)
        }
    }

    struct State {
        failure_code: AtomicU32,
        failed: AtomicBool,
        follower_done: AtomicBool,
        rank: u32,
        probe: Option<Probe>,
    }

    impl State {
        fn new(rank: u32) -> State {
            State {
                failure_code: AtomicU32::new(0),
                failed: AtomicBool::new(false),
                follower_done: AtomicBool::new(false),
                rank,
                probe: None,
            }
        }
    }

    impl FailureState for State {
        type Error = TestError;

        fn failure_code_cell(&self) -> &AtomicU32 {
            &self.failure_code
        }

        fn failed_cell(&self) -> &AtomicBool {
            &self.failed
        }

        fn follower_done_cell(&self) -> &AtomicBool {
            &self.follower_done
        }

        fn rank(&self) -> u32 {
            self.rank
        }

        fn down(&self) -> bool {
            self.probe.as_ref().is_some_and(Probe::down)
        }
    }

    /// Upstream `pair_health_test.zig`: a failed pair keeps its first
    /// failure's name, health reads it, and rank 1's stop names a clean
    /// lead close.
    #[test]
    fn the_first_failure_is_sticky_and_reaches_health_and_stop() {
        let state = State::new(0);
        assert!(name(&state).is_none());
        assert!(health(&state).read());
        assert!(check_failed(&state).is_ok());
        note(&state, &TestError::Down);
        assert_eq!(name(&state), Some("TpPeerDown"));
        assert_eq!(check(&state), Err(TestError::Down));
        note(&state, &TestError::Unexpected);
        assert_eq!(name(&state), Some("TpPeerDown"));
        assert!(!health(&state).read());
        assert_eq!(health(&state).reason(), Some("TpPeerDown"));
        assert_eq!(health(&state).stop(), None);

        let follower = State::new(1);
        assert_eq!(health(&follower).stop(), None);
        follower.follower_done.store(true, Ordering::Release);
        assert_eq!(health(&follower).stop(), Some("PairLeadClosed"));
        assert_eq!(health(&follower).reason(), None);
    }

    /// Upstream `pair_health_test.zig`: a probe's peer-down makes check
    /// quarantine the pair by TpPeerDown, and rank 0's read consults it.
    #[test]
    fn a_down_probe_quarantines_by_the_down_name() {
        let down = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&down);
        let mut state = State::new(0);
        state.probe = Some(Probe::new(move || flag.load(Ordering::Acquire)));
        assert!(health(&state).read());
        down.store(true, Ordering::Release);
        assert_eq!(check(&state), Err(TestError::Down));
        assert_eq!(name(&state), Some("TpPeerDown"));
        assert!(!health(&state).read());
    }

    /// A timeout is recorded as the silent error; poll releases the GPU's
    /// flag only after quarantine, and healthy words stay untouched.
    #[test]
    fn timeout_names_silence_and_poll_releases_only_after_quarantine() {
        let state = State::new(1);
        let word = AtomicU64::new(3);
        assert!(poll(&state, &word, 7).is_none());
        assert_eq!(word.load(Ordering::Acquire), 3);
        assert_eq!(timeout(&state), TestError::Silent);
        assert_eq!(name(&state), Some("TpPeerSilent"));
        assert!(poll(&state, &word, 7).is_none());
        assert_eq!(word.load(Ordering::Acquire), 7);

        // a down probe's poll reports the quarantine and lands the flag
        let mut down_state = State::new(0);
        down_state.probe = Some(Probe::new(|| true));
        let word = AtomicU64::new(2);
        assert_eq!(poll(&down_state, &word, 5), Some(TestError::Down));
        assert_eq!(word.load(Ordering::Acquire), 5);
    }

    /// Upstream `peer_failure.zig:61  Gate`: at most one check a
    /// millisecond of elapsed wait.
    #[test]
    fn the_wait_gate_is_due_once_a_millisecond() {
        let mut gate = Gate::default();
        assert!(!gate.due(0));
        assert!(gate.due(1_000_000));
        assert!(!gate.due(1_999_999));
        assert!(gate.due(2_000_000));
    }

    /// Upstream `named`: a peer-down post quarantines first; otherwise the
    /// request's own error stays unless the pair already failed.
    #[test]
    fn named_prefers_the_quarantine_and_quarantines_peer_down() {
        let state = State::new(0);
        assert_eq!(named(&state, TestError::Timeout), TestError::Timeout);
        assert!(!state.failed.load(Ordering::Acquire));
        let state = State::new(0);
        assert_eq!(named(&state, TestError::Down), TestError::Down);
        assert!(state.failed.load(Ordering::Acquire));
        assert_eq!(name(&state), Some("TpPeerDown"));
        let state = State::new(0);
        note(&state, &TestError::Unexpected);
        assert_eq!(named(&state, TestError::Timeout), TestError::Unexpected);
    }
}
