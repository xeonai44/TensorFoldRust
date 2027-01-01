//! Owned work scopes and completed operations distinguish a blocked round from
//! an idle or advancing engine.
//!
//! Port of `zig/src/families/deepseek_v41/round_progress.zig` (67 lines). The
//! Zig `std.Io` clock becomes the wall clock when a caller does not pass an
//! explicit `now_ns`; the deterministic `*_at` methods take the timestamp.

use std::fmt;
use std::sync::{Mutex, MutexGuard};

/// A round's phase (`round_progress.zig:4  pub const Phase`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Phase {
    #[default]
    Round,
    Snapshot,
    KvUnion,
    Follower,
}

impl Phase {
    /// The upstream phase name.
    pub fn name(self) -> &'static str {
        match self {
            Phase::Round => "round",
            Phase::Snapshot => "snapshot",
            Phase::KvUnion => "kv_union",
            Phase::Follower => "follower",
        }
    }
}

impl fmt::Display for Phase {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// The environment parsing refusal (`round_progress.zig:62  pub fn timeoutNs`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidEnvironment,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("InvalidEnvironment")
    }
}

impl std::error::Error for Error {}

/// The environment variable naming a stall timeout in seconds.
pub const STALL_ENV: &str = "TF_DSV41_STALL_EXIT_S";

#[derive(Clone, Copy, Debug, Default)]
struct State {
    active: u32,
    last_ns: u64,
    phase: Phase,
}

/// Owned work scopes on a round or prefill (`round_progress.zig:5  pub const Progress`).
#[derive(Debug, Default)]
pub struct Progress {
    state: Mutex<State>,
}

/// A scope's guard: [`Scope::end`] or dropping it releases ownership.
#[derive(Debug)]
pub struct Scope<'a> {
    owner: Option<&'a Progress>,
    previous: Phase,
}

impl Progress {
    /// A fresh progress with no active work.
    pub fn new() -> Self {
        Progress::default()
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// `round_progress.zig:28  pub fn begin`.
    pub fn begin(&self, phase: Phase) -> Scope<'_> {
        self.begin_at(phase, now_ns())
    }

    /// `round_progress.zig:31  pub fn beginAt`.
    pub fn begin_at(&self, phase: Phase, now_ns: u64) -> Scope<'_> {
        let mut st = self.lock();
        let previous = st.phase;
        if st.active == 0 {
            st.last_ns = now_ns;
        }
        st.active += 1;
        st.phase = phase;
        Scope {
            owner: Some(self),
            previous,
        }
    }

    /// `round_progress.zig:41  pub fn touch`.
    pub fn touch(&self) {
        self.touch_at(now_ns());
    }

    /// `round_progress.zig:44  pub fn touchAt`.
    pub fn touch_at(&self, now_ns: u64) {
        let mut st = self.lock();
        if st.active > 0 {
            st.last_ns = st.last_ns.max(now_ns);
        }
    }

    /// `round_progress.zig:51  pub fn stalled`.
    pub fn stalled(&self, limit_ns: u64) -> Option<Phase> {
        self.stalled_at(limit_ns, now_ns())
    }

    /// `round_progress.zig:54  pub fn stalledAt`.
    pub fn stalled_at(&self, limit_ns: u64, now_ns: u64) -> Option<Phase> {
        let st = self.lock();
        if limit_ns == 0 || st.active == 0 || now_ns.saturating_sub(st.last_ns) < limit_ns {
            return None;
        }
        Some(st.phase)
    }

    /// The active scope count.
    pub fn active(&self) -> u32 {
        self.lock().active
    }

    /// Begins a scope whose guard is deliberately discarded
    /// (`model_health.zig:36  beginActivity` drops the returned `Scope`).
    pub fn begin_detached(&self, phase: Phase) {
        std::mem::forget(self.begin(phase));
    }

    /// Ends one active scope without holding its guard
    /// (`model_health.zig:40  endActivity` builds a `Scope` from its owner
    /// with the default previous phase, then calls `end`).
    ///
    /// # Panics
    /// When no scope is active (upstream's `assert(p.active > 0)`).
    pub fn end_detached(&self) {
        let mut st = self.lock();
        assert!(st.active > 0);
        st.active -= 1;
        st.phase = Phase::Round;
    }
}

impl Scope<'_> {
    /// `round_progress.zig:13  pub fn end`: releases this scope once.
    pub fn end(mut self) {
        self.finish();
    }

    fn finish(&mut self) {
        let Some(p) = self.owner.take() else {
            return;
        };
        let mut st = p.lock();
        assert!(st.active > 0);
        st.active -= 1;
        st.phase = self.previous;
    }
}

impl Drop for Scope<'_> {
    fn drop(&mut self) {
        self.finish();
    }
}

fn now_ns() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

/// Seconds, default off. Overflow and malformed operator settings refuse before
/// boot (`round_progress.zig:62  pub fn timeoutNs`).
///
/// # Errors
/// `InvalidEnvironment` for a malformed value or a seconds value whose
/// nanosecond product overflows `u64`.
pub fn timeout_ns(value: Option<&str>) -> Result<u64, Error> {
    let text = match value {
        Some(v) => v.to_owned(),
        None => match std::env::var(STALL_ENV) {
            Ok(v) => v,
            Err(std::env::VarError::NotPresent) => "0".to_owned(),
            Err(std::env::VarError::NotUnicode(_)) => return Err(Error::InvalidEnvironment),
        },
    };
    let seconds: u64 = text.parse().map_err(|_| Error::InvalidEnvironment)?;
    seconds
        .checked_mul(1_000_000_000)
        .ok_or(Error::InvalidEnvironment)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors round_progress_test.zig:6: idle waits and completed work never
    /// trigger; nested native waits retain ownership.
    #[test]
    fn round_progress_idle_waits_and_completed_work_never_trigger_nested_native_waits_retain_ownership()
    {
        let p = Progress::new();
        assert!(p.stalled_at(10, 1_000_000).is_none());
        let outer = p.begin_at(Phase::Round, 100);
        let inner = p.begin_at(Phase::Follower, 101);
        assert!(p.stalled_at(10, 109).is_none());
        assert_eq!(p.stalled_at(10, 110), Some(Phase::Follower));
        inner.end();
        assert_eq!(p.stalled_at(10, 110), Some(Phase::Round));
        outer.end();
        // a second end is impossible: `end` consumes the guard
        assert!(p.stalled_at(10, 1_000_000).is_none());
        assert_eq!(p.active(), 0);
    }

    /// Mirrors round_progress_test.zig:21: advancing prefill can exceed the
    /// timeout many times without a false exit.
    #[test]
    fn round_progress_advancing_prefill_can_exceed_the_timeout_many_times_without_a_false_exit() {
        let p = Progress::new();
        let scope = p.begin_at(Phase::Round, 0);
        for i in 1..1000u64 {
            let at = i * 9;
            assert!(p.stalled_at(10, at).is_none());
            p.touch_at(at);
        }
        assert_eq!(p.stalled_at(10, 999 * 9 + 10), Some(Phase::Round));
        assert!(p.stalled_at(0, 1_000_000).is_none());
        scope.end();
    }

    /// Mirrors round_progress_test.zig:34: the next operation owns a fresh
    /// deadline and stale touches cannot reverse progress.
    #[test]
    fn round_progress_the_next_operation_owns_a_fresh_deadline_and_stale_touches_cannot_reverse_progress()
    {
        let p = Progress::new();
        let first = p.begin_at(Phase::Round, 10);
        p.touch_at(25);
        p.touch_at(20);
        assert!(p.stalled_at(10, 34).is_none());
        first.end();
        let next = p.begin_at(Phase::Follower, 1000);
        assert!(p.stalled_at(10, 1009).is_none());
        assert_eq!(p.stalled_at(10, 1010), Some(Phase::Follower));
        next.end();
    }

    /// Mirrors round_progress_test.zig:46: stall timeout is opt-in, checked and
    /// independent of health configuration.
    #[test]
    fn round_progress_stall_timeout_is_opt_in_checked_and_independent_of_health_configuration() {
        assert_eq!(timeout_ns(Some("0")), Ok(0));
        assert_eq!(timeout_ns(Some("300")), Ok(300 * 1_000_000_000));
        for text in ["", "-1", "no", "18446744074", "18446744073709551616"] {
            assert_eq!(timeout_ns(Some(text)), Err(Error::InvalidEnvironment));
        }
        // None reads the environment; with the variable absent it is off.
        if std::env::var_os(STALL_ENV).is_none() {
            assert_eq!(timeout_ns(None), Ok(0));
        }
    }
}
