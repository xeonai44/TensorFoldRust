//! One deadline for the peer exchange, including blocking NCCL calls and
//! stream cleanup.
//!
//! Port of `zig/src/families/glm/cuda_warm_deadline.zig` (40 lines).

use std::sync::atomic::{AtomicU8, Ordering};

/// The production warm-up's limit.
pub const TIMEOUT_MS: u64 = 300_000;

/// The clock the guard reads: monotonic milliseconds, and a pause that yields.
pub trait Clock: Sync {
    fn now(&self) -> u64;
    fn pause(&self);
}

/// What happens when the deadline passes.
pub trait Action: Sync {
    fn expired(&self);
}

/// Why the warm-up did not return the work's value.
#[derive(Debug, PartialEq, Eq)]
pub enum Error<E> {
    PeerWarmupTimedOut,
    Work(E),
}

impl<E: std::fmt::Display> std::fmt::Display for Error<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::PeerWarmupTimedOut => f.write_str("PeerWarmupTimedOut"),
            Error::Work(e) => e.fmt(f),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for Error<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::PeerWarmupTimedOut => None,
            Error::Work(e) => Some(e),
        }
    }
}

const WAITING: u8 = 0;
const FINISHED: u8 = 1;
const EXPIRED: u8 = 2;

struct Guard<'a, C: Clock, A: Action> {
    state: AtomicU8,
    clock: &'a C,
    action: &'a A,
    since: u64,
    limit: u64,
}

impl<C: Clock, A: Action> Guard<'_, C, A> {
    fn expire(&self) {
        if self
            .state
            .compare_exchange(WAITING, EXPIRED, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            self.action.expired();
        }
    }

    fn watch(&self) {
        while self.state.load(Ordering::Acquire) == WAITING {
            if self.clock.now().saturating_sub(self.since) >= self.limit {
                self.expire();
                return;
            }
            self.clock.pause();
        }
    }

    /// Whether the deadline had already expired (the finish lost the exchange).
    fn finish(&self) -> bool {
        if self.clock.now().saturating_sub(self.since) >= self.limit {
            self.expire();
        }
        self.state
            .compare_exchange(WAITING, FINISHED, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
    }
}

/// Runs `work` under one deadline: a watcher thread expires `action` when it
/// passes, and the call refuses rather than returning the work's value.
///
/// Upstream: `cuda_warm_deadline.zig:7  pub fn run`.
///
/// # Errors
/// [`Error::PeerWarmupTimedOut`] when the deadline passed, else the work's own.
pub fn run<C, A, T, E>(
    clock: &C,
    limit_ms: u64,
    action: &A,
    work: impl FnOnce() -> Result<T, E>,
) -> Result<T, Error<E>>
where
    C: Clock,
    A: Action,
{
    let guard = Guard {
        state: AtomicU8::new(WAITING),
        clock,
        action,
        since: clock.now(),
        limit: limit_ms,
    };
    std::thread::scope(|scope| {
        let watcher = scope.spawn(|| guard.watch());
        let result = work();
        let expired = guard.finish();
        watcher.join().expect("the watcher joins");
        if expired {
            return Err(Error::PeerWarmupTimedOut);
        }
        result.map_err(Error::Work)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize};

    /// A clock reading `step` more milliseconds each time.
    struct FakeClock {
        now: AtomicU64,
        step: u64,
        pauses: AtomicUsize,
    }

    impl Clock for FakeClock {
        fn now(&self) -> u64 {
            self.now.fetch_add(self.step, Ordering::Relaxed)
        }
        fn pause(&self) {
            self.pauses.fetch_add(1, Ordering::Relaxed);
            std::thread::yield_now();
        }
    }

    struct Flag(AtomicBool);

    impl Action for Flag {
        fn expired(&self) {
            self.0.store(true, Ordering::Release);
        }
    }

    fn clock(step: u64) -> FakeClock {
        FakeClock {
            now: AtomicU64::new(0),
            step,
            pauses: AtomicUsize::new(0),
        }
    }

    /// Upstream has no walks for this file; this one pins the expiry path.
    #[test]
    fn a_short_deadline_expires_the_action_and_refuses() {
        let clock = clock(5);
        let flag = Flag(AtomicBool::new(false));
        let r = run(&clock, 10, &flag, || {
            while !flag.0.load(Ordering::Acquire) {
                std::thread::yield_now();
            }
            Ok::<(), ()>(())
        });
        assert_eq!(r, Err(Error::PeerWarmupTimedOut));
        assert!(flag.0.load(Ordering::Acquire));
    }

    /// Upstream has no walks for this file; this one pins the success path.
    #[test]
    fn a_generous_deadline_returns_the_work() {
        let clock = clock(0);
        let flag = Flag(AtomicBool::new(false));
        let r = run(&clock, TIMEOUT_MS, &flag, || Ok::<u32, ()>(7));
        assert_eq!(r, Ok(7));
        assert!(!flag.0.load(Ordering::Acquire));
    }

    /// Upstream has no walks for this file; this one pins the work's error.
    #[test]
    fn the_works_error_comes_through() {
        let clock = clock(0);
        let flag = Flag(AtomicBool::new(false));
        let r = run(&clock, TIMEOUT_MS, &flag, || Err::<(), _>("boom"));
        assert_eq!(r, Err(Error::Work("boom")));
        assert!(!flag.0.load(Ordering::Acquire));
    }
}
