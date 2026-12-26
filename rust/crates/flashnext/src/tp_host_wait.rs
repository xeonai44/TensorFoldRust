//! Host-side waits on the pair's window words: a completed word preserves the
//! wrapping call counter; failure and shutdown stop an absent handoff without
//! claiming it arrived.
//!
//! Port of `zig/src/families/flashnext/tp_host_wait.zig:1-95` and its two
//! inline tests. The peer-failure probe mirrors `core/peer_failure.zig`'s gate
//! and cause lookup that upstream reaches through the cluster crate.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::tp_poll::{self, Backoff};

/// The host wait's refusals (upstream's inferred error set, named as the
/// transport errors).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TpError {
    TpPeerFailed,
    TpStopping,
    TpPeerDown,
    TpPeerSilent,
    TpClockFailed,
}

impl TpError {
    /// The quarantine code stored for a failure (upstream's `@intFromError`).
    #[must_use]
    pub fn code(self) -> u32 {
        match self {
            TpError::TpPeerFailed => 1,
            TpError::TpStopping => 2,
            TpError::TpPeerDown => 3,
            TpError::TpPeerSilent => 4,
            TpError::TpClockFailed => 5,
        }
    }

    /// The error a stored quarantine code names (`@errorFromInt`).
    #[must_use]
    pub fn from_code(code: u32) -> TpError {
        match code {
            2 => TpError::TpStopping,
            3 => TpError::TpPeerDown,
            4 => TpError::TpPeerSilent,
            5 => TpError::TpClockFailed,
            _ => TpError::TpPeerFailed,
        }
    }
}

impl std::fmt::Display for TpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            TpError::TpPeerFailed => "TpPeerFailed",
            TpError::TpStopping => "TpStopping",
            TpError::TpPeerDown => "TpPeerDown",
            TpError::TpPeerSilent => "TpPeerSilent",
            TpError::TpClockFailed => "TpClockFailed",
        })
    }
}

impl std::error::Error for TpError {}

/// The transport's peer-down observation (upstream `peer_failure.Probe`).
#[derive(Clone)]
pub struct PeerProbe {
    down: Arc<dyn Fn() -> bool + Send + Sync>,
}

impl PeerProbe {
    /// A probe over a safe closure reporting whether the peer is down.
    pub fn new(f: impl Fn() -> bool + Send + Sync + 'static) -> PeerProbe {
        PeerProbe {
            down: Arc::new(f),
        }
    }

    #[must_use]
    pub fn down(&self) -> bool {
        (self.down)()
    }
}

impl std::fmt::Debug for PeerProbe {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Probe")
    }
}

/// The state a wait polls (tp_host_wait.zig:6 State).
pub struct State<'a> {
    pub failed: &'a AtomicBool,
    pub quitting: &'a AtomicBool,
    pub stop: &'a AtomicBool,
    pub peer: Option<&'a PeerProbe>,
    pub cause: Option<&'a AtomicU32>,
}

impl State<'_> {
    /// Upstream: `tp_host_wait.zig:12  pub fn check`.
    ///
    /// # Errors
    /// The quarantine's named failure, [`TpError::TpStopping`], or
    /// [`TpError::TpPeerDown`].
    pub fn check(&self) -> Result<(), TpError> {
        self.check_flags()?;
        self.check_peer()
    }

    /// The quarantine and a stop: atomic loads only, every poll
    /// (tp_host_wait.zig:16 checkFlags).
    ///
    /// # Errors
    /// As [`State::check`].
    pub fn check_flags(&self) -> Result<(), TpError> {
        self.check_failed()?;
        if self.quitting.load(Ordering::Acquire) || self.stop.load(Ordering::Acquire) {
            return Err(TpError::TpStopping);
        }
        Ok(())
    }

    /// The quarantine alone (tp_host_wait.zig:21 checkFailed).
    ///
    /// # Errors
    /// The failure the quarantine names, or [`TpError::TpPeerFailed`].
    pub fn check_failed(&self) -> Result<(), TpError> {
        if self.failed.load(Ordering::Acquire) {
            let code = self.cause.map_or(0, |c| c.load(Ordering::Acquire));
            return Err(if code != 0 {
                TpError::from_code(code)
            } else {
                TpError::TpPeerFailed
            });
        }
        Ok(())
    }

    /// The transport's notice that the peer is down: a waiting rank reads it
    /// at most once a millisecond (tp_host_wait.zig:29 checkPeer).
    ///
    /// # Errors
    /// [`TpError::TpPeerDown`] when the probe reports the peer down.
    pub fn check_peer(&self) -> Result<(), TpError> {
        if let Some(peer) = self.peer {
            if peer.down() {
                return Err(TpError::TpPeerDown);
            }
        }
        Ok(())
    }
}

/// A monotonic clock for the wait (upstream's `Clock` over `fabric.words`).
pub trait Clock {
    /// Nanoseconds since an arbitrary fixed origin (monotonic).
    ///
    /// # Errors
    /// [`TpError::TpClockFailed`] when the clock cannot be read.
    fn now() -> Result<u64, TpError>;
    /// Sleep `ns` nanoseconds.
    fn pause(ns: u64);
}

/// The process's monotonic clock.
pub struct SystemClock;

impl Clock for SystemClock {
    fn now() -> Result<u64, TpError> {
        static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
        let start = START.get_or_init(Instant::now);
        let ns = start.elapsed().as_nanos();
        u64::try_from(ns).map_err(|_| TpError::TpClockFailed)
    }

    fn pause(ns: u64) {
        std::thread::sleep(Duration::from_nanos(ns));
    }
}

/// The peer-down gate: one probe read a millisecond at most
/// (`peer_failure.Gate`, tp_host_wait.zig:44).
#[derive(Clone, Copy, Debug, Default)]
struct Gate {
    at_ns: u64,
}

impl Gate {
    const EVERY_NS: u64 = 1_000_000;

    fn due(&mut self, elapsed_ns: u64) -> bool {
        if elapsed_ns.wrapping_sub(self.at_ns) < Self::EVERY_NS {
            return false;
        }
        self.at_ns = elapsed_ns;
        true
    }
}

/// Wait until the window's 64-bit word reaches `value`, the system clock
/// (tp_host_wait.zig:34 wait).
///
/// # Errors
/// As [`wait_with`].
pub fn wait(
    word: &AtomicU64,
    value: u64,
    state: &State<'_>,
    timeout_ns: u64,
) -> Result<(), TpError> {
    wait_with::<SystemClock>(word, value, state, timeout_ns)
}

/// Wait under the given clock (tp_host_wait.zig:41 waitWith).
///
/// # Errors
/// [`TpError::TpStopping`], the quarantine's failure, [`TpError::TpPeerDown`],
/// [`TpError::TpClockFailed`], or [`TpError::TpPeerSilent`] when the word does
/// not arrive in time.
pub fn wait_with<C: Clock>(
    word: &AtomicU64,
    value: u64,
    state: &State<'_>,
    timeout_ns: u64,
) -> Result<(), TpError> {
    let began = C::now()?;
    let mut backoff = Backoff::default();
    let mut gate = Gate::default();
    let mut polls: u64 = 0;
    let limit = timeout_ns / tp_poll::SLEEP_NS + u64::from(tp_poll::SPIN_POLLS) + 1;
    while polls <= limit {
        state.check_flags()?;
        let got = word.load(Ordering::Acquire) as u32;
        let want = value as u32;
        if (got.wrapping_sub(want) as i32) >= 0 {
            state.check_flags()?;
            return Ok(());
        }
        let now = C::now()?;
        if now < began {
            return Err(TpError::TpClockFailed);
        }
        if gate.due(now - began) {
            state.check_peer()?;
        }
        if now - began >= timeout_ns {
            return Err(TpError::TpPeerSilent);
        }
        if now - began < backoff.limit_ns && backoff.spins < backoff.limit_polls {
            backoff.spins += 1;
            std::hint::spin_loop();
        } else {
            C::pause(tp_poll::SLEEP_NS);
        }
        polls += 1;
    }
    Err(TpError::TpPeerSilent)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Flags {
        failed: AtomicBool,
        quitting: AtomicBool,
        stop: AtomicBool,
    }

    impl Flags {
        fn new() -> Flags {
            Flags {
                failed: AtomicBool::new(false),
                quitting: AtomicBool::new(false),
                stop: AtomicBool::new(false),
            }
        }

        fn state(&self) -> State<'_> {
            State {
                failed: &self.failed,
                quitting: &self.quitting,
                stop: &self.stop,
                peer: None,
                cause: None,
            }
        }
    }

    /// Mirrors tp_host_wait.zig:63.
    #[test]
    fn completed_words_preserve_the_wrapping_call_counter() {
        let flags = Flags::new();
        let state = flags.state();
        for (a, b) in [
            (0u64, 0u64),
            (1, 1),
            (0, 0xffff_ffff),
            (1, 0),
            (0xffff_ffff, 0xffff_fffe),
        ] {
            let word = AtomicU64::new(a);
            wait(&word, b, &state, 0).unwrap();
        }
        let word = AtomicU64::new(0xffff_ffff);
        assert_eq!(Err(TpError::TpPeerSilent), wait(&word, 0, &state, 0));
        let word = AtomicU64::new(0);
        assert_eq!(Err(TpError::TpPeerSilent), wait(&word, 1, &state, 0));
    }

    /// Mirrors tp_host_wait.zig:78.
    #[test]
    fn failure_and_shutdown_stop_an_absent_handoff_without_claiming_it_arrived() {
        let flags = Flags::new();
        let state = flags.state();
        let word = AtomicU64::new(0);
        flags.failed.store(true, Ordering::Release);
        assert_eq!(
            Err(TpError::TpPeerFailed),
            wait(&word, 1, &state, 1_000_000_000)
        );
        flags.failed.store(false, Ordering::Release);
        flags.quitting.store(true, Ordering::Release);
        assert_eq!(
            Err(TpError::TpStopping),
            wait(&word, 1, &state, 1_000_000_000)
        );
        flags.quitting.store(false, Ordering::Release);
        flags.stop.store(true, Ordering::Release);
        assert_eq!(
            Err(TpError::TpStopping),
            wait(&word, 1, &state, 1_000_000_000)
        );
        assert_eq!(0, word.load(Ordering::Acquire));
        word.store(1, Ordering::Release);
        assert_eq!(
            Err(TpError::TpStopping),
            wait(&word, 1, &state, 1_000_000_000)
        );
    }
}
