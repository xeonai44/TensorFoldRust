//! Monotonic Metal command-queue epoch tracking, fault telemetry, and
//! bounded recovery circuit breaker.
//!
//! Port of `zig/src/metal/queue_epoch.zig` (146 lines).

use std::time::Instant;

/// The epoch refusals (queue_epoch.zig:5 Error).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueueEpochError {
    MetalQueueEpochStale,
    MetalQueueQuarantined,
}

impl std::fmt::Display for QueueEpochError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            QueueEpochError::MetalQueueEpochStale => "MetalQueueEpochStale",
            QueueEpochError::MetalQueueQuarantined => "MetalQueueQuarantined",
        })
    }
}

impl std::error::Error for QueueEpochError {}

/// The queue's health (queue_epoch.zig:10 State).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum State {
    #[default]
    Active,
    Faulted,
    Quarantined,
}

/// Bounded policy: exhausting `max_recoveries` attempts within `window_ns`
/// permanently quarantines the queue (queue_epoch.zig:17 Config).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    pub max_recoveries: u8,
    pub window_ns: u64,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            max_recoveries: 3,
            window_ns: 60 * 1_000_000_000,
        }
    }
}

/// The most recovery timestamps the window holds (queue_epoch.zig:61).
pub const MAX_WINDOW_CAP: usize = 16;

/// Snapshot of a command-queue fault with inline text storage safe across
/// autorelease pool teardown (queue_epoch.zig:23 FaultRecord).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FaultRecord {
    pub epoch: u64,
    pub timestamp_ns: u64,
    reason_buf: [u8; 128],
    reason_len: usize,
    label_buf: [u8; 64],
    label_len: usize,
}

impl Default for FaultRecord {
    fn default() -> Self {
        FaultRecord {
            epoch: 0,
            timestamp_ns: 0,
            reason_buf: [0; 128],
            reason_len: 0,
            label_buf: [0; 64],
            label_len: 0,
        }
    }
}

impl FaultRecord {
    /// A record of at most 128 reason bytes and 64 label bytes
    /// (queue_epoch.zig:31 init).
    pub fn init(epoch: u64, timestamp_ns: u64, reason: &[u8], label: &[u8]) -> FaultRecord {
        let mut rec = FaultRecord {
            epoch,
            timestamp_ns,
            ..FaultRecord::default()
        };
        rec.reason_len = reason.len().min(rec.reason_buf.len());
        rec.reason_buf[..rec.reason_len].copy_from_slice(&reason[..rec.reason_len]);
        rec.label_len = label.len().min(rec.label_buf.len());
        rec.label_buf[..rec.label_len].copy_from_slice(&label[..rec.label_len]);
        rec
    }

    /// The stored reason bytes (queue_epoch.zig:42 reasonText).
    pub fn reason_text(&self) -> &[u8] {
        &self.reason_buf[..self.reason_len]
    }

    /// The stored label bytes (queue_epoch.zig:46 labelText).
    pub fn label_text(&self) -> &[u8] {
        &self.label_buf[..self.label_len]
    }
}

/// Monotonic host clock in nanoseconds (queue_epoch.zig:52 monotonicNs).
///
/// The port anchors [`Instant`] once per process; only differences feed the
/// recovery window, and `Instant` is the monotonic clock the platform offers.
pub fn monotonic_ns() -> u64 {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    let start = START.get_or_init(Instant::now);
    u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

/// Tracks command-queue epoch identity, last fault details, and the
/// sliding-window recovery quarantine (queue_epoch.zig:60 EpochTracker).
#[derive(Clone, Debug)]
pub struct EpochTracker {
    pub config: Config,
    pub epoch: u64,
    pub state: State,
    pub fault_count: u64,
    pub recovery_total: u64,
    last_fault: Option<FaultRecord>,
    window_times: [u64; MAX_WINDOW_CAP],
    window_len: usize,
}

impl Default for EpochTracker {
    fn default() -> Self {
        EpochTracker {
            config: Config::default(),
            epoch: 0,
            state: State::Active,
            fault_count: 0,
            recovery_total: 0,
            last_fault: None,
            window_times: [0; MAX_WINDOW_CAP],
            window_len: 0,
        }
    }
}

impl EpochTracker {
    /// A tracker under `config` (queue_epoch.zig:72 init).
    pub fn init(config: Config) -> EpochTracker {
        EpochTracker {
            config,
            ..EpochTracker::default()
        }
    }

    /// The active epoch (queue_epoch.zig:76 currentEpoch).
    pub fn current_epoch(&self) -> u64 {
        self.epoch
    }

    /// The last fault's snapshot (queue_epoch.zig:80 lastFault).
    pub fn last_fault(&self) -> Option<FaultRecord> {
        self.last_fault
    }

    /// Whether the breaker has tripped permanently
    /// (queue_epoch.zig:84 isQuarantined).
    pub fn is_quarantined(&self) -> bool {
        self.state == State::Quarantined
    }

    /// Reject any caller handle or submission tagged with a superseded queue
    /// epoch (queue_epoch.zig:89 requireEpoch).
    pub fn require_epoch(&self, epoch: u64) -> Result<(), QueueEpochError> {
        if epoch != self.epoch {
            return Err(QueueEpochError::MetalQueueEpochStale);
        }
        Ok(())
    }

    /// Record a device/queue fault against the current epoch; stale-epoch
    /// faults are ignored (queue_epoch.zig:94 recordFault).
    pub fn record_fault(&mut self, epoch: u64, now_ns: u64, reason: &[u8], label: &[u8]) {
        if epoch != self.epoch {
            return;
        }
        self.fault_count += 1;
        self.last_fault = Some(FaultRecord::init(epoch, now_ns, reason, label));
        if self.state != State::Quarantined {
            self.state = State::Faulted;
        }
    }

    /// Drop recovery timestamps strictly older than the window before
    /// `now_ns` (queue_epoch.zig:102 pruneWindow).
    pub fn prune_window(&mut self, now_ns: u64) {
        if self.window_len == 0 {
            return;
        }
        let mut keep = 0;
        for i in 0..self.window_len {
            let ts = self.window_times[i];
            if now_ns.saturating_sub(ts) < self.config.window_ns {
                self.window_times[keep] = ts;
                keep += 1;
            }
        }
        self.window_len = keep;
    }

    /// The recovery attempts inside the active window at `now_ns`
    /// (queue_epoch.zig:115 recoveriesInWindow).
    pub fn recoveries_in_window(&mut self, now_ns: u64) -> usize {
        self.prune_window(now_ns);
        self.window_len
    }

    /// Whether another recovery is permitted at `now_ns`, tripping permanent
    /// quarantine when exhausted (queue_epoch.zig:121 checkRecoveryAllowed).
    pub fn check_recovery_allowed(&mut self, now_ns: u64) -> Result<(), QueueEpochError> {
        if self.state == State::Quarantined {
            return Err(QueueEpochError::MetalQueueQuarantined);
        }
        self.prune_window(now_ns);
        let cap = usize::from(self.config.max_recoveries).min(MAX_WINDOW_CAP);
        if self.window_len >= cap {
            self.state = State::Quarantined;
            return Err(QueueEpochError::MetalQueueQuarantined);
        }
        Ok(())
    }

    /// Record an admitted attempt, including a failed wait, so repeated
    /// timeouts also exhaust the breaker (queue_epoch.zig:132
    /// recordRecoveryAttempt).
    ///
    /// # Panics
    /// Past [`MAX_WINDOW_CAP`] attempts without a prune; the breaker's check
    /// keeps it below.
    pub fn record_recovery_attempt(&mut self, now_ns: u64) {
        self.window_times[self.window_len] = now_ns;
        self.window_len += 1;
    }

    /// Advance the epoch after an admitted attempt finishes queue replacement
    /// and residency rebind (queue_epoch.zig:138 completeRecovery).
    pub fn complete_recovery(&mut self, now_ns: u64) -> Result<u64, QueueEpochError> {
        self.check_recovery_allowed(now_ns)?;
        self.record_recovery_attempt(now_ns);
        self.epoch += 1;
        self.recovery_total += 1;
        self.state = State::Active;
        Ok(self.epoch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SEC: u64 = 1_000_000_000;

    /// A handle from a superseded epoch is rejected, and only the current
    /// epoch's fault is recorded, truncated to the inline storage
    /// (queue_epoch_test.zig:130's fault walk, the tracker half).
    #[test]
    fn the_epoch_rejects_stale_handles_and_records_the_current_fault() {
        let mut epoch = EpochTracker::default();
        assert_eq!(epoch.require_epoch(0), Ok(()));
        assert_eq!(
            epoch.require_epoch(1),
            Err(QueueEpochError::MetalQueueEpochStale)
        );
        epoch.record_fault(1, 5, b"later", b"other");
        assert_eq!(epoch.fault_count, 0);
        assert_eq!(epoch.last_fault(), None);
        let long = [b'x'; 200];
        epoch.record_fault(0, 7, &long, b"decode-q");
        assert_eq!(epoch.state, State::Faulted);
        assert_eq!(epoch.fault_count, 1);
        let fault = epoch.last_fault().unwrap();
        assert_eq!((fault.epoch, fault.timestamp_ns), (0, 7));
        assert_eq!(fault.reason_text(), [b'x'; 128]);
        assert_eq!(fault.label_text(), b"decode-q");
        assert!(epoch.state != State::Quarantined);
    }

    /// Three recoveries inside the window quarantine permanently; the window
    /// itself forgets them once it slides past
    /// (queue_epoch_test.zig:171,191).
    #[test]
    fn the_sliding_window_quarantines_after_the_cap_and_then_forgets() {
        let mut epoch = EpochTracker::init(Config {
            max_recoveries: 3,
            window_ns: 60 * SEC,
        });
        for (i, ts) in [10 * SEC, 20 * SEC, 30 * SEC].into_iter().enumerate() {
            assert_eq!(epoch.complete_recovery(ts), Ok(i as u64 + 1));
            assert_eq!(epoch.state, State::Active);
        }
        assert_eq!(epoch.recoveries_in_window(35 * SEC), 3);
        assert_eq!(
            epoch.check_recovery_allowed(40 * SEC),
            Err(QueueEpochError::MetalQueueQuarantined)
        );
        assert_eq!(epoch.state, State::Quarantined);
        // the window still forgets, but quarantine is permanent
        assert_eq!(epoch.recoveries_in_window(95 * SEC), 0);
        assert!(epoch.is_quarantined());
        assert_eq!(
            epoch.complete_recovery(200 * SEC),
            Err(QueueEpochError::MetalQueueQuarantined)
        );
        assert_eq!(epoch.current_epoch(), 3);
        assert_eq!(epoch.recovery_total, 3);
    }

    /// Failed waits count as attempts too, so repeated timeouts exhaust the
    /// breaker without ever advancing the epoch
    /// (queue_epoch_test.zig:257).
    #[test]
    fn failed_attempts_exhaust_the_breaker_without_advancing_the_epoch() {
        let mut epoch = EpochTracker::default();
        for ts in 1..=3 {
            epoch.record_recovery_attempt(ts * SEC);
        }
        assert_eq!(
            epoch.check_recovery_allowed(4 * SEC),
            Err(QueueEpochError::MetalQueueQuarantined)
        );
        assert_eq!(epoch.current_epoch(), 0);
        assert_eq!(epoch.recovery_total, 0);
    }

    /// The clock is monotonic across calls (queue_epoch.zig:52).
    #[test]
    fn the_monotonic_clock_does_not_go_back() {
        let a = monotonic_ns();
        let b = monotonic_ns();
        assert!(b >= a);
    }
}
