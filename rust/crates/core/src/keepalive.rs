//! While no request runs, a thread commits a tiny command buffer every
//! 400 ms so macOS keeps the model wired.
//!
//! Port of `zig/src/core/keepalive.zig` (158 lines). The ticker's
//! target is the engine's own queue commit (the Metal target,
//! `metal/keepalive.zig`, lands with the Metal engine's residency
//! tranche — the port's `Engine::keepalive` stub names it). The
//! upstream awake clock becomes the port's process-start Instant, the
//! same monotonic nanoseconds the timing sites read.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU32, Ordering};
use std::time::{Duration, Instant};

/// The process-start instant the awake-clock nanoseconds read from
/// (upstream keepalive.zig:60 now — the Io awake clock's ns).
fn process_start() -> Instant {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    *START.get_or_init(Instant::now)
}

/// The clock's epoch: far from zero, as the system's absolute monotonic
/// clock is, so instants a caller passes as small literals compare the way
/// upstream's do. Only differences are ever used.
const EPOCH_NS: i64 = 1 << 40;

/// Awake-clock nanoseconds on a monotonic clock with a fixed epoch.
pub fn now_ns() -> i64 {
    let elapsed = process_start().elapsed().as_nanos().min(i64::MAX as u128) as i64;
    EPOCH_NS.saturating_add(elapsed)
}

/// The ticker: commits every 400 ms while no request runs and
/// `--keep-warm` seconds have not passed (upstream keepalive.zig:12
/// Keepalive).
pub struct Keepalive {
    /// one tick per interval, read live each loop (upstream's
    /// interval_ns field, which a test tightens after start); macOS
    /// unwires an idle model after 1-2 s, so the default stays well
    /// inside it
    interval_ns: Arc<AtomicI64>,
    /// ticks stop this long after the last request ends: --keep-warm
    /// seconds, and 0 or less never starts the thread's commits
    window_ns: i64,
    /// requests running now: the ticker holds its commits while this is
    /// above zero
    busy: Arc<AtomicU32>,
    /// the awake-clock nanosecond the window runs from: the start, then
    /// each request's end
    idle_since: Arc<AtomicI64>,
    stopped: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
    /// the target's owner: the thread rides its own Arc clone, this
    /// field keeps the commit alive for the ticker's life (upstream
    /// holds the raw target for the same reason)
    #[allow(dead_code)]
    target: Arc<dyn Fn() + Send + Sync>,
    /// the optional probe committed each interval while a request runs
    /// (upstream `Target.probe`, keepalive.zig:10)
    #[allow(dead_code)]
    probe: Option<Arc<dyn Fn() + Send + Sync>>,
}

impl Keepalive {
    /// Starts the ticker for an engine's queue. The target must outlive
    /// `stop` (upstream keepalive.zig:26 start — the port's target is
    /// owned, so the outliving is the Arc's).
    pub fn start(target: Arc<dyn Fn() + Send + Sync>, window: Duration) -> Keepalive {
        Self::start_with_probe(target, None, window)
    }

    /// Starts the ticker with an optional probe committed each interval while
    /// a request runs (upstream `Target.probe`, keepalive.zig:10 and the loop
    /// at keepalive.zig:63).
    pub fn start_with_probe(
        target: Arc<dyn Fn() + Send + Sync>,
        probe: Option<Arc<dyn Fn() + Send + Sync>>,
        window: Duration,
    ) -> Keepalive {
        let window_ns = window.as_nanos().min(i64::MAX as u128) as i64;
        let busy = Arc::new(AtomicU32::new(0));
        let idle_since = Arc::new(AtomicI64::new(now_ns()));
        let interval_ns = Arc::new(AtomicI64::new(Duration::from_millis(400).as_nanos() as i64));
        let thread_busy = Arc::clone(&busy);
        let thread_idle_since = Arc::clone(&idle_since);
        let thread_interval = Arc::clone(&interval_ns);
        let stopped = Arc::new(AtomicBool::new(false));
        let thread_stopped = Arc::clone(&stopped);
        let thread_target = Arc::clone(&target);
        let thread_probe = probe.clone();
        let thread = std::thread::Builder::new()
            .name("keepalive".to_string())
            .spawn(move || {
                loop {
                    // upstream's loop (keepalive.zig:63): sleep the live
                    // interval, then a due tick; while a request runs a
                    // target with a probe commits the probe; stop takes
                    // effect at the next wake
                    if thread_stopped.load(Ordering::Acquire) {
                        break;
                    }
                    let nap = thread_interval.load(Ordering::Acquire).max(0) as u64;
                    std::thread::sleep(Duration::from_nanos(nap));
                    if thread_stopped.load(Ordering::Acquire) {
                        break;
                    }
                    let due = window_ns > 0
                        && thread_busy.load(Ordering::Acquire) == 0
                        && now_ns() - thread_idle_since.load(Ordering::Acquire) <= window_ns;
                    if due {
                        thread_target();
                    } else if thread_busy.load(Ordering::Acquire) > 0 {
                        if let Some(probe) = &thread_probe {
                            probe();
                        }
                    }
                }
            })
            .ok();
        Keepalive {
            interval_ns,
            window_ns,
            busy,
            idle_since,
            stopped,
            thread,
            target,
            probe,
        }
    }

    /// Tightens the tick interval after start (the tests'; upstream
    /// writes `k.interval_ns` through the pointer, the loop reads it
    /// live).
    pub fn set_interval(&self, interval: Duration) {
        self.interval_ns
            .store(interval.as_nanos() as i64, Ordering::Release);
    }

    /// A request is running: the ticker stops committing until every
    /// request ended (upstream keepalive.zig:37 begin).
    pub fn begin(&self) {
        self.busy.fetch_add(1, Ordering::AcqRel);
    }

    /// The request ended, any outcome: the keep-warm window restarts
    /// when the last request back calls this (upstream keepalive.zig:42
    /// end).
    pub fn end(&self) {
        self.busy.fetch_sub(1, Ordering::AcqRel);
        self.idle_since.store(now_ns(), Ordering::Release);
    }

    /// Whether a tick is due now: no request runs and the keep-warm
    /// window has not passed (upstream keepalive.zig:51 due, `at` the
    /// awake-clock ns).
    pub fn due(&self, at: i64) -> bool {
        if self.window_ns <= 0 {
            return false;
        }
        self.busy.load(Ordering::Acquire) == 0
            && at - self.idle_since.load(Ordering::Acquire) <= self.window_ns
    }

    /// Whether the interval's probe is due: a request runs and the target has
    /// one (upstream keepalive.zig:55 probing).
    pub fn probing(&self) -> bool {
        self.probe.is_some() && self.busy.load(Ordering::Acquire) > 0
    }

    /// Stops the thread. Call before the engine's queue goes away
    /// (upstream keepalive.zig:56 stop — the port owns the target, so
    /// no free rides here).
    pub fn stop(&mut self) {
        self.stopped.store(true, Ordering::Release);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A commit the test gates: each tick parks until the test releases
    /// it, so the thread's timing is deterministic (upstream
    /// keepalive.zig's Gated).
    struct Gated {
        commits: Arc<AtomicU32>,
        gate: Arc<AtomicU32>,
    }

    impl Gated {
        #[allow(dead_code)] // the gate fixture's shape; the walks drive the counters directly
        fn tick(&self) {
            self.commits.fetch_add(1, Ordering::Relaxed);
            while self.gate.load(Ordering::Acquire) == 0 {
                std::thread::yield_now();
            }
        }
    }

    fn until(value: &AtomicU32, want: u32) {
        for _ in 0..2000 {
            if value.load(Ordering::Acquire) >= want {
                return;
            }
            std::thread::yield_now();
            std::thread::sleep(Duration::from_millis(1));
        }
        panic!("timed out waiting for {want}");
    }

    #[test]
    fn the_ticker_commits_while_idle_and_holds_while_a_request_runs() {
        let gated = Arc::new(Gated {
            commits: Arc::new(AtomicU32::new(0)),
            gate: Arc::new(AtomicU32::new(0)),
        });
        let target_commits = Arc::clone(&gated.commits);
        let target_gate = Arc::clone(&gated.gate);
        let target = Arc::new(move || {
            target_commits.fetch_add(1, Ordering::Relaxed);
            while target_gate.load(Ordering::Acquire) == 0 {
                std::thread::yield_now();
            }
        });
        let mut k = Keepalive::start(target, Duration::from_secs(900));
        k.set_interval(Duration::from_millis(10));
        // armed and idle: a commit arrives and parks in the gate
        until(&gated.commits, 1);
        // a request runs: the parked tick is released, then nothing
        // further commits
        k.begin();
        gated.gate.store(1, Ordering::Release);
        let mut settled = false;
        for _ in 0..50 {
            std::thread::sleep(Duration::from_millis(5));
            if gated.commits.load(Ordering::Acquire) == 1 {
                settled = true;
                break;
            }
        }
        assert!(settled, "the released tick left, and busy holds the rest");
        for _ in 0..20 {
            std::thread::sleep(Duration::from_millis(5));
            assert_eq!(gated.commits.load(Ordering::Acquire), 1);
        }
        // the request ended: commits resume
        k.end();
        until(&gated.commits, 2);
        gated.gate.store(1, Ordering::Release);
        k.stop();
    }

    #[test]
    fn ticks_stop_once_the_keep_warm_window_has_passed_and_resume_when_a_request_ends() {
        let commits = Arc::new(AtomicU32::new(0));
        let target_commits = Arc::clone(&commits);
        let target = Arc::new(move || {
            target_commits.fetch_add(1, Ordering::Relaxed);
        });
        let mut k = Keepalive::start(target, Duration::from_millis(60));
        k.set_interval(Duration::from_millis(10));
        until(&commits, 1); // the window is open: commits flow
        std::thread::sleep(Duration::from_millis(120)); // the window closes at 60 ms
        let frozen = commits.load(Ordering::Acquire);
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(commits.load(Ordering::Acquire), frozen); // flat once the window has passed
        k.begin(); // a request ran and ended: the window restarts from its end
        k.end();
        until(&commits, frozen + 1);
        k.stop();
    }

    #[test]
    fn the_window_decides_due_without_a_thread() {
        let no_target: Arc<dyn Fn() + Send + Sync> = Arc::new(|| {});
        let mut k = Keepalive {
            interval_ns: Arc::new(AtomicI64::new(Duration::from_millis(400).as_nanos() as i64)),
            window_ns: 100,
            busy: Arc::new(AtomicU32::new(0)),
            idle_since: Arc::new(AtomicI64::new(1000)),
            stopped: Arc::new(AtomicBool::new(false)),
            thread: None,
            target: no_target,
            probe: None,
        };
        assert!(k.due(1100)); // inside the window
        assert!(!k.due(1101)); // past it
        k.begin();
        assert!(!k.due(1050)); // a request runs: no tick even inside the window
        k.end();
        assert!(k.due(1050));
        k.window_ns = 0;
        assert!(!k.due(1000)); // keep-warm 0: never due
    }
}
