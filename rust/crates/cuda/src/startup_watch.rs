//! Startup progress is observed independently of NCCL and CUDA; it never
//! controls the work it names.
//!
//! Port of `zig/src/cuda/startup_watch.zig` (145 lines, host half). Labelled
//! adaptations: the sink is a safe `FnMut` closure (tests capture their own
//! state instead of file-scope statics); the thread-spawning `Watcher` with
//! `std.Io` clock/sleep stays with the device runtime, while `Monitor`,
//! `drive`, `advice`, `transport` and `transportName` are complete host logic.

use crate::p2p_nccl_log::{self as ncclog, Capture, Kind, State};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Upstream: `startup_watch.zig:5  pub const Phase`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Phase {
    NcclInit = 0,
    PeerWarmup = 1,
    Weights = 2,
    Calibration = 3,
    Ready = 4,
    Following = 5,
    Failed = 6,
}

impl Phase {
    /// Upstream: `startup_watch.zig:13  pub fn name`.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Phase::NcclInit => "NCCL init",
            Phase::PeerWarmup => "peer warm-up",
            Phase::Weights => "weights",
            Phase::Calibration => "calibration",
            Phase::Ready => "ready",
            Phase::Following => "ready to follow rank 0",
            Phase::Failed => "stopped before ready",
        }
    }

    /// Upstream: `startup_watch.zig:24  fn peer`.
    #[must_use]
    pub fn peer(self) -> bool {
        matches!(self, Phase::NcclInit | Phase::PeerWarmup)
    }

    fn from_backing(bits: u64) -> Phase {
        match bits & 7 {
            0 => Phase::NcclInit,
            1 => Phase::PeerWarmup,
            2 => Phase::Weights,
            3 => Phase::Calibration,
            4 => Phase::Ready,
            5 => Phase::Following,
            _ => Phase::Failed,
        }
    }
}

/// Upstream: `startup_watch.zig:28  pub const Event`.
#[derive(Clone, Copy, Debug)]
pub struct Event {
    pub world: usize,
    pub rank: usize,
    pub phase: Phase,
    pub elapsed_s: u64,
    pub transport: u8,
    pub log_path: [u8; 256],
}

impl Event {
    fn entering(world: usize, rank: usize, phase: Phase) -> Event {
        Event {
            world,
            rank,
            phase,
            elapsed_s: 0,
            transport: 0,
            log_path: [0u8; 256],
        }
    }

    /// The active capture pathname up to its first NUL, if any.
    #[must_use]
    pub fn log_path_text(&self) -> &str {
        let end = self
            .log_path
            .iter()
            .position(|b| *b == 0)
            .unwrap_or(self.log_path.len());
        std::str::from_utf8(&self.log_path[..end]).unwrap_or("")
    }
}

/// Default sink writing the same lines upstream's `log` emits.
pub fn log_sink(waiting: bool, e: Event) {
    if !waiting {
        let entering = if matches!(e.phase, Phase::Following | Phase::Failed) {
            ""
        } else {
            "entering "
        };
        eprintln!("rank {} startup: {entering}{}", e.rank, e.phase.name());
        return;
    }
    let log_path = if e.log_path[0] == 0 {
        "not captured"
    } else {
        e.log_path_text()
    };
    eprintln!(
        "rank {} startup: still in {} after {} s; transport {}; {}waiting without changing the transfer; NCCL log {log_path}",
        e.rank,
        e.phase.name(),
        e.elapsed_s,
        transport_name(e.transport),
        advice(&e),
    );
}

/// NCCL's direct P2P setting is relevant only to an observed P2P link on a
/// two-rank start.
///
/// Upstream: `startup_watch.zig:40  pub fn advice`.
#[must_use]
pub fn advice(e: &Event) -> &'static str {
    if e.world == 2 && e.transport & 1 != 0 {
        "NCCL_P2P_DISABLE=1 is one thing to try; "
    } else {
        ""
    }
}

/// Only the watchdog writes its cadence fields; phase publication is one
/// coherent atomic timestamp and tag.
///
/// Upstream: `startup_watch.zig:45  pub const Monitor`.
pub struct Monitor<S: FnMut(bool, Event)> {
    pub rank: usize,
    pub world: usize,
    pub state: AtomicU64,
    pub done: Arc<AtomicBool>,
    pub capture: Capture,
    pub sink: S,
    seen: Option<u64>,
    last_ms: u64,
}

impl<S: FnMut(bool, Event)> Monitor<S> {
    /// Builds a monitor whose initial phase is `Ready`, as upstream's default.
    #[must_use]
    pub fn new(rank: usize, world: usize, capture: Capture, sink: S) -> Monitor<S> {
        Monitor {
            rank,
            world,
            state: AtomicU64::new(Phase::Ready as u64),
            done: Arc::new(AtomicBool::new(false)),
            capture,
            sink,
            seen: None,
            last_ms: 0,
        }
    }

    /// Upstream: `startup_watch.zig:55  pub fn enter`.
    pub fn enter(&mut self, phase: Phase, now_ms: u64) {
        if self.world < 2 {
            return;
        }
        self.state
            .store((now_ms << 3) | phase as u64, Ordering::Release);
        (self.sink)(false, Event::entering(self.world, self.rank, phase));
    }

    /// Upstream: `startup_watch.zig:60  pub fn poll`.
    pub fn poll(&mut self, now_ms: u64) {
        if self.world < 2 {
            return;
        }
        let state = self.state.load(Ordering::Acquire);
        let phase = Phase::from_backing(state);
        let since = state >> 3;
        if self.seen.is_none() || self.seen != Some(state) {
            self.seen = Some(state);
            self.last_ms = since;
        }
        if !phase.peer()
            || now_ms < since
            || now_ms - since < 60_000
            || now_ms - self.last_ms < 60_000
        {
            return;
        }
        let mut buf = vec![0u8; 64 << 10];
        let how = transport(self.capture.read(&mut buf), self.rank as u32);
        if self.state.load(Ordering::Acquire) != state || self.done.load(Ordering::Acquire) {
            return;
        }
        self.last_ms = now_ms;
        let mut path = [0u8; 256];
        if self.capture.state() == State::On {
            if let Some(p) = self.capture.path() {
                let bytes = p.as_bytes();
                let n = bytes.len().min(path.len() - 1);
                path[..n].copy_from_slice(&bytes[..n]);
            }
        }
        (self.sink)(
            true,
            Event {
                world: self.world,
                rank: self.rank,
                phase,
                elapsed_s: (now_ms - since) / 1000,
                transport: how,
                log_path: path,
            },
        );
    }
}

/// This loop has no phase-held mutex, driver handle or communicator; services
/// supply only a clock and sleep.
///
/// Upstream: `startup_watch.zig:81  pub fn drive`.
pub fn drive<S: FnMut(bool, Event)>(
    m: &mut Monitor<S>,
    clock: &mut dyn FnMut() -> u64,
    pause: &mut dyn FnMut(),
) {
    while !m.done.load(Ordering::Acquire) {
        m.poll(clock());
        pause();
    }
}

/// Upstream: `startup_watch.zig:88  pub fn transportName`.
#[must_use]
pub fn transport_name(bits: u8) -> &'static str {
    const KINDS: [&str; 8] = [
        "unknown",
        "P2P",
        "SHM",
        "P2P+SHM",
        "NET",
        "P2P+NET",
        "SHM+NET",
        "P2P+SHM+NET",
    ];
    KINDS[(bits & 7) as usize]
}

/// Upstream: `startup_watch.zig:93  pub fn transport`.
#[must_use]
pub fn transport(text: &[u8], rank: u32) -> u8 {
    let mut bits = 0u8;
    let summary = ncclog::parse(text, rank);
    for link in summary.list() {
        bits |= match link.kind {
            Kind::P2p => 1,
            Kind::Shm => 2,
            Kind::Net => 4,
        };
    }
    bits
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::p2p_nccl_log::Env;
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::rc::Rc;
    use std::sync::Mutex;

    #[derive(Default)]
    struct Seen {
        warnings: u32,
        entries: usize,
        last: Option<Event>,
    }

    fn monitor(world: usize, seen: &Rc<RefCell<Seen>>) -> Monitor<impl FnMut(bool, Event) + '_> {
        let cell = Rc::clone(seen);
        Monitor::new(
            1,
            world,
            Capture::default(),
            move |waiting: bool, e: Event| {
                let mut s = cell.borrow_mut();
                if waiting {
                    s.last = Some(e);
                    s.warnings += 1;
                } else {
                    s.entries += 1;
                }
            },
        )
    }

    /// Mirrors `startup_watch_test.zig:16`: minute cadence resets per peer
    /// phase, never warns for weights or one rank.
    #[test]
    fn minute_cadence_resets_per_peer_phase_and_never_warns_for_weights_or_one_rank() {
        let seen = Rc::new(RefCell::new(Seen::default()));
        let mut m = monitor(2, &seen);
        m.enter(Phase::NcclInit, 0);
        m.poll(59_999);
        assert_eq!(seen.borrow().warnings, 0);
        m.poll(60_000);
        m.poll(60_001);
        m.poll(119_999);
        assert_eq!(seen.borrow().warnings, 1);
        m.poll(120_000);
        assert_eq!(seen.borrow().warnings, 2);
        {
            let s = seen.borrow();
            let last = s.last.expect("warning event");
            assert_eq!(last.elapsed_s, 120);
            assert_eq!(last.world, 2);
        }
        m.enter(Phase::PeerWarmup, 120_001);
        m.poll(180_000);
        assert_eq!(seen.borrow().warnings, 2);
        m.poll(180_001);
        assert_eq!(seen.borrow().warnings, 3);
        for phase in [
            Phase::Weights,
            Phase::Calibration,
            Phase::Ready,
            Phase::Following,
            Phase::Failed,
        ] {
            m.enter(phase, 200_000);
            m.poll(1_000_000);
        }
        assert_eq!(seen.borrow().warnings, 3);
        assert_eq!(seen.borrow().entries, 7);
        m.world = 1;
        m.enter(Phase::NcclInit, 0);
        m.poll(1_000_000);
        assert_eq!(seen.borrow().warnings, 3);
        assert_eq!(seen.borrow().entries, 7);
    }

    /// Mirrors `startup_watch_test.zig:67`: a blocked fake phase still emits,
    /// and the no-watcher control misses the line.
    ///
    /// Labelled adaptation: the observer runs as a scoped host thread over an
    /// `Arc<Mutex<Seen>>` sink while the test holds an unrelated fake phase
    /// mutex; the host monitor takes no phase lock and has no `std.Io` sleep.
    #[test]
    fn a_blocked_fake_phase_still_emits_and_the_no_watcher_control_misses_the_line() {
        let seen = Arc::new(Mutex::new(Seen::default()));
        let cell = Arc::clone(&seen);
        let mut m = Monitor::new(0, 2, Capture::default(), move |waiting: bool, e: Event| {
            let mut s = cell.lock().expect("seen");
            if waiting {
                s.last = Some(e);
                s.warnings += 1;
            } else {
                s.entries += 1;
            }
        });
        let held = Mutex::new(());
        let _held_guard = held.lock().expect("fake phase lock");
        m.enter(Phase::NcclInit, 0);
        assert_eq!(seen.lock().expect("seen").warnings, 0);
        std::thread::scope(|scope| {
            let m = &mut m;
            scope.spawn(move || {
                m.poll(60_000);
                m.poll(120_000);
            });
        });
        {
            let s = seen.lock().expect("seen");
            assert_eq!(s.warnings, 2);
            let last = s.last.expect("warning event");
            assert_eq!(last.phase, Phase::NcclInit);
            assert_eq!(last.elapsed_s, 120);
        }
        drop(_held_guard);

        // No-watcher control: a monitor that receives no poll emits no line.
        let control_seen = Rc::new(RefCell::new(Seen::default()));
        let mut control = monitor(2, &control_seen);
        control.enter(Phase::NcclInit, 0);
        assert_eq!(control_seen.borrow().warnings, 0);
        assert_eq!(control_seen.borrow().entries, 1);
        let mut now = 120_000u64;
        control.poll(now);
        assert_eq!(control_seen.borrow().warnings, 1);
        let mut clock = move || {
            now += 60_000;
            now
        };
        let done = Arc::clone(&control.done);
        let mut pause = move || {
            done.store(true, Ordering::Release);
        };
        drive(&mut control, &mut clock, &mut pause);
        assert_eq!(control_seen.borrow().warnings, 2);
    }

    /// Mirrors `startup_watch_test.zig:95`: transport reports only this rank's
    /// observed classes, with unknown when absent.
    #[test]
    fn transport_reports_only_this_ranks_observed_classes_with_unknown_when_absent() {
        let text = concat!(
            "NCCL INFO Channel 00 : 0[0] -> 1[1] via P2P/IPC/read\n",
            "NCCL INFO Channel 01 : 1[1] -> 0[0] via NET/Socket/0\n",
            "NCCL INFO Channel 02 : 2[2] -> 3[3] via SHM/direct/direct\n",
        );
        assert_eq!(transport(text.as_bytes(), 0), 5);
        assert_eq!(transport(text.as_bytes(), 2), 2);
        assert_eq!(transport(text.as_bytes(), 4), 0);
        assert_eq!(transport(b"", 0), 0);
        assert_eq!(transport_name(5), "P2P+NET");
        assert_eq!(transport_name(7), "P2P+SHM+NET");
    }

    /// Mirrors `startup_watch_test.zig:110`: P2P advice requires two ranks and
    /// an observed P2P transport.
    #[test]
    fn p2p_advice_requires_two_ranks_and_an_observed_p2p_transport() {
        for world in 1..=4usize {
            for bits in 0..8u8 {
                let e = Event {
                    world,
                    rank: 0,
                    phase: Phase::PeerWarmup,
                    elapsed_s: 0,
                    transport: bits,
                    log_path: [0u8; 256],
                };
                let hint = advice(&e);
                assert_eq!(
                    hint.contains("NCCL_P2P_DISABLE=1"),
                    world == 2 && bits & 1 != 0
                );
            }
        }
        let sizes = Event::entering(1, 0, Phase::NcclInit);
        assert!(advice(&sizes).is_empty());
    }

    struct TestEnv {
        vars: RefCell<HashMap<String, String>>,
    }

    impl ncclog::Env for TestEnv {
        fn get(&self, name: &str) -> Option<String> {
            self.vars.borrow().get(name).cloned()
        }

        fn set(&self, name: &str, value: &str) {
            self.vars
                .borrow_mut()
                .insert(name.to_string(), value.to_string());
        }

        fn unset(&self, name: &str) {
            self.vars.borrow_mut().remove(name);
        }
    }

    /// Mirrors `startup_watch_test.zig:126`: minute warnings retain the active
    /// capture pathname.
    ///
    /// Labelled adaptation: the capture is opened through the real
    /// `Capture::begin` against a fake environment (upstream pokes the capture's
    /// private `dir`/`dir_len` directly); the warning must carry that same
    /// pathname on every minute.
    #[test]
    fn minute_warnings_retain_the_active_capture_pathname() {
        let env = TestEnv {
            vars: RefCell::new(HashMap::new()),
        };
        env.set("TMPDIR", &std::env::temp_dir().to_string_lossy());
        let mut capture = Capture::begin(&env);
        assert_eq!(capture.state(), State::On);
        let expected = capture.path().expect("capture path");

        let seen = Rc::new(RefCell::new(Seen::default()));
        let cell = Rc::clone(&seen);
        let mut m = Monitor::new(1, 2, capture.clone(), move |waiting: bool, e: Event| {
            let mut s = cell.borrow_mut();
            if waiting {
                s.last = Some(e);
                s.warnings += 1;
            }
        });
        m.enter(Phase::PeerWarmup, 0);
        m.poll(60_000);
        assert_eq!(seen.borrow().warnings, 1);
        assert_eq!(seen.borrow().last.expect("event").log_path_text(), expected);
        m.poll(120_000);
        assert_eq!(seen.borrow().warnings, 2);
        assert_eq!(seen.borrow().last.expect("event").log_path_text(), expected);
        capture.remove();
    }
}
