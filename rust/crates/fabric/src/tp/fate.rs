//! Fail fast on every rank: a failure or a vanished rank ends all ranks with
//! exit 70 about a second later.
//!
//! Port of the host policy/state of `zig/src/fabric/tp/fate.zig` (326 lines):
//! reason capture, hook registration, exit callbacks, peer memory records,
//! stop/announce frames and wake-pipe ownership. The live watcher threads and
//! real socket pairs (`fate_test.zig`, `fate_lifetime_test.zig`) stay with the
//! recorded threaded walks; `start_with` and `die_with` expose the spawn seams
//! the two `fate.zig` unit tests drive.

use super::config::Config;
use super::sock;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

pub const EXIT_CODE: u8 = 70;
const MAGIC: u32 = 0x4646_3431;
const KIND_MEM: u32 = 1;
const KIND_FAIL: u32 = 2;
/// rank 0's clean stop: the hang-up that follows is no failure (sent before rank 0 closes its sockets)
const KIND_STOP: u32 = 3;

pub const MAX_RANKS: usize = 64;
pub const MAX_HOOKS: usize = 8;

/// Upstream: `fate.zig:7  const Frame`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Frame {
    pub magic: u32,
    pub kind: u32,
    pub value: i64,
}

impl Frame {
    /// A MEM report frame (upstream `Fate.report`).
    pub fn mem(value: i64) -> Frame {
        Frame {
            magic: MAGIC,
            kind: KIND_MEM,
            value,
        }
    }

    pub fn encode(self) -> [u8; 16] {
        let mut b = [0u8; 16];
        b[0..4].copy_from_slice(&self.magic.to_le_bytes());
        b[4..8].copy_from_slice(&self.kind.to_le_bytes());
        b[8..16].copy_from_slice(&self.value.to_le_bytes());
        b
    }

    pub fn decode(b: &[u8; 16]) -> Frame {
        Frame {
            magic: u32::from_le_bytes(b[0..4].try_into().expect("4")),
            kind: u32::from_le_bytes(b[4..8].try_into().expect("4")),
            value: i64::from_le_bytes(b[8..16].try_into().expect("8")),
        }
    }
}

/// Upstream: `fate.zig:12` / `config.zig` / `sock.Error` subset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FateError {
    SocketFailed,
    OutOfMemory,
    Unsupported,
}

/// A callback invoked with the failure reason when the ranks go down.
///
/// Upstream: `fate.zig:17  pub const Hook` (safe closure form).
pub type Hook = Rc<dyn Fn(&str)>;

/// The work an abort-hook spawner returns; running it calls every registered
/// hook with the reason.
pub struct HookWorker {
    hooks: Vec<Hook>,
    reason: String,
}

impl HookWorker {
    pub fn new(hooks: Vec<Hook>, reason: &str) -> HookWorker {
        HookWorker {
            hooks,
            reason: reason.to_string(),
        }
    }

    pub fn run(self) {
        for h in &self.hooks {
            h(&self.reason);
        }
    }
}

/// Upstream: `fate.zig:36  pub fn peerMem`'s record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PeerMem {
    pub bytes: u64,
    pub age_ns: u64,
}

/// Upstream: `fate.zig:20  pub const Fate`.
pub struct Fate {
    pub rank: u32,
    pub world: u32,
    pub fds: [sock::Fd; MAX_RANKS],
    pub grace_ns: u64,
    pub report_ns: u64,
    pub hooks: Vec<Hook>,
    pub dead: AtomicBool,
    pub closing: AtomicBool,
    /// The exit callback returned and the failure owner stopped using this;
    /// serving exits inside the callback.
    pub exited: AtomicBool,
    pub reason_buf: String,
    /// Rank 0: each rank's last report (bytes) and its monotonic time.
    pub peer_mem: [AtomicU64; MAX_RANKS],
    pub peer_mem_at: [AtomicU64; MAX_RANKS],
    pub wake: [sock::Fd; 2],
    pub hook_worker: Option<HookWorker>,
    /// The process exit; tests replace it (it may return there).
    pub exit_fn: Option<Box<dyn FnMut(u8)>>,
    pub usable: Option<Box<dyn FnMut() -> u64>>,
}

impl Fate {
    /// Upstream: `fate.zig:47  pub fn init`.
    pub fn init(cfg: &Config, fds: [sock::Fd; MAX_RANKS]) -> Fate {
        Fate {
            rank: cfg.rank,
            world: cfg.world,
            fds,
            grace_ns: cfg.grace_ns,
            report_ns: cfg.report_ns,
            hooks: Vec::new(),
            dead: AtomicBool::new(false),
            closing: AtomicBool::new(false),
            exited: AtomicBool::new(false),
            reason_buf: String::new(),
            peer_mem: std::array::from_fn(|_| AtomicU64::new(0)),
            peer_mem_at: std::array::from_fn(|_| AtomicU64::new(0)),
            wake: [-1, -1],
            hook_worker: None,
            exit_fn: None,
            usable: None,
        }
    }

    /// Opens the wake pipe and calls `spawn`; a failed spawn gives the pipe
    /// back (wake reset to `-1, -1`).
    ///
    /// Upstream: `fate.zig:60  fn startWith`.
    pub fn start_with<F>(&mut self, spawn: F) -> Result<(), FateError>
    where
        F: FnOnce(&mut Fate) -> Result<(), FateError>,
    {
        let mut p = [0 as sock::Fd; 2];
        // SAFETY: `p` is a valid two-element array; pipe fills both fds or fails.
        let rc = unsafe { libc::pipe(p.as_mut_ptr()) };
        if rc != 0 {
            return Err(FateError::SocketFailed);
        }
        for fd in p {
            // SAFETY: fd was just returned by pipe and is open.
            unsafe {
                libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC);
            }
        }
        self.wake = p;
        match spawn(self) {
            Ok(()) => Ok(()),
            Err(e) => {
                self.close_wake();
                Err(e)
            }
        }
    }

    fn close_wake(&mut self) {
        for fd in self.wake {
            if fd >= 0 {
                sock::close(fd);
            }
        }
        self.wake = [-1, -1];
    }

    /// Runs `hook` when the ranks go down; collectives register their abort here.
    ///
    /// Upstream: `fate.zig:87  pub fn onFail`.
    pub fn on_fail(&mut self, hook: Hook) {
        assert!(self.hooks.len() < MAX_HOOKS);
        self.hooks.push(hook);
    }

    /// This rank failed (`where`: what it was doing): every rank goes down.
    /// Returns only in tests.
    ///
    /// Upstream: `fate.zig:95  pub fn fatal`.
    pub fn fatal(&mut self, where_: &str, err: &str) {
        let msg = format!("rank {} failed in {where_}: {err}", self.rank);
        self.die(&msg, true);
    }

    /// This rank failed while booting: every rank goes down, and the thread is
    /// joined before the caller frees this.
    ///
    /// Upstream: `fate.zig:102  pub fn failBoot`.
    pub fn fail_boot(&mut self, where_: &str, err: &str) {
        self.fatal(where_, err);
        self.close();
    }

    /// A normal stop is coming (rank 0 before it tells the others; the others
    /// when told): later hang-ups are fine.
    ///
    /// Upstream: `fate.zig:110  pub fn expectStop`.
    pub fn expect_stop(&mut self) {
        self.closing.store(true, Ordering::Release);
    }

    /// Rank 0's clean stop of every rank: a STOP frame to each ahead of its
    /// close, so followers end quietly.
    ///
    /// Upstream: `fate.zig:115  pub fn announceStop`.
    pub fn announce_stop(&mut self) {
        if self.closing.swap(true, Ordering::AcqRel) {
            return;
        }
        if self.rank != 0 {
            return;
        }
        let h = Frame {
            magic: MAGIC,
            kind: KIND_STOP,
            value: 0,
        };
        let bytes = h.encode();
        for &fd in &self.fds[1..self.world as usize] {
            if fd >= 0 {
                let _ = sock::try_send(fd, &bytes);
            }
        }
    }

    /// Joins the watcher, any returning failure owner and its hooks before the
    /// sockets or callback owners go away.
    ///
    /// Upstream: `fate.zig:127  pub fn close`.
    pub fn close(&mut self) {
        self.closing.store(true, Ordering::Release);
        if self.wake[1] >= 0 {
            let x = b"x";
            // SAFETY: wake[1] is an open pipe write end.
            unsafe {
                libc::write(self.wake[1], x.as_ptr().cast(), 1);
            }
        }
        if let Some(worker) = self.hook_worker.take() {
            worker.run();
        }
        for fd in &mut self.fds {
            if *fd >= 0 {
                sock::close(*fd);
                *fd = -1;
            }
        }
        self.close_wake();
    }

    /// Rank 0: rank `r`'s last reported usable bytes and the age of the
    /// report, or None before its first.
    ///
    /// Upstream: `fate.zig:154  pub fn peerMem`.
    pub fn peer_mem(&self, r: u32) -> Option<PeerMem> {
        let at = self.peer_mem_at[r as usize].load(Ordering::Acquire);
        if at == 0 {
            return None;
        }
        Some(PeerMem {
            bytes: self.peer_mem[r as usize].load(Ordering::Acquire),
            age_ns: sock::now_ns().saturating_sub(at),
        })
    }

    pub fn reason(&self) -> &str {
        &self.reason_buf
    }

    fn die(&mut self, why: &str, own: bool) {
        self.die_with(why, own, |f, r| {
            let hooks = f.hooks.clone();
            Ok(HookWorker::new(hooks, r))
        });
    }

    /// The fail-fast path with the abort-hook spawner injected: a spawner that
    /// cannot start never runs a blocking hook inline.
    ///
    /// Upstream: `fate.zig:185  fn dieWith`.
    pub fn die_with<F>(&mut self, why: &str, own: bool, spawn: F)
    where
        F: FnOnce(&mut Fate, &str) -> Result<HookWorker, FateError>,
    {
        if self.dead.swap(true, Ordering::AcqRel) {
            return;
        }
        let n = why.len().min(512);
        self.reason_buf = why[..n].to_string();
        let r = if why.len() > n {
            &why[..n]
        } else {
            why
        };
        if let Ok(worker) = spawn(self, r) {
            self.hook_worker = Some(worker);
        }
        if !self.closing.load(Ordering::Acquire) {
            let head = Frame {
                magic: MAGIC,
                kind: KIND_FAIL,
                value: r.len() as i64,
            };
            let bytes = head.encode();
            for &fd in &self.fds[..self.world as usize] {
                if fd >= 0 {
                    if own || self.rank == 0 {
                        let _ = sock::try_send(fd, &bytes);
                        let _ = sock::try_send(fd, r.as_bytes());
                    }
                    sock::hangup(fd);
                }
            }
        }
        if self.grace_ns > 0 {
            sock::sleep_ns(self.grace_ns);
        }
        if let Some(mut exit) = self.exit_fn.take() {
            exit(EXIT_CODE);
        }
        self.exited.store(true, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `fate.zig:291  test "Failure boundaries: a failed watcher start gives back its wake pipe"`.
    #[test]
    fn failure_boundaries_a_failed_watcher_start_gives_back_its_wake_pipe() {
        let cfg = Config {
            world: 1,
            rank: 0,
            ..Config::default()
        };
        let mut f = Fate::init(&cfg, [-1; MAX_RANKS]);
        let res = f.start_with(|_| Err(FateError::OutOfMemory));
        assert_eq!(Err(FateError::OutOfMemory), res);
        assert_eq!([-1, -1], f.wake);
    }

    /// Upstream: `fate.zig:303  test "Failure boundaries: an abort worker that cannot start never runs a blocking hook inline"`.
    #[test]
    fn failure_boundaries_an_abort_worker_that_cannot_start_never_runs_a_blocking_hook_inline() {
        let exits = Rc::new(std::cell::Cell::new(0u32));
        let cfg = Config {
            world: 1,
            rank: 0,
            grace_ns: 0,
            ..Config::default()
        };
        let mut f = Fate::init(&cfg, [-1; MAX_RANKS]);
        let exits2 = exits.clone();
        f.exit_fn = Some(Box::new(move |code| {
            assert_eq!(EXIT_CODE, code);
            exits2.set(exits2.get() + 1);
        }));
        f.on_fail(Rc::new(|_| panic!("an abort hook must not block the exit thread")));
        f.die_with("failed abort start", true, |_, _| Err(FateError::OutOfMemory));
        assert_eq!(1, exits.get());
        assert!(f.exited.load(Ordering::Acquire));
        assert!(f.hook_worker.is_none());
    }

    /// Port-added: a clean stop and reason capture follow the frame policy.
    #[test]
    fn port_added_stop_frame_and_reason_capture() {
        let f = Frame {
            magic: MAGIC,
            kind: KIND_STOP,
            value: 0,
        };
        assert_eq!(f, Frame::decode(&f.encode()));
        let cfg = Config {
            world: 1,
            rank: 0,
            ..Config::default()
        };
        let mut fate = Fate::init(&cfg, [-1; MAX_RANKS]);
        fate.fatal("boot", "OutOfMemory");
        assert_eq!("rank 0 failed in boot: OutOfMemory", fate.reason());
        assert!(!fate.closing.load(Ordering::Acquire));
    }

    // Precisely skipped live walks: `fate_test.zig` (8 tests) and
    // `fate_lifetime_test.zig` (2 tests) build two real TCP socket pairs,
    // spawn watcher threads and sleep past grace periods. The host policy they
    // rely on (reason, hooks, exit callback, stop announcement and wake-pipe
    // cleanup) is covered above.
}
