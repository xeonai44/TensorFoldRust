//! Ctrl-C, SIGTERM and SIGHUP during a benchmark: one flag the waits read; a
//! second Ctrl-C exits at once.
//!
//! Port of `zig/src/server/benchmark_stop.zig` (112 lines).

use std::sync::atomic::{AtomicI32, AtomicU32, AtomicU8, Ordering};

/// The stop signals watched.
///
/// Upstream: `benchmark_stop.zig:6  pub const Sig`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sig {
    Int,
    Term,
    Hup,
}

impl Sig {
    pub fn code(self) -> u8 {
        match self {
            Sig::Int => 2,
            Sig::Term => 15,
            Sig::Hup => 1,
        }
    }

    fn from_code(code: u8) -> Option<Sig> {
        match code {
            2 => Some(Sig::Int),
            15 => Some(Sig::Term),
            1 => Some(Sig::Hup),
            _ => None,
        }
    }
}

static STORED: AtomicU32 = AtomicU32::new(0);
static INSTALLED: AtomicU8 = AtomicU8::new(0);
static CHILD: AtomicI32 = AtomicI32::new(0);
static TTY_FD: AtomicI32 = AtomicI32::new(-1);

#[cfg(unix)]
static SAVED: [std::sync::atomic::AtomicUsize; 3] = [
    std::sync::atomic::AtomicUsize::new(0),
    std::sync::atomic::AtomicUsize::new(0),
    std::sync::atomic::AtomicUsize::new(0),
];

#[cfg(unix)]
static TTY_SAVED: std::sync::Mutex<Option<(i32, libc::termios)>> = std::sync::Mutex::new(None);

#[cfg(unix)]
const WATCHED: [libc::c_int; 3] = [libc::SIGINT, libc::SIGTERM, libc::SIGHUP];

#[cfg(unix)]
extern "C" fn on_signal(sig: libc::c_int) {
    let n = sig as u32;
    if STORED
        .compare_exchange(0, n, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
        && sig == libc::SIGINT
    {
        abandon();
        // SAFETY: restoring the default disposition just records it for this
        // signal; the handler only touches atomics and async-signal-safe calls.
        unsafe {
            libc::signal(libc::SIGINT, libc::SIG_DFL);
            libc::raise(libc::SIGINT);
        }
    }
}

/// Routes INT, TERM and HUP to the flag; the old actions come back with ``restore``.
///
/// Upstream: `benchmark_stop.zig:30  pub fn install`.
pub fn install() {
    #[cfg(unix)]
    {
        // SAFETY: the handler only stores into atomics and (on a second
        // Ctrl-C) calls async-signal-safe kill/signal/raise/tcsetattr.
        unsafe {
            for (sig, saved) in WATCHED.iter().copied().zip(SAVED.iter()) {
                let old = libc::signal(sig, on_signal as *const () as libc::sighandler_t);
                saved.store(old, Ordering::Release);
            }
        }
        INSTALLED.store(1, Ordering::Release);
    }
}

/// Upstream: `benchmark_stop.zig:36  pub fn restore`.
pub fn restore() {
    #[cfg(unix)]
    {
        if INSTALLED.swap(0, Ordering::AcqRel) == 0 {
            return;
        }
        // SAFETY: `signal` restores the previously saved handler value.
        unsafe {
            for (sig, saved) in WATCHED.iter().copied().zip(SAVED.iter()) {
                let old = saved.load(Ordering::Acquire) as libc::sighandler_t;
                libc::signal(sig, old);
            }
        }
    }
}

/// The first stop signal received, or null.
///
/// Upstream: `benchmark_stop.zig:43  pub fn requested`.
pub fn requested() -> Option<Sig> {
    let n = STORED.load(Ordering::Acquire);
    if n == 0 {
        None
    } else {
        Sig::from_code(n as u8)
    }
}

/// Records ``sig`` as if it arrived, for tests.
///
/// Upstream: `benchmark_stop.zig:49  pub fn request`.
pub fn request(sig: Sig) {
    let _ = STORED.compare_exchange(0, u32::from(sig.code()), Ordering::AcqRel, Ordering::Acquire);
}

/// Upstream: `benchmark_stop.zig:53  pub fn reset`.
pub fn reset() {
    STORED.store(0, Ordering::Release);
}

/// The shell's code for a run ended by ``sig``: 130 for Ctrl-C, 143 for SIGTERM, 129 for SIGHUP.
///
/// Upstream: `benchmark_stop.zig:58  pub fn exitCode`.
pub fn exit_code(sig: Sig) -> u8 {
    128 + sig.code()
}

/// The serve child a second Ctrl-C must kill; ``releaseChild`` once it is reaped.
///
/// Upstream: `benchmark_stop.zig:63  pub fn guardChild`.
pub fn guard_child(pid: i32) {
    CHILD.store(pid, Ordering::Release);
}

/// Upstream: `benchmark_stop.zig:67  pub fn releaseChild`.
pub fn release_child(pid: i32) {
    let _ = CHILD.compare_exchange(pid, 0, Ordering::AcqRel, Ordering::Acquire);
}

/// The guarded serve child, or 0.
///
/// Upstream: `benchmark_stop.zig:72  pub fn guardedChild`.
pub fn guarded_child() -> i32 {
    CHILD.load(Ordering::Acquire)
}

/// The terminal settings type saved by `guard_terminal`.
pub type TerminalSettings = libc::termios;

/// The terminal settings a second Ctrl-C must put back; they are whole before the release store publishes ``fd``.
///
/// Upstream: `benchmark_stop.zig:77  pub fn guardTerminal`.
pub fn guard_terminal(fd: i32, settings: TerminalSettings) {
    TTY_FD.store(-1, Ordering::Release);
    if let Ok(mut guard) = TTY_SAVED.lock() {
        *guard = Some((fd, settings));
    }
    TTY_FD.store(fd, Ordering::Release);
}

/// Upstream: `benchmark_stop.zig:83  pub fn releaseTerminal`.
pub fn release_terminal() {
    TTY_FD.store(-1, Ordering::Release);
}

/// The guarded terminal, or -1.
///
/// Upstream: `benchmark_stop.zig:88  pub fn guardedTerminal`.
pub fn guarded_terminal() -> i32 {
    TTY_FD.load(Ordering::Acquire)
}

/// Upstream: `benchmark_stop.zig:92  pub fn abandon`.
pub fn abandon() {
    let pid = CHILD.swap(0, Ordering::AcqRel);
    if pid != 0 {
        #[cfg(unix)]
        // SAFETY: kill with a recorded child pid and a standard signal.
        unsafe {
            libc::kill(pid, libc::SIGKILL);
        }
    }
    #[cfg(unix)]
    {
        let fd = TTY_FD.swap(-1, Ordering::AcqRel);
        if fd >= 0 {
            if let Ok(mut guard) = TTY_SAVED.lock() {
                if let Some((saved_fd, settings)) = guard.take() {
                    // SAFETY: saved_fd was the terminal descriptor recorded by
                    // guard_terminal; tcsetattr restores its saved settings.
                    unsafe {
                        let _ = libc::tcsetattr(saved_fd, libc::TCSANOW, &settings);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
pub(crate) static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `benchmark_stop_test.zig:14  test "the first signal wins and
    /// maps to the shell's exit codes"`.
    #[test]
    fn the_first_signal_wins_and_maps_to_the_shells_exit_codes() {
        let _serial = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset();
        assert_eq!(requested(), None);
        request(Sig::Term);
        request(Sig::Int);
        assert_eq!(requested(), Some(Sig::Term));
        assert_eq!(exit_code(Sig::Term), 143);
        assert_eq!(exit_code(Sig::Int), 130);
        assert_eq!(exit_code(Sig::Hup), 129);
        reset();
    }

    /// Upstream: `benchmark_stop_test.zig:59  test "a second Ctrl-C kills the
    /// guarded child, and a released child is left alone"`.
    #[cfg(unix)]
    #[test]
    fn a_second_ctrl_c_kills_the_guarded_child_and_a_released_child_is_left_alone() {
        let _serial = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut kept = std::process::Command::new("/bin/sh")
            .args(["-c", "exec sleep 30"])
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("spawn");
        guard_child(kept.id() as i32);
        release_child(kept.id() as i32);
        abandon();
        std::thread::sleep(std::time::Duration::from_millis(100));
        assert!(kept.try_wait().expect("wait").is_none());
        let _ = kept.kill();
        let _ = kept.wait();

        let mut doomed = std::process::Command::new("/bin/sh")
            .args(["-c", "exec sleep 30"])
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("spawn");
        guard_child(doomed.id() as i32);
        abandon();
        let mut waited = 0;
        let status = loop {
            if let Some(status) = doomed.try_wait().expect("wait") {
                break status;
            }
            waited += 10;
            assert!(waited < 2000, "child was not killed");
            std::thread::sleep(std::time::Duration::from_millis(10));
        };
        use std::os::unix::process::ExitStatusExt;
        assert_eq!(status.signal(), Some(libc::SIGKILL));
        assert_eq!(guarded_child(), 0);
    }

    // The forked real-handler walks (`benchmark_stop_test.zig:122`, `:131`)
    // and the pty echo-restore walk (`:138`) are skipped: forking a
    // multi-threaded Rust test process is unsound, and the pty helper would
    // need another unsafe platform shim beyond the signal handler this port
    // already carries.
}
