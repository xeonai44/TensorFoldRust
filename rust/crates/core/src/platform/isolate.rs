//! A test body run in a forked child, so a panic in the code under test
//! fails that test instead of the whole binary.
//!
//! Port of `zig/src/platform/isolate.zig` (33 lines).

/// What happened to the isolated body.
///
/// Upstream: `isolate.zig:5  pub const Outcome`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Passed,
    Failed,
    Panicked,
    Hung,
}

/// Why an isolated run could not start.
///
/// Upstream: `isolate.zig:8  run`'s error set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunError {
    SkipZigTest,
    ForkFailed,
}

impl RunError {
    pub fn as_str(self) -> &'static str {
        match self {
            RunError::SkipZigTest => "SkipZigTest",
            RunError::ForkFailed => "ForkFailed",
        }
    }
}

impl std::fmt::Display for RunError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::error::Error for RunError {}

/// Runs `body` in a child: [`Outcome::Passed`], [`Outcome::Failed`] (an
/// error, named on stderr), [`Outcome::Panicked`] (a signal) or
/// [`Outcome::Hung`] (60 s, killed). Windows skips.
///
/// Upstream: `isolate.zig:8  pub fn run`.
///
/// # Errors
/// [`RunError::SkipZigTest`] on Windows and [`RunError::ForkFailed`] when
/// `fork` fails.
pub fn run<F>(body: F) -> Result<Outcome, RunError>
where
    F: FnOnce() -> Result<(), &'static str>,
{
    #[cfg(unix)]
    {
        child(body)
    }
    #[cfg(not(unix))]
    {
        let _ = body;
        Err(RunError::SkipZigTest)
    }
}

#[cfg(unix)]
fn child<F>(body: F) -> Result<Outcome, RunError>
where
    F: FnOnce() -> Result<(), &'static str>,
{
    // SAFETY: `fork` duplicates the process; the child branch below runs the
    // body and exits with `_exit` (no Rust destructors in the child), and the
    // parent waits on the returned pid.
    let pid = unsafe { libc::fork() };
    if pid < 0 {
        return Err(RunError::ForkFailed);
    }
    if pid == 0 {
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(body));
        match result {
            Ok(Ok(())) => {}
            Ok(Err(err)) => {
                // SAFETY: writing a fixed stack buffer to stderr is
                // async-signal-safe and avoids allocating in the forked child.
                unsafe {
                    let mut buf = [0u8; 256];
                    let prefix = b"isolated test body returned ";
                    let mut len = 0usize;
                    for &b in prefix {
                        if len < buf.len() {
                            buf[len] = b;
                            len += 1;
                        }
                    }
                    for &b in err.as_bytes() {
                        if len < buf.len() {
                            buf[len] = b;
                            len += 1;
                        }
                    }
                    if len < buf.len() {
                        buf[len] = b'\n';
                        len += 1;
                    }
                    libc::write(2, buf.as_ptr().cast(), len);
                    libc::_exit(1);
                }
            }
            Err(_) => {
                // A panic unwinds into catch_unwind; aborting gives the
                // parent the signal its Zig counterpart sees.
                // SAFETY: abort has no preconditions.
                unsafe { libc::abort() };
            }
        }
        // SAFETY: the child exits directly, skipping inherited Rust state.
        unsafe { libc::_exit(0) };
    }
    let mut status: libc::c_int = 0;
    for _ in 0..60_000 {
        // SAFETY: `status` is a valid out-pointer and `pid` is our child.
        let waited = unsafe { libc::waitpid(pid, &mut status, libc::WNOHANG) };
        if waited == pid {
            if status & 0x7f != 0 {
                return Ok(Outcome::Panicked);
            }
            return Ok(if (status >> 8) & 0xff == 0 {
                Outcome::Passed
            } else {
                Outcome::Failed
            });
        }
        let req = libc::timespec {
            tv_sec: 0,
            tv_nsec: 1_000_000,
        };
        // SAFETY: `req` is a valid timespec; the null remainder is accepted.
        unsafe {
            libc::nanosleep(&req, std::ptr::null_mut());
        }
    }
    // SAFETY: `pid` is our child and the status pointer is valid.
    unsafe {
        libc::kill(pid, libc::SIGKILL);
        libc::waitpid(pid, &mut status, 0);
    }
    Ok(Outcome::Hung)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: the isolated child reports success, an error string, and a
    /// panic as the four outcomes upstream's Zig helper distinguishes.
    #[test]
    #[cfg(unix)]
    fn isolated_outcomes_distinguish_passed_failed_and_panicked() {
        assert_eq!(run(|| Ok(())), Ok(Outcome::Passed));
        assert_eq!(run(|| Err("planted")), Ok(Outcome::Failed));
        assert_eq!(run(|| panic!("planted panic")), Ok(Outcome::Panicked));
    }
}
