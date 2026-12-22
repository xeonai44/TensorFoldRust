//! Parks and restores off the round: a tier thread runs each job's file I/O
//! until the plan settles it (`Store.settle`).
//!
//! Port of `zig/src/sessions/jobs.zig` (149 lines): this is the job's shared
//! state half; the payload and the runner follow.

use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::Mutex;

/// What a job does.
///
/// Upstream: `jobs.zig:8  pub const Kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Park,
    Restore,
}

/// A job's life.
///
/// Upstream: `jobs.zig:9  pub const State`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum State {
    Queued = 0,
    Running = 1,
    Done = 2,
    Failed = 3,
}

impl State {
    fn of(code: u8) -> State {
        match code {
            1 => State::Running,
            2 => State::Done,
            3 => State::Failed,
            _ => State::Queued,
        }
    }
}

/// The state a store thread and the tier thread share: the job's life, its
/// first error and its timings.
///
/// Upstream: `Job`'s `state`, `err`, `started_ns`, `elapsed_ns` and `size`
/// fields (the `anyerror` is kept as its text; the monotonic i96 becomes u64
/// nanoseconds).
#[derive(Debug, Default)]
pub struct JobState {
    state: AtomicU8,
    err: Mutex<Option<String>>,
    started_ns: AtomicU64,
    elapsed_ns: AtomicU64,
    /// The park's written size.
    size: AtomicU64,
}

impl JobState {
    /// A queued job.
    ///
    /// Upstream: the fields' defaults (`jobs.zig:15`).
    pub fn new() -> JobState {
        JobState::default()
    }

    /// Whether the job has finished (well or failed).
    ///
    /// Upstream: `jobs.zig:35  pub fn done`.
    pub fn done(&self) -> bool {
        matches!(self.state(), State::Done | State::Failed)
    }

    /// The job's current state.
    pub fn state(&self) -> State {
        State::of(self.state.load(Ordering::Acquire))
    }

    /// Marks the job running at `started_ns`.
    ///
    /// Upstream: `jobs.zig:56  fn run`'s start.
    pub fn start(&self, started_ns: u64) {
        self.started_ns.store(started_ns, Ordering::Relaxed);
        self.state.store(State::Running as u8, Ordering::Release);
    }

    /// Marks the job finished at `now_ns`: its error (the first kept) and the
    /// park's size.
    ///
    /// Upstream: `jobs.zig:66  fn run`'s end.
    pub fn finish(&self, err: Option<String>, size: u64, now_ns: u64) {
        let failed = err.is_some();
        if let Some(e) = err {
            let mut slot = self.err.lock().expect("job error lock");
            if slot.is_none() {
                *slot = Some(e);
            }
        }
        self.size.store(size, Ordering::Relaxed);
        let started = self.started_ns.load(Ordering::Relaxed);
        self.elapsed_ns.store(now_ns.saturating_sub(started), Ordering::Relaxed);
        self.state.store(
            if failed { State::Failed as u8 } else { State::Done as u8 },
            Ordering::Release,
        );
    }

    /// The first error's text, if any.
    pub fn err(&self) -> Option<String> {
        self.err.lock().expect("job error lock").clone()
    }

    /// The park's written size.
    pub fn size(&self) -> u64 {
        self.size.load(Ordering::Relaxed)
    }

    /// The job's run time in nanoseconds.
    pub fn elapsed_ns(&self) -> u64 {
        self.elapsed_ns.load(Ordering::Relaxed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The port adds this walk: a job runs to done or failed, keeps its first
    /// error, and records its size and elapsed time.
    #[test]
    fn a_job_runs_to_done_or_failed_and_keeps_its_first_error() {
        let j = JobState::new();
        assert_eq!(j.state(), State::Queued);
        assert!(!j.done());
        j.start(100);
        assert_eq!(j.state(), State::Running);
        j.finish(Some("BadHeader".to_string()), 4096, 250);
        assert!(j.done());
        assert_eq!(j.state(), State::Failed);
        assert_eq!(j.elapsed_ns(), 150);
        assert_eq!(j.size(), 4096);
        // a second finish keeps the first error
        j.finish(Some("Truncated".to_string()), 0, 300);
        assert_eq!(j.err(), Some("BadHeader".to_string()));

        let k = JobState::new();
        k.start(10);
        k.finish(None, 512, 20);
        assert!(k.done());
        assert_eq!(k.state(), State::Done);
        assert!(k.err().is_none());
        assert_eq!(k.elapsed_ns(), 10);
    }
}
