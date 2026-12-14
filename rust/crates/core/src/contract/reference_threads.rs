//! Bounded scheduling of independent contract-reference jobs; each job
//! retains its own arithmetic order.
//!
//! Port of `zig/src/core/contract/reference_threads.zig` (44 lines). The
//! spawn-failure modes are kept as an injectable policy so the fallback path
//! stays walkable.

/// The most workers a run starts.
///
/// Upstream: `reference_threads.zig:5  pub const maximum`.
pub const MAXIMUM: usize = 8;

/// How a run pretends spawning goes.
///
/// Upstream: `reference_threads.zig:6  pub const Mode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Normal,
    PartialFailure,
    AllFailure,
}

/// One reference job.
pub trait Job: Send {
    fn run(&mut self);
}

/// The workers a run starts for `requested` over `items`.
///
/// Upstream: `reference_threads.zig:8  pub fn count`.
pub fn count(requested: usize, items: usize) -> usize {
    requested.clamp(1, MAXIMUM).min(items)
}

/// Runs every job, on scoped threads where spawning succeeds and inline
/// where the mode says it fails.
///
/// Upstream: `reference_threads.zig:12  pub fn run`. Zig's
/// `builtin.single_threaded` target has no Rust equivalent here; a
/// single-core host still runs the same jobs, just scheduled by the OS.
pub fn run<J: Job>(jobs: &mut [J], mode: Mode) {
    if jobs.is_empty() {
        return;
    }
    if jobs.len() > MAXIMUM {
        for job in jobs {
            job.run();
        }
        return;
    }
    let (first, rest) = jobs.split_first_mut().expect("a job");
    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for (worker, job) in rest.iter_mut().enumerate() {
            let worker = worker + 1;
            let fails = mode == Mode::AllFailure
                || (mode == Mode::PartialFailure && worker % 2 == 0);
            if fails {
                job.run();
            } else {
                handles.push(s.spawn(move || job.run()));
            }
        }
        first.run();
        for h in handles {
            h.join().expect("a reference worker");
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Counter {
        completed: usize,
    }

    impl Job for Counter {
        fn run(&mut self) {
            self.completed += 1;
        }
    }

    /// Upstream: `reference_threads.zig:29  test "reference threads complete
    /// every partition for normal and failed spawns"`.
    #[test]
    fn every_partition_completes() {
        for size in [0usize, 1, 3, 8, 11] {
            for mode in [Mode::Normal, Mode::PartialFailure, Mode::AllFailure] {
                let mut jobs: [Counter; 11] = std::array::from_fn(|_| Counter { completed: 0 });
                run(&mut jobs[..size], mode);
                assert!(
                    jobs[..size].iter().all(|j| j.completed == 1),
                    "size {size} mode {mode:?}"
                );
                assert!(jobs[size..].iter().all(|j| j.completed == 0));
            }
        }
        assert!(count(99, 99) <= MAXIMUM);
        assert_eq!(count(0, 99), 1);
        assert_eq!(count(99, 0), 0);
    }
}
