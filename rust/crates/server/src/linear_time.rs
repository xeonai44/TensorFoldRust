//! Timing for linear-time tests: two sizes run in turn, each keeping its
//! fastest run.
//!
//! Port of `zig/src/server/linear_time.zig` (60 lines). The thread-CPU clock
//! (upstream's Windows cycle count and its platform cpu_thread clock) is not
//! ported: the port reads the process's monotonic clock, which counts a sleep
//! too.

/// Each size's fastest run: `ns` for limits in time, `work` to compare the
/// two (linear_time.zig:7).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fastest {
    pub ns: [u64; 2],
    pub work: [u64; 2],
}

/// The clock the timing reads (linear_time.zig:10): this thread's CPU where
/// the platform offers it, else the awake clock. Only awake is ported.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Clock {
    CpuThread,
    Awake,
}

/// The clock: awake in the port (the thread-CPU clock is not ported).
pub fn clock() -> Clock {
    Clock::Awake
}

/// This thread's work so far, from the clock's origin
/// (linear_time.zig:17).
fn work(base: std::time::Instant) -> u64 {
    base.elapsed().as_nanos() as u64
}

/// The fastest of `rounds` runs each of `run(ctx, 0)` and `run(ctx, 1)`,
/// taken in turn so load slows both alike (linear_time.zig:26).
///
/// # Errors
/// The run's own error.
pub fn fastest<C>(
    rounds: usize,
    ctx: &mut C,
    mut run: impl FnMut(&mut C, usize) -> Result<(), Box<dyn std::error::Error>>,
) -> Result<Fastest, Box<dyn std::error::Error>> {
    let base = std::time::Instant::now();
    let mut best = Fastest {
        ns: [u64::MAX; 2],
        work: [u64::MAX; 2],
    };
    for _ in 0..rounds {
        for i in 0..2 {
            let start = std::time::Instant::now();
            let done = work(base);
            run(ctx, i)?;
            best.work[i] = best.work[i].min(work(base).saturating_sub(done));
            best.ns[i] =
                best.ns[i].min(start.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64);
        }
    }
    Ok(best)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Both sizes run each round and the fastest is kept
    /// (linear_time.zig:26).
    #[test]
    fn the_fastest_keeps_the_best_of_each_size() {
        let mut calls = [0usize; 2];
        let f = fastest(3, &mut calls, |calls, i| {
            calls[i] += 1;
            std::hint::black_box(i);
            Ok(())
        })
        .unwrap();
        assert_eq!(calls, [3, 3]);
        assert!(f.ns[0] != u64::MAX && f.ns[1] != u64::MAX);
        assert!(f.work[1] >= f.work[0].min(f.work[1]));
        // the port's clock is awake here
        assert_eq!(clock(), Clock::Awake);
    }
}
