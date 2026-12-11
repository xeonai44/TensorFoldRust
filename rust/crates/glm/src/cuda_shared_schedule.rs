//! The actual decode fork/join schedule, including the failure path before
//! shared scratch may be reused.
//!
//! Port of `zig/src/families/glm/cuda_shared_schedule.zig` (60 lines).

/// The decode steps the schedule drives (upstream's `anytype` worker).
pub trait Steps {
    /// The step's refusal.
    type Error;

    fn fork(&mut self) -> Result<(), Self::Error>;
    fn shared(&mut self) -> Result<(), Self::Error>;
    fn ready(&mut self) -> Result<(), Self::Error>;
    fn routed(&mut self) -> Result<(), Self::Error>;
    fn join(&mut self) -> Result<(), Self::Error>;
    fn combine(&mut self) -> Result<(), Self::Error>;

    /// Undo a partially queued fork: ready then join. Upstream's own `recover`
    /// (cuda_shared_schedule.zig:41), which a worker may override.
    fn recover(&mut self) {
        let _ = self.ready();
        let _ = self.join();
    }
}

/// Fork, run the shared expert, join, then combine; a failure before the join
/// completes recovers the partially queued work first.
///
/// Upstream: `cuda_shared_schedule.zig:3  pub fn run`.
///
/// # Errors
/// The first step's refusal.
pub fn run<W: Steps>(w: &mut W) -> Result<(), W::Error> {
    w.fork()?;
    let mut joined = false;
    let result = schedule(w, &mut joined);
    if result.is_err() && !joined {
        w.recover();
    }
    result
}

fn schedule<W: Steps>(w: &mut W, joined: &mut bool) -> Result<(), W::Error> {
    w.shared()?;
    w.ready()?;
    w.routed()?;
    w.join()?;
    *joined = true;
    w.combine()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The test's refusal.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Planted;

    impl std::fmt::Display for Planted {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("Planted")
        }
    }

    impl std::error::Error for Planted {}

    /// The steps as tags, optionally failing at one.
    #[derive(Debug, Default)]
    struct Recording {
        trace: [u8; 9],
        used: usize,
        fail: u8,
    }

    impl Recording {
        fn emit(&mut self, tag: u8) -> Result<(), Planted> {
            self.trace[self.used] = tag;
            self.used += 1;
            if self.fail == tag {
                return Err(Planted);
            }
            Ok(())
        }
    }

    impl Steps for Recording {
        type Error = Planted;
        fn fork(&mut self) -> Result<(), Planted> {
            self.emit(b'F')
        }
        fn shared(&mut self) -> Result<(), Planted> {
            self.emit(b'S')
        }
        fn ready(&mut self) -> Result<(), Planted> {
            self.emit(b'E')
        }
        fn routed(&mut self) -> Result<(), Planted> {
            self.emit(b'R')
        }
        fn join(&mut self) -> Result<(), Planted> {
            self.emit(b'J')
        }
        fn combine(&mut self) -> Result<(), Planted> {
            self.emit(b'C')
        }
        fn recover(&mut self) {
            self.fail = 0;
            self.ready().expect("ready");
            self.join().expect("join");
        }
    }

    /// Mirrors cuda_shared_schedule.zig:47: the production schedule joins
    /// success and every partially queued failure.
    #[test]
    fn the_schedule_joins_success_and_every_partially_queued_failure() {
        let mut ok = Recording::default();
        run(&mut ok).expect("the schedule");
        assert_eq!(&ok.trace[..ok.used], b"FSERJC");
        for &tag in b"SERJ" {
            let mut bad = Recording {
                fail: tag,
                ..Recording::default()
            };
            assert_eq!(run(&mut bad), Err(Planted));
            assert!(
                bad.trace[..bad.used].ends_with(b"EJ"),
                "tag {}: {:?}",
                tag as char,
                &bad.trace[..bad.used]
            );
            assert!(!bad.trace[..bad.used].contains(&b'C'));
        }
        let mut after = Recording {
            fail: b'C',
            ..Recording::default()
        };
        assert_eq!(run(&mut after), Err(Planted));
        assert_eq!(&after.trace[..after.used], b"FSERJC");
    }
}
