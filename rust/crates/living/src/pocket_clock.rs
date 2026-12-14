//! Where a pocket lesson's round spends its time: wall seconds, trainer
//! passes and rows of each phase, logged a round.
//!
//! Port of `zig/src/living/pocket_clock.zig` (37 lines). The enum indexes by
//! discriminant, and the round's line goes to stderr where `std.log.info`
//! would.

/// A round's phases: examples read, inputs fitted, outputs fitted, the
/// held-out loss read between steps, judging.
///
/// Upstream: `pocket_clock.zig:5  pub const Part`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    Read = 0,
    Fit = 1,
    Values = 2,
    Judge = 3,
    Check = 4,
}

/// The number of phases.
const PARTS: usize = 5;

/// Passes a trainer ran and the rows they held, counted as it steps.
///
/// Upstream: `pocket_clock.zig:9  pub const Count`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Count {
    pub passes: usize,
    pub rows: usize,
}

/// A round's per-phase time and counts.
///
/// Upstream: `pocket_clock.zig:11  pub const Clock`.
#[derive(Clone, Debug, PartialEq)]
pub struct Clock {
    pub seconds: [f64; PARTS],
    pub passes: [usize; PARTS],
    pub rows: [usize; PARTS],
    pub round: usize,
}

impl Default for Clock {
    fn default() -> Clock {
        Clock {
            seconds: [0.0; PARTS],
            passes: [0; PARTS],
            rows: [0; PARTS],
            round: 1,
        }
    }
}

impl Clock {
    /// Adds one phase's step.
    ///
    /// Upstream: `pocket_clock.zig:17  pub fn add`.
    pub fn add(&mut self, part: Part, seconds: f64, before: Count, after: Count) {
        let i = part as usize;
        self.seconds[i] += seconds;
        self.passes[i] += after.passes - before.passes;
        self.rows[i] += after.rows - before.rows;
    }

    /// The round's line, then the counts cleared for the next round.
    ///
    /// Upstream: `pocket_clock.zig:25  pub fn end`.
    pub fn end(&mut self) {
        let s = self.seconds;
        let total: f64 = s.iter().sum();
        eprintln!(
            "slide pocket: round {} took {:.1} s: read {:.1} s ({} passes, {} rows), fit {:.1} s, values {:.1} s ({} passes, {} rows), judge {:.1} s ({} passes), check {:.1} s ({} passes)",
            self.round,
            total,
            s[0],
            self.passes[0],
            self.rows[0],
            s[1],
            s[2],
            self.passes[2],
            self.rows[2],
            s[3],
            self.passes[3],
            s[4],
            self.passes[4]
        );
        *self = Clock {
            round: self.round + 1,
            ..Clock::default()
        };
    }
}

/// Seconds on the awake clock.
///
/// Upstream: `pocket_clock.zig:35  pub fn now`. Rust's `Instant` has no
/// suspend-aware clock, so this is the system clock's epoch seconds.
pub fn now() -> f64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk; this one pins the accumulation and the round
    /// reset.
    #[test]
    fn a_round_accumulates_then_clears() {
        let mut c = Clock::default();
        assert_eq!(c.round, 1);
        c.add(
            Part::Read,
            1.5,
            Count {
                passes: 1,
                rows: 10,
            },
            Count {
                passes: 3,
                rows: 40,
            },
        );
        assert_eq!(c.seconds[0], 1.5);
        assert_eq!(c.passes[0], 2);
        assert_eq!(c.rows[0], 30);
        c.round = 7;
        c.end();
        assert_eq!(c.round, 8);
        assert_eq!(c.passes, [0; PARTS]);
        assert_eq!(c.seconds, [0.0; PARTS]);
        assert!(now() > 0.0);
    }
}
