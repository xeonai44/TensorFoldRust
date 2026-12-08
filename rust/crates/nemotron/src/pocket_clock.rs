//! Where a pocket lesson's round spends its time: wall seconds, trainer
//! passes and rows of each phase, logged a round.
//!
//! Port of `zig/src/living/pocket_clock.zig` (37 lines).

/// A round's phases: examples read, inputs fitted, outputs fitted, the
/// held-out loss read between steps, judging (upstream pocket_clock.zig:5
/// Part).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    Read,
    Fit,
    Values,
    Judge,
    Check,
}

/// The phases in their order.
pub const PARTS: [Part; 5] = [Part::Read, Part::Fit, Part::Values, Part::Judge, Part::Check];

fn index(part: Part) -> usize {
    match part {
        Part::Read => 0,
        Part::Fit => 1,
        Part::Values => 2,
        Part::Judge => 3,
        Part::Check => 4,
    }
}

/// Passes a trainer ran and the rows they held, counted as it steps
/// (upstream pocket_clock.zig:9 Count).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Count {
    pub passes: usize,
    pub rows: usize,
}

/// The awake clock a round reads (upstream's `std.Io` clock).
pub trait Clock {
    fn awake_ns(&self) -> u128;
}

/// The process's monotonic clock.
#[derive(Default)]
pub struct Monotonic {
    start: Option<std::time::Instant>,
}

impl Clock for Monotonic {
    fn awake_ns(&self) -> u128 {
        match &self.start {
            Some(start) => start.elapsed().as_nanos(),
            None => 0,
        }
    }
}

/// The round's clock (upstream pocket_clock.zig:11 Clock).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PocketClock {
    pub seconds: [f64; 5],
    pub passes: [usize; 5],
    pub rows: [usize; 5],
    pub round: usize,
}

impl Default for PocketClock {
    fn default() -> PocketClock {
        PocketClock {
            seconds: [0.0; 5],
            passes: [0; 5],
            rows: [0; 5],
            round: 1,
        }
    }
}

impl PocketClock {
    /// Count one phase's step.
    pub fn add(&mut self, part: Part, seconds: f64, before: Count, after: Count) {
        let i = index(part);
        self.seconds[i] += seconds;
        self.passes[i] += after.passes - before.passes;
        self.rows[i] += after.rows - before.rows;
    }

    /// The round's line, then the counts cleared for the next round
    /// (upstream pocket_clock.zig:20 end).
    pub fn end(&mut self) {
        let s = self.seconds;
        let total: f64 = s.iter().sum();
        eprintln!(
            "slide pocket: round {} took {total:.1} s: read {:.1} s ({} passes, {} rows), fit {:.1} s, values {:.1} s ({} passes, {} rows), judge {:.1} s ({} passes), check {:.1} s ({} passes)",
            self.round,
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
            self.passes[4],
        );
        *self = PocketClock {
            round: self.round + 1,
            ..PocketClock::default()
        };
    }
}

/// Seconds on the awake clock (upstream pocket_clock.zig:35 now).
pub fn now(clock: &impl Clock) -> f64 {
    clock.awake_ns() as f64 / 1e9
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_round_counts_its_phases_then_clears() {
        let mut c = PocketClock::default();
        c.add(Part::Read, 1.5, Count::default(), Count { passes: 2, rows: 10 });
        c.add(Part::Values, 0.5, Count { passes: 2, rows: 10 }, Count { passes: 3, rows: 14 });
        assert_eq!(c.seconds[0], 1.5);
        assert_eq!(c.rows[2], 4);
        c.end();
        assert_eq!(c.round, 2);
        assert_eq!(c.seconds, [0.0; 5]);
        // the clock reads the elapsed nanoseconds in seconds
        let clock = Monotonic::default();
        assert_eq!(now(&clock), 0.0);
        assert_eq!(PARTS.len(), 5);
    }
}
