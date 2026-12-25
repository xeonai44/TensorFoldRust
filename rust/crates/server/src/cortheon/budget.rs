//! A page read's parsing budget: readers check it as they go, and once it
//! runs out they stop and keep what they read.
//!
//! Port of `zig/src/server/cortheon/budget.zig` (43 lines). The clock is
//! `std::time::Instant` instead of `std.Io`; the step count is identical.

use std::time::{Duration, Instant};

/// How long one page's parsing may take; with no clock and no steps it
/// never runs out.
///
/// Upstream: `budget.zig:5  pub const Budget`.
#[derive(Clone, Debug, Default)]
pub struct Budget {
    /// When the clock budget runs out; None: no clock.
    deadline: Option<Instant>,
    /// Tests and the fuzz harness: run out after this many checks.
    pub steps: Option<u32>,
    pub calls: u32,
    pub spent: bool,
}

impl Budget {
    /// `ms` milliseconds of parsing from now.
    ///
    /// Upstream: `budget.zig:13  pub fn init`.
    pub fn init(ms: u32) -> Budget {
        Budget {
            deadline: Some(Instant::now() + Duration::from_millis(u64::from(ms))),
            ..Budget::default()
        }
    }

    /// A budget that never runs out by clock (only by `steps`, if set).
    pub fn steps(steps: u32) -> Budget {
        Budget {
            steps: Some(steps),
            ..Budget::default()
        }
    }

    /// Whether the budget has run out; the clock is read every 64th check,
    /// and once out it stays out.
    ///
    /// Upstream: `budget.zig:19  pub fn out`.
    pub fn out(&mut self) -> bool {
        if self.spent {
            return true;
        }
        self.calls = self.calls.wrapping_add(1);
        if let Some(n) = self.steps {
            self.spent = self.calls > n;
        }
        if let Some(deadline) = self.deadline {
            if self.calls % 64 == 1 && Instant::now() >= deadline {
                self.spent = true;
            }
        }
        self.spent
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_budget_runs_out_by_its_clock_or_its_steps_and_stays_out() {
        // upstream budget.zig:34
        let mut never = Budget::default();
        for _ in 0..1000 {
            assert!(!never.out());
        }
        let mut spent = Budget::init(0);
        assert!(spent.out() && spent.out());
        let mut three = Budget::steps(3);
        for _ in 0..3 {
            assert!(!three.out());
        }
        assert!(three.out() && three.out());
        let mut long = Budget::init(60_000);
        for _ in 0..1000 {
            assert!(!long.out());
        }
    }
}
