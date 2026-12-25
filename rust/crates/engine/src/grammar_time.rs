//! Host grammar work timings, scoped to one window or lane round.
//!
//! Port of the `Sum` record of `zig/src/core/lanes/grammar_time.zig`. The
//! clock-driven profile and round records stay in the lanes crate's grammar
//! integration (not yet ported); a reply's `Stats.grammar` carries this sum.

/// Window and fill timings accumulated over a reply's grammar work.
///
/// Upstream: `grammar_time.zig:5  pub const Sum`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sum {
    pub windows: u64,
    pub fills: u64,
    pub window_ns: u64,
    pub fill_ns: u64,
}

impl Sum {
    /// Add another sum's counters in place.
    ///
    /// Upstream: `grammar_time.zig:11  pub fn add`.
    pub fn add(&mut self, x: Sum) {
        self.windows += x.windows;
        self.fills += x.fills;
        self.window_ns += x.window_ns;
        self.fill_ns += x.fill_ns;
    }
}

/// The grammar total's name in the engine API.
pub type GrammarTimeSum = Sum;

/// A round's cumulative grammar timings.
///
/// Upstream: `grammar_time.zig:18  pub const Round`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Round {
    pub step: u64,
    pub total: Sum,
}

impl Round {
    /// Reset at a new step and add this round's total.
    ///
    /// Upstream: `grammar_time.zig:22  pub fn add`.
    pub fn add(&mut self, step: u64, x: Sum) {
        if self.step != step {
            *self = Round {
                step,
                total: Sum::default(),
            };
        }
        self.total.add(x);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sums_and_rounds_accumulate_like_upstream() {
        let mut s = Sum::default();
        s.add(Sum {
            windows: 2,
            fills: 4,
            window_ns: 30,
            fill_ns: 20,
        });
        s.add(Sum {
            windows: 1,
            fills: 1,
            window_ns: 5,
            fill_ns: 5,
        });
        assert_eq!(
            s,
            Sum {
                windows: 3,
                fills: 5,
                window_ns: 35,
                fill_ns: 25,
            }
        );
        let mut r = Round::default();
        r.add(7, s);
        assert_eq!(r.step, 7);
        r.add(7, Sum {
            windows: 1,
            fills: 0,
            window_ns: 1,
            fill_ns: 0,
        });
        assert_eq!(r.total.windows, 4);
        r.add(8, Sum {
            windows: 1,
            fills: 1,
            window_ns: 2,
            fill_ns: 3,
        });
        assert_eq!(r.step, 8);
        assert_eq!(r.total, Sum {
            windows: 1,
            fills: 1,
            window_ns: 2,
            fill_ns: 3,
        });
    }
}
