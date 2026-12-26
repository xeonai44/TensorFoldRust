//! The lane allocator's prices for shared rounds, timed at load on a free
//! session: shared forwards and a chained draft.
//!
//! Port of `zig/src/families/flashnext/batch_costs.zig` (145 lines): the pure
//! fit rule and cost-cache facts. Timing needs the Metal forward, session and
//! encoder (`timeCosts`, `time`, `windowMs`, `chainMs`) and stays a gap.

use crate::replay::MAXR;

/// A chained head step's measured milliseconds per draft (upstream
/// `batch_costs.zig:11`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Costs {
    pub step_ms: f64,
}

const PROMPT: usize = 192;
/// Cache rows a session needs to be timed on: the scratch prompt, then windows
/// of up to MAXR rows past it.
///
/// Upstream: `batch_costs.zig:18  pub const ROWS`.
pub const ROWS: usize = PROMPT + MAXR + 1;

/// Whether a session of `cap` rows can be timed on (the chained drafts stay
/// inside the widest window).
///
/// Upstream: `batch_costs.zig:37  pub fn fits`.
#[must_use]
pub fn fits(cap: usize) -> bool {
    cap >= ROWS
}

/// Upstream: `batch_costs.zig:41  fn tokenAt`.
#[must_use]
pub fn token_at(i: usize) -> u32 {
    ((37 * i + 11) % 50_000 + 1000) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors batch_costs.zig:132.
    #[test]
    fn timing_needs_the_scratch_prompt_and_the_widest_window_past_it() {
        assert_eq!(192 + MAXR + 1, ROWS);
        assert!(!fits(ROWS - 1));
        assert!(fits(ROWS));
        assert!(!fits(160)); // --context 128's sessions
    }
}
