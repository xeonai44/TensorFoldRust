//! The target's forward ms by round rows, timed before any stream opens.
//!
//! Port of the host widths/chains arithmetic of
//! `zig/src/families/kolibri1/row_costs.zig` (`widths`, `chainsFor`,
//! `widthsFor`). The calibration run needs CUDA and a model and is not part of
//! this slice.

use crate::context::RESERVE;

/// The widest window a stream verifies: one-row steps and every wider window
/// give a row the same bits.
pub const MAX_WINDOW: u32 = RESERVE as u32;

/// Round widths timed (the lane core interpolates between them and scales past
/// the widest).
pub const WIDTHS: [u32; 12] = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64];

/// Chains a round of `rows` rows takes: windows of at most `MAX_WINDOW` rows,
/// as even as they split.
///
/// Upstream: `row_costs.zig:14  pub fn chainsFor`.
#[must_use]
pub fn chains_for(rows: u32) -> u32 {
    rows.div_ceil(MAX_WINDOW)
}

/// Widths a round over `slots` streams can take: each stream's window at most
/// `MAX_WINDOW` rows.
///
/// Upstream: `row_costs.zig:58  pub fn widthsFor`.
#[must_use]
pub fn widths_for(slots: usize) -> usize {
    let mut n = 0usize;
    while n < WIDTHS.len() && chains_for(WIDTHS[n]) as usize <= slots {
        n += 1;
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `row_costs.zig:88  test "a round splits into windows of at most max_window rows"`.
    #[test]
    fn a_round_splits_into_windows_of_at_most_max_window_rows() {
        assert_eq!(chains_for(1), 1);
        assert_eq!(chains_for(16), 1);
        assert_eq!(chains_for(17), 2);
        assert_eq!(chains_for(64), 4);
        for w in WIDTHS {
            assert!(chains_for(w) * MAX_WINDOW >= w);
        }
    }

    /// Upstream: `row_costs.zig:96  test "calibration times the widths 1, 2 and 3 streams can take, without asking four slots"`.
    #[test]
    fn calibration_times_the_widths_1_2_and_3_streams_can_take_without_asking_four_slots() {
        assert_eq!(widths_for(0), 0);
        for (slots, widest, n) in [
            (1usize, 16u32, 8usize),
            (2, 32, 10),
            (3, 48, 11),
            (4, 64, 12),
            (8, 64, 12),
        ] {
            assert_eq!(widths_for(slots), n);
            assert_eq!(WIDTHS[widths_for(slots) - 1], widest);
            assert!(chains_for(WIDTHS[n - 1]) as usize <= slots);
        }
    }
}
