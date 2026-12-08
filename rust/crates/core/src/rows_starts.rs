//! Planned-prompt start predicates shared by row lookup and page policy.
//!
//! Port of `zig/src/core/rows_starts.zig` (14 lines).

/// Every start below `at` equals the kept list, and `at` is among them
/// (upstream rows_starts.zig:4 sameBelow).
pub fn same_below(starts: &[u32], kept: &[u32], at: u32) -> bool {
    let mut n: usize = 0;
    while n < starts.len() && starts[n] < at {
        n += 1;
    }
    starts[..n] == *kept && starts.contains(&at)
}

/// The kept starts are exactly the grid's multiples below `at` (upstream
/// rows_starts.zig:10 onGrid).
pub fn on_grid(kept: &[u32], at: u32, grid: u32) -> bool {
    if kept.len() != (at.saturating_sub(1) / grid) as usize {
        return false;
    }
    kept.iter()
        .enumerate()
        .all(|(i, k)| *k == (i as u32 + 1) * grid)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_start_predicates_match_their_lists() {
        // upstream carries no test in the file; the walk pins both
        assert!(same_below(&[2, 4, 8], &[2, 4], 8));
        assert!(!same_below(&[2, 4, 8], &[2], 8));
        assert!(!same_below(&[2, 4], &[2, 4], 8)); // 8 absent
        assert!(on_grid(&[4, 8], 9, 4));
        assert!(!on_grid(&[4], 9, 4));
        assert!(!on_grid(&[4, 9], 9, 4));
    }
}
