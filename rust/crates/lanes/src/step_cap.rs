//! A capped prompt step's cut (the lane host's `max_rows`): extra cuts
//! inside the family's cold chunk, on its row grid.
//!
//! Port of `zig/src/core/lanes/step_cap.zig` (38 lines).

/// A step from `at` to the cold cut `cold`: at most `cap` rows on `grid`,
/// never past `cold`, so every cold cut lands (upstream step_cap.zig:5
/// end).
pub fn end(at: usize, cold: usize, cap: u32, grid: usize) -> usize {
    assert!(grid > 0 && cold > at, "a growing step on a grid");
    if cap == 0 {
        return cold;
    }
    let rows = grid.max(cap as usize / grid * grid);
    cold.min(at + rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cap_cuts_inside_the_cold_chunk_on_the_grid_zero_and_a_wide_cap_run_to_the_cold_cut() {
        // upstream step_cap.zig:8's test
        assert_eq!(end(0, 4096, 0, 128), 4096);
        assert_eq!(end(0, 4096, 512, 128), 512);
        assert_eq!(end(3584, 4096, 512, 128), 4096);
        assert_eq!(end(0, 4096, 8192, 128), 4096); // never past the cold cut
        assert_eq!(end(0, 4096, 500, 128), 384); // floored to the grid
        assert_eq!(end(0, 4096, 64, 128), 128); // at least one grid step
        assert_eq!(end(4096, 4196, 512, 128), 4096 + 100); // a short last chunk ends at the prompt
    }

    #[test]
    fn a_capped_pass_hits_every_cold_cut_whatever_the_caps_between_them() {
        // upstream step_cap.zig:17's test
        let cold = [4096usize, 8192, 9000];
        let caps = [512u32, 0, 128, 1000, 4096, 512];
        let mut at: usize = 0;
        let mut c: usize = 0;
        let mut i: usize = 0;
        let mut hit: usize = 0;
        while at < cold[cold.len() - 1] {
            at = end(at, cold[c], caps[i % caps.len()], 128);
            if at == cold[c] {
                hit += 1;
                c += 1;
            } else {
                assert_eq!(at % 128, 0);
            }
            i += 1;
        }
        assert_eq!(hit, cold.len());
    }
}
