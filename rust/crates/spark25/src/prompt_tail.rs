//! Spark2.5's facts for core's prompt tail on CUDA: nothing but the head reads
//! a prompt chunk's last layer.
//!
//! Port of `zig/src/families/spark25/prompt_tail.zig` (28 lines).

use tensorfold_core::prompt_tail::Facts;

/// The tail starts on a 64-row boundary of its chunk, so its rows keep the
/// tiles they have in the whole chunk.
pub const ALIGN_ROWS: usize = 64;

/// The last layer's first row of a chunk (`last`: the prompt's last); `None`
/// runs every row, `Some(rows)` none.
///
/// Upstream: `prompt_tail.zig:9  pub fn first`.
#[must_use]
pub fn first(rows: usize, last: bool) -> Option<usize> {
    if rows == 0 {
        return None;
    }
    if !last {
        return Some(rows);
    }
    let from = tensorfold_core::prompt_tail::start(Facts::new(rows, 1))? / ALIGN_ROWS * ALIGN_ROWS;
    if from == 0 {
        None
    } else {
        Some(from)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spark25_prompt_tail_an_earlier_chunk_runs_no_row_past_its_caches_the_last_a_64_aligned_tile_with_its_last_row()
    {
        // Mirrors prompt_tail.zig:14.
        assert_eq!(Some(512), first(512, false));
        assert_eq!(Some(384), first(512, true));
        assert_eq!(Some(320), first(500, true));
        assert_eq!(Some(64), first(192, true));
        assert_eq!(None, first(191, true));
        assert_eq!(None, first(128, true));
        assert_eq!(None, first(0, false));
        for rows in [129usize, 200, 300, 511, 512] {
            let Some(s) = first(rows, true) else {
                continue;
            };
            assert!(s % ALIGN_ROWS == 0);
            let tail = tensorfold_core::prompt_tail::ROWS;
            assert!(rows - s >= tail && rows - s < tail + ALIGN_ROWS);
        }
    }
}
