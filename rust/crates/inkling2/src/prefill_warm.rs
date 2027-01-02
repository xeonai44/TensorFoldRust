//! Policy helpers for prefill tail-window tap gating and full-prompt DFlash2
//! warm absorb.
//!
//! Port of `families/inkling2/prefill_warm.zig` (26 lines).

/// First prompt token position DFlash2 can attend from after prefill:
/// `[prompt_len -| (window + block), prompt_len)`.
pub fn tail_start(prompt_len: usize, window: usize, block: usize) -> usize {
    prompt_len.saturating_sub(window + block)
}

/// Whether a prefill chunk ending at `chunk_end` overlaps DFlash2's active
/// context window and needs tap capture.
pub fn chunk_needs_taps(chunk_end: usize, prompt_len: usize, window: usize, block: usize) -> bool {
    if prompt_len == 0 || chunk_end == 0 {
        return false;
    }
    chunk_end > tail_start(prompt_len, window, block)
}

/// Prompt rows from `start` that the drafter absorbs: includes the last prompt
/// row when `warm_last_row`.
pub fn take_rows(start: u64, chunk_rows: u32, prompt_len: usize, warm_last_row: bool) -> u32 {
    if prompt_len == 0 || chunk_rows == 0 {
        return 0;
    }
    let limit: u64 = if warm_last_row {
        prompt_len as u64
    } else {
        prompt_len as u64 - 1
    };
    if start >= limit {
        return 0;
    }
    u64::from(chunk_rows).min(limit - start) as u32
}

/// Whether absorbing `absorbed` rows starting at `start` warmed the final
/// prompt row (`prompt_len - 1`).
pub fn reached_last_row(start: u64, absorbed: u32, prompt_len: usize, warm_last_row: bool) -> bool {
    warm_last_row
        && absorbed > 0
        && prompt_len > 0
        && start + u64::from(absorbed) == prompt_len as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `decode_wave3_test.zig:27` test "prefill warm: tail window
    /// gating skips pre-window chunks and warms last prompt row".
    #[test]
    fn prefill_warm_tail_window_gating_skips_pre_window_chunks_and_warms_last_prompt_row() {
        let prompt_len = 32768usize;
        let win = 2048usize;
        let blk = 8usize;
        assert_eq!(30712, tail_start(prompt_len, win, blk));
        for end in [4096usize, 8192, 12288, 16384, 20480, 24576, 28672] {
            assert!(!chunk_needs_taps(end, prompt_len, win, blk));
        }
        assert!(chunk_needs_taps(32768, prompt_len, win, blk));
        assert_eq!(0, take_rows(0, 1, 1, false));
        assert_eq!(1, take_rows(0, 1, 1, true));
        assert!(reached_last_row(0, 1, 1, true));
        assert_eq!(255, take_rows(0, 256, 256, false));
        assert_eq!(256, take_rows(0, 256, 256, true));
        assert!(reached_last_row(0, 256, 256, true));
    }

    #[test]
    fn the_tail_window_starts_a_window_and_block_back() {
        assert_eq!(tail_start(100, 8, 4), 88);
        // never below zero
        assert_eq!(tail_start(5, 8, 4), 0);
        assert!(chunk_needs_taps(90, 100, 8, 4));
        assert!(!chunk_needs_taps(88, 100, 8, 4));
        assert!(!chunk_needs_taps(0, 100, 8, 4));
        assert!(!chunk_needs_taps(90, 0, 8, 4));
    }

    #[test]
    fn the_absorbed_rows_stop_at_the_last_prompt_row() {
        assert_eq!(take_rows(10, 4, 20, false), 4);
        // the last row is the limit unless warming it
        assert_eq!(take_rows(18, 4, 20, false), 1);
        assert_eq!(take_rows(19, 4, 20, false), 0);
        assert_eq!(take_rows(19, 4, 20, true), 1);
        assert_eq!(take_rows(0, 0, 20, true), 0);
        assert_eq!(take_rows(0, 4, 0, true), 0);
        // the final row is reached exactly at the end
        assert!(reached_last_row(16, 4, 20, true));
        assert!(!reached_last_row(16, 4, 20, false));
        assert!(!reached_last_row(16, 3, 20, true));
        assert!(!reached_last_row(16, 0, 20, true));
    }
}
