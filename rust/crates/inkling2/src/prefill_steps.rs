//! Where a prompt's prefill chunks end, so each row takes the same kernels
//! whatever the Mac's prompt chunk (#5917).
//!
//! Port of `zig/src/families/inkling2/metal_exl3/prefill_steps.zig` (41 lines).

/// A prompt whose cached and new rows are at most this many is fed in `small`
/// steps.
pub const SHORT_PROMPT_CAP: usize = 256;
/// Every prompt chunk (128, 512 or 4096 rows) is a multiple of this, so chunks
/// keep their segment's query-tile grid.
pub const ALIGN_ROWS: usize = 128;
/// A chunk of at most this many rows takes the decode-shaped kernels
/// (attention_plan.split_rows).
pub const SMALL_ROWS: usize = 64;

/// The next chunk's end: a long segment's last remainder of at most
/// `small_rows` past whole blocks is a chunk alone.
///
/// Upstream: `prefill_steps.zig:12  pub fn stepEnd`.
pub fn step_end(
    base: usize,
    at: usize,
    len: usize,
    rows: usize,
    small: usize,
    marks: &[&[u32]],
) -> usize {
    let short = base + len <= SHORT_PROMPT_CAP;
    let step = if short { rows.min(small) } else { rows };
    let mut seg_end = len;
    for list in marks {
        for &x in *list {
            let x = x as usize;
            if x > base + at && x < base + seg_end {
                seg_end = x - base;
            }
        }
    }
    let mut end = seg_end.min(at + step);
    if !short {
        let left = seg_end - at;
        let tail = left % ALIGN_ROWS;
        if tail > 0 && tail <= SMALL_ROWS && left > tail {
            end = end.min(seg_end - tail);
        }
    }
    end
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors prefill_steps.zig:28: a long prompt's small remainder is its own
    /// chunk at every chunk size; a short prompt keeps its steps.
    #[test]
    fn a_long_prompts_small_remainder_is_its_own_chunk() {
        let none: [&[u32]; 0] = [];
        // 2571 rows: 2560 in whole blocks, then 11 rows alone, at 128, 512 and
        // 4096-row chunks alike
        assert_eq!(step_end(0, 0, 2571, 4096, 64, &none), 2560);
        assert_eq!(step_end(0, 2560, 2571, 4096, 64, &none), 2571);
        assert_eq!(step_end(0, 2048, 2571, 512, 64, &none), 2560);
        // a remainder over 64 rows rides with its block; a prompt of 256 rows
        // or fewer keeps 64-row steps
        assert_eq!(step_end(0, 512, 600, 512, 64, &none), 600);
        assert_eq!(step_end(0, 0, 200, 4096, 64, &none), 64);
        // a cut ends a segment; its remainder is counted from the cut
        let cuts: [&[u32]; 1] = [&[900]];
        assert_eq!(step_end(0, 0, 3000, 4096, 64, &cuts), 896);
        assert_eq!(step_end(0, 896, 3000, 4096, 64, &cuts), 900);
    }
}
