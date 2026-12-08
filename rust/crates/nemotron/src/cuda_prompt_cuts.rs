//! Where a prompt pass cuts its chunks: a row's bits are the same wherever
//! the cuts fall, so states keep at any row.
//!
//! Port of `zig/src/families/nemotron/cuda_prompt_cuts.zig` (45 lines).

/// The end of the chunk starting at `at`: `step` rows on, the prompt's end,
/// or the first of `cuts` before them (upstream cuda_prompt_cuts.zig:5
/// end).
pub fn end(at: usize, len: usize, step: usize, cuts: &[u32]) -> usize {
    let mut e = len.min(at + step);
    for m in cuts {
        if *m as usize > at && (*m as usize) < e {
            e = *m as usize;
        }
    }
    e
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunks_run_step_rows_from_where_a_pass_starts_and_a_cut_ends_one() {
        // upstream cuda_prompt_cuts.zig:11's test
        let step = 2048;
        let mut ends = [0usize; 4];
        let mut at: usize = 0;
        for c in ends.iter_mut() {
            *c = end(at, 5000, step, &[4990, 1500]);
            at = *c;
        }
        assert_eq!(ends, [1500, 3548, 4990, 5000]);
        assert_eq!(end(2100, 5000, step, &[]), 4148); // a resumed pass
        assert_eq!(end(0, 5000, step, &[2048]), 2048); // a cut at a chunk's end adds none
        assert_eq!(end(0, 1000, step, &[0, 1000]), 1000); // cuts at the start or end cut nothing
    }

    #[test]
    fn message_start_cuts_visit_every_row_once_in_the_same_order() {
        // upstream cuda_prompt_cuts.zig:24's test
        let starts = [128u32, 700, 1500, 3300, 4990];
        let len = 5000;
        let mut cut_sum: u64 = 0;
        let mut rows: usize = 0;
        let mut at: usize = 0;
        while at < len {
            let e = end(at, len, 4096, &starts);
            for row in at..e {
                cut_sum = cut_sum.wrapping_mul(31).wrapping_add(row as u64);
                rows += 1;
            }
            at = e;
        }
        let mut plain_sum: u64 = 0;
        for row in 0..len {
            plain_sum = plain_sum.wrapping_mul(31).wrapping_add(row as u64);
        }
        assert_eq!(plain_sum, cut_sum);
        assert_eq!(len, rows);
    }
}
