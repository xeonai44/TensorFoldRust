//! Stepped prompt chunks: a chunk a call cut at planned starts and kept marks,
//! and the tap-hold window rule.
//!
//! Port of the pure parts of `zig/src/families/lfm2_moe/prefill_steps.zig`
//! (`chunkEnd`, `Held`, `holds`) and the host-golden assertions of
//! `prefill_steps_test.zig` for chunk cuts. The lane `Stream` stepping and
//! drafter absorb integration need the lanes engine fake and are not part of
//! this slice.

/// A chunk from `at`: `rows` at most, cut at the next planned chunk start and
/// the next kept mark (main's loop body).
///
/// Upstream: `prefill_steps.zig:9  pub fn chunkEnd`.
#[must_use]
pub fn chunk_end(len: usize, at: usize, rows: usize, chunks: &[u32], marks: &[u32]) -> usize {
    let mut end = len.min(at + rows);
    for &boundary in chunks {
        let boundary = boundary as usize;
        if boundary > at {
            end = end.min(boundary);
            break;
        }
    }
    // main carried `mark` across chunks; it only skips marks at or before `at`,
    // so a fresh scan stops there too
    let mut mark = 0usize;
    while mark < marks.len() && marks[mark] as usize <= at {
        mark += 1;
    }
    if mark < marks.len() {
        end = end.min(marks[mark] as usize);
    }
    end
}

/// A stream's pass in progress: its next chunk's first row, and a mark kept once
/// its drafter has absorbed the chunk.
///
/// Upstream: `prefill_steps.zig:27  pub const Fill`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Fill {
    pub at: usize,
    pub mark: Option<u32>,
}

/// The cuts of main's whole loop, copied as they were, `mark` carried.
/// (Port-added pure companion used by the upstream golden test.)
#[must_use]
pub fn main_cuts(
    total: usize,
    from: usize,
    rows: usize,
    planned: &[u32],
    kept_marks: &[u32],
) -> Vec<[usize; 2]> {
    let mut out = Vec::new();
    let mut at = from;
    let mut mark = 0usize;
    while at < total {
        let mut end = total.min(at + rows);
        for &boundary in planned {
            let boundary = boundary as usize;
            if boundary > at {
                end = end.min(boundary);
                break;
            }
        }
        while mark < kept_marks.len() && kept_marks[mark] as usize <= at {
            mark += 1;
        }
        if mark < kept_marks.len() {
            end = end.min(kept_marks[mark] as usize);
        }
        out.push([at, end]);
        at = end;
    }
    out
}

/// Rows a tap holds: `rows` from `start`, written at forward `gen` (the
/// scratch's rows until the next forward).
///
/// Upstream: `prefill_steps.zig:52  pub const Held`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Held {
    pub start: u64,
    pub rows: usize,
    /// Upstream's `gen`: the forward generation.
    pub generation: u64,
}

/// Whether `h` holds `[start, start + count)` and no forward has rewritten the
/// scratch since (its gen is `now`).
///
/// Upstream: `prefill_steps.zig:57  pub fn holds`.
#[must_use]
pub fn holds(h: Held, now: u64, start: u64, count: u32) -> bool {
    h.generation == now
        && count > 0
        && start >= h.start
        && start + u64::from(count) <= h.start + h.rows as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `prefill_steps_test.zig:53  test "LFM2-MoE Metal steps: one call runs one chunk at today's cut, and the calls' chunks are the whole loop's"`
    /// (the pure cut half: main's cuts equal repeated `chunkEnd` steps, cold and resumed).
    #[test]
    fn lfm2_moe_metal_steps_one_call_runs_one_chunk_at_todays_cut_and_the_calls_chunks_are_the_whole_loops()
    {
        let len = 29;
        let cap = 8;
        let chunks = [3u32, 20];
        let marks = [11u32];
        let want = main_cuts(len, 0, cap, &chunks, &marks);
        assert_eq!(
            want,
            vec![[0, 3], [3, 11], [11, 19], [19, 20], [20, 28], [28, 29]]
        );
        let mut at = 0;
        let mut got = Vec::new();
        let mut fill = Fill::default();
        while at < len {
            let end = chunk_end(len, at, cap, &chunks, &marks);
            got.push([at, end]);
            at = end;
            fill.at = end;
            if fill.at == 11 {
                fill.mark = Some(11);
            }
        }
        assert_eq!(got, want);
        // a pass resumed from a kept state at 11 cuts as main's loop does from there
        let resumed = main_cuts(len, 11, cap, &chunks, &marks);
        assert_eq!(resumed, vec![[11, 19], [19, 20], [20, 28], [28, 29]]);
        let mut at = 11;
        let mut got = Vec::new();
        while at < len {
            let end = chunk_end(len, at, cap, &chunks, &marks);
            got.push([at, end]);
            at = end;
        }
        assert_eq!(got, resumed);
    }

    /// Upstream: `prefill_steps_test.zig:290  test "LFM2-MoE Metal steps: a drafter absorbs every chunk's tapped rows, and a mark keeps after its chunk's absorb"`
    /// (the pure chunk cuts with a mark at 8 on a 12-token prompt).
    #[test]
    fn port_added_chunk_cuts_with_a_kept_mark_at_eight() {
        let marks = [8u32];
        let mut at = 0;
        let mut got = Vec::new();
        while at < 12 {
            let end = chunk_end(12, at, 4, &[], &marks);
            got.push([at, end]);
            at = end;
        }
        assert_eq!(got, vec![[0, 4], [4, 8], [8, 12]]);
    }

    /// Port-added: the tap-held window checks generation and range.
    #[test]
    fn port_added_tap_holds_are_contiguous_and_generation_checked() {
        let h = Held {
            start: 8,
            rows: 4,
            generation: 7,
        };
        assert!(holds(h, 7, 8, 4));
        assert!(holds(h, 7, 10, 2));
        assert!(!holds(h, 8, 8, 4)); // stale scratch
        assert!(!holds(h, 7, 8, 0)); // no rows
        assert!(!holds(h, 7, 11, 2)); // past the window
        assert!(!holds(h, 7, 7, 2)); // before the window
    }
}
