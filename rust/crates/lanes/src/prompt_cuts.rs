//! Where a prompt pass cuts its chunks, for the prompt cache's resumes and
//! marks.
//!
//! Port of `zig/src/core/prompt_cuts.zig` (22 lines).

use crate::cache_modes::Span;

/// The chunk start at or before `at` (0 when none)
/// (prompt_cuts.zig:5).
#[must_use]
pub fn floor_start(starts: &[u32], at: u32) -> u32 {
    let mut best: u32 = 0;
    for p in starts {
        if *p <= at && *p > best {
            best = *p;
        }
    }
    best
}

/// The last chunk end at or before `at` of a pass from `from`: whole chunks
/// from its last start, span edge or `from` (prompt_cuts.zig:11).
#[must_use]
pub fn chunk_end(step: u32, from: u32, at: u32, len: usize, starts: &[u32], spans: &[Span]) -> u32 {
    // the prompt's end ends a chunk; the caller drops marks at or before
    // `from`
    if at <= from || at as usize >= len {
        return at;
    }
    let mut cut = from;
    for c in starts {
        cut = if *c > cut && *c <= at { *c } else { cut };
    }
    for span in spans {
        for c in span {
            cut = if *c > cut && *c <= at { *c } else { cut };
        }
    }
    cut + (at - cut) / step * step
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk; this one pins the floor and the whole-chunk cut.
    #[test]
    fn the_floor_and_the_chunk_end() {
        assert_eq!(floor_start(&[0, 64, 128], 100), 64);
        assert_eq!(floor_start(&[], 100), 0);
        assert_eq!(floor_start(&[200], 100), 0);
        let spans = [[96u32, 112u32]];
        // a start and a span edge before `at`, the last edge winning
        assert_eq!(chunk_end(32, 0, 100, 1000, &[64], &spans), 96);
        // the span edge is past `at`: the start alone
        assert_eq!(chunk_end(32, 0, 95, 1000, &[64], &spans), 64);
        // both edges before `at`: the latest, then whole steps
        assert_eq!(chunk_end(32, 0, 130, 1000, &[64], &spans), 112);
        // at or before the pass start, or at the prompt's end: unchanged
        assert_eq!(chunk_end(32, 10, 5, 1000, &[], &[]), 5);
        assert_eq!(chunk_end(32, 0, 1000, 1000, &[], &[]), 1000);
    }
}
