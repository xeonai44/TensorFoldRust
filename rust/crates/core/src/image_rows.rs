//! Image placeholder rows of a prompt: which rows of a pass's image
//! buffer each prompt row takes.
//!
//! Port of `zig/src/core/image_rows.zig` (41 lines).

/// An image's placeholder rows [at, at + n) of the prompt take buffer rows
/// [row, row + n); `image` is its index (upstream image_rows.zig:5 Span).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Span {
    pub at: u32,
    pub n: u32,
    pub row: u32,
    pub image: u32,
}

/// What a span gives prompt rows [lo, hi): `n` rows from prompt row `at`
/// on, taken from buffer row `row` on (upstream image_rows.zig:8 Cut).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cut {
    pub at: usize,
    pub row: usize,
    pub n: usize,
}

/// The part of `sp` prompt rows [lo, hi) cross, or None for none
/// (upstream image_rows.zig:11 cut; the offset is taken first so a span
/// near 2^32 cannot wrap).
pub fn cut(sp: Span, lo: usize, hi: usize) -> Option<Cut> {
    let from = lo.max(sp.at as usize);
    let to = hi.min(sp.at as usize + sp.n as usize);
    if from < to {
        Some(Cut {
            at: from,
            row: sp.row as usize + (from - sp.at as usize),
            n: to - from,
        })
    } else {
        None
    }
}

/// Rows the spans hold in all (upstream image_rows.zig:18 total).
pub fn total(spans: &[Span]) -> u32 {
    spans.iter().map(|s| s.n).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cut_near_the_top_of_the_u32_range_takes_its_offset_before_adding_the_buffer_row() {
        // upstream image_rows.zig:20's test
        let sp = Span { at: 0xffffff00, n: 128, row: 256, image: 0 };
        assert_eq!(cut(sp, 0xffffff00, 0xffffff40), Some(Cut { at: 0xffffff00, row: 256, n: 0x40 }));
        assert_eq!(cut(sp, 0xffffff40, 0xffffffff), Some(Cut { at: 0xffffff40, row: 320, n: 0x40 }));
        assert_eq!(cut(sp, 0xffffff80, 0xffffffff), None);
        let top = Span { at: 0xffffff80, n: 0x100, row: 0xffffff00, image: 0 }; // ends past 2^32 on both sides
        assert_eq!(cut(top, 0xffffffc0, 0x100000000), Some(Cut { at: 0xffffffc0, row: 0xffffff40, n: 0x40 }));
    }

    #[test]
    fn a_chunk_takes_the_rows_it_crosses_a_span_cut_at_both_ends_and_none_past_it() {
        // upstream image_rows.zig:30's test
        let first = Span { at: 5, n: 256, row: 0, image: 0 };
        let second = Span { at: 300, n: 300, row: 256, image: 1 };
        assert_eq!(cut(first, 200, 400), Some(Cut { at: 200, row: 195, n: 61 }));
        assert_eq!(cut(second, 200, 400), Some(Cut { at: 300, row: 256, n: 100 }));
        assert_eq!(cut(first, 0, 1000), Some(Cut { at: 5, row: 0, n: 256 }));
        assert!(cut(first, 261, 300).is_none() && cut(second, 600, 700).is_none());
        assert_eq!(total(&[first, second]), 556);
    }
}
