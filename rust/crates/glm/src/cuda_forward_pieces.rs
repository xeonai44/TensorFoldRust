//! Host part of `zig/src/families/glm/cuda_forward_pieces.zig` (223 lines):
//! the prompt piece grid (`row_step` `:13`, `max_pieces` `:14`, `ranges` `:17`)
//! and the host split predicate (`cuda_forward.zig:345  splits`).
//!
//! The device half — `Pieces` streams/events (`:30`), `exchangePieces`,
//! `gluePieces`, `tapPieces`, `shareTaps`, `partials` and `shareGlued` — is
//! CUDA/NCCL runtime and remains an unported gap.

/// Piece boundaries on the BF16 prompt matmul's 128-row blocks.
///
/// Upstream: `cuda_forward_pieces.zig:13  pub const row_step = 128`.
pub const ROW_STEP: usize = 128;

/// The most pieces one prompt chunk is cut into.
///
/// Upstream: `cuda_forward_pieces.zig:14  pub const max_pieces = 16`.
pub const MAX_PIECES: usize = 16;

/// `[lo, hi)` row pieces of a chunk of `rows`, about equal on [`ROW_STEP`]
/// boundaries (fewer when short), written into `out`; returns the piece count.
///
/// Upstream: `cuda_forward_pieces.zig:17  pub fn ranges`.
///
/// Labelled adaptations: a zero or over-`MAX_PIECES` `pieces` returns 0 instead
/// of dividing by zero or indexing past `out` (upstream relies on `Pieces.init`
/// refusing such counts), and the end is formed with a saturating add so an
/// extreme `rows` cannot panic; valid inputs give the upstream cuts.
#[must_use]
pub fn ranges(rows: usize, pieces: usize, out: &mut [[usize; 2]; MAX_PIECES]) -> usize {
    if pieces == 0 || pieces > MAX_PIECES {
        return 0;
    }
    let per = rows.div_ceil(pieces);
    let size = per.div_ceil(ROW_STEP) * ROW_STEP;
    let mut n: usize = 0;
    let mut lo: usize = 0;
    while lo < rows {
        out[n] = [lo, rows.min(lo.saturating_add(size))];
        n += 1;
        lo = lo.saturating_add(size);
    }
    n
}

/// Whether piece `[lo, lo + rows)` splits (`TF_GLM_PREFILL_REDUCE=split`): at
/// least one row for every rank.
///
/// Upstream: `cuda_forward.zig:345  pub fn splits`.
#[must_use]
pub fn splits(split: bool, rows: usize, world: usize) -> bool {
    split && rows >= world
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: upstream `cuda_forward_pieces.zig` carries no inline test;
    /// pins the piece grid used by `Forward.kernels` (`cuda_forward.zig:443`)
    /// and `pairBody` (`cuda_forward_pair.zig:28`).
    #[test]
    fn ranges_cuts_rows_on_row_step_boundaries_and_tiles_the_chunk() {
        let mut out = [[0usize; 2]; MAX_PIECES];

        // no rows: no pieces
        assert_eq!(0, ranges(0, 3, &mut out));

        // short chunks stay one piece, rounded up to the next row step
        assert_eq!(1, ranges(1, 3, &mut out));
        assert_eq!(out[0], [0, 1]);
        assert_eq!(1, ranges(127, 3, &mut out));
        assert_eq!(out[0], [0, 127]);
        assert_eq!(1, ranges(128, 1, &mut out));
        assert_eq!(out[0], [0, 128]);
        assert_eq!(1, ranges(129, 1, &mut out));
        assert_eq!(out[0], [0, 129]);
        assert_eq!(1, ranges(2049, 1, &mut out));
        assert_eq!(out[0], [0, 2049]);

        // exact steps: 256 rows over 2 pieces is 128 each; 2048 over 16 is 128 each
        assert_eq!(2, ranges(256, 2, &mut out));
        assert_eq!(&out[..2], &[[0, 128], [128, 256]]);
        assert_eq!(MAX_PIECES, ranges(2048, MAX_PIECES, &mut out));
        for (i, piece) in out.iter().enumerate() {
            assert_eq!(*piece, [i * 128, (i + 1) * 128]);
        }

        // a remainder below the step joins the final shorter piece; 3000 over 8 gives 384s then 312
        assert_eq!(8, ranges(3000, 8, &mut out));
        for (i, piece) in out[..8].iter().enumerate() {
            assert_eq!(piece[0], i * 384);
            assert_eq!(piece[1], if i == 7 { 3000 } else { (i + 1) * 384 });
        }
        // pieces tile [0, rows) without gaps or overlap
        let mut at = 0;
        for piece in out[..8].iter() {
            assert_eq!(piece[0], at);
            assert!(piece[1] > piece[0]);
            at = piece[1];
        }
        assert_eq!(3000, at);

        // 4096 over 3: per 1366 -> 11 * 128 = 1408
        assert_eq!(3, ranges(4096, 3, &mut out));
        assert_eq!(&out[..3], &[[0, 1408], [1408, 2816], [2816, 4096]]);
    }

    /// Port-added: the safe refusals guard invalid counts instead of trapping.
    #[test]
    fn ranges_refuses_zero_and_too_many_pieces_without_trapping() {
        let mut out = [[7usize; 2]; MAX_PIECES];
        assert_eq!(0, ranges(100, 0, &mut out));
        assert_eq!(0, ranges(100, MAX_PIECES + 1, &mut out));
        assert_eq!(out, [[7usize; 2]; MAX_PIECES]);
    }

    /// Port-added: `Forward.splits` needs the split flag and one row per rank.
    #[test]
    fn splits_requires_the_flag_and_a_row_for_every_rank() {
        assert!(!splits(false, 4, 4));
        assert!(!splits(true, 3, 4));
        assert!(splits(true, 4, 4));
        assert!(splits(true, 5, 4));
        assert!(splits(true, 0, 0));
    }
}
