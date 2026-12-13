//! topk_rows.cu for every CUDA family: each row's k best scores, ties to
//! the lower index, their indices ascending.
//!
//! Port of `zig/src/cuda/topk_rows.zig` (71 lines) — the host half: the
//! launch-shape rule and the index checks. The `TopkRows` device struct
//! (module load, the two kernel forms, the launch) rides the CUDA device
//! tranche.

/// The 1,024-thread form serves at most one wave of rows.
pub const WIDE_ROWS: usize = 48;
/// ... over this many scores or more.
pub const WIDE_SCORES: usize = 4096;

/// rows of scores `ld` apart; row r takes its first counts`[r]` (all `ld`
/// when counts is 0); k picks a row at most (upstream topk_rows.zig:16
/// Shape).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Shape {
    pub rows: usize,
    pub ld: usize,
    pub k: usize,
}

/// Whether the 1,024-thread form launches (GLM's select rule)
/// (upstream topk_rows.zig:10 wide).
pub fn wide(sh: Shape) -> bool {
    sh.rows <= WIDE_ROWS && sh.ld >= WIDE_SCORES
}

/// The kernel indexes in i32, k with room for a block's stride past it
/// (1,024 threads) (upstream topk_rows.zig:23 check).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TopkShape;

/// Refuse a shape the kernel cannot index.
pub fn check(sh: Shape) -> Result<(), TopkShape> {
    if sh.k == 0 || sh.k > i32::MAX as usize - 1024 || sh.ld > i32::MAX as usize || sh.rows > i32::MAX as usize {
        return Err(TopkShape);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn check_refuses_no_picks_and_sizes_past_i32() {
        // upstream topk_rows.zig:61's test
        assert_eq!(check(Shape { rows: 2048, ld: 16384, k: 2048 }), Ok(()));
        assert_eq!(check(Shape { rows: 1, ld: 16, k: 0 }), Err(TopkShape));
        assert_eq!(
            check(Shape { rows: 1, ld: i32::MAX as usize + 1, k: 4 }),
            Err(TopkShape)
        );
        // padding
        assert_eq!(check(Shape { rows: 1, ld: 16, k: i32::MAX as usize }), Err(TopkShape));
        // the wide form: one wave of rows over many scores
        assert!(wide(Shape { rows: 48, ld: 4096, k: 8 }));
        assert!(!wide(Shape { rows: 49, ld: 4096, k: 8 }));
        assert!(!wide(Shape { rows: 48, ld: 4095, k: 8 }));
    }
}
