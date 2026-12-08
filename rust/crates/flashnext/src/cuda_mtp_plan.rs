//! The batched MTP head's plan: the rows a pass takes and the lanes' groups,
//! from the admitted capacity.
//!
//! Port of `zig/src/families/flashnext/cuda_mtp_plan.zig` (61 lines).

/// The head's rows a pass takes at most (the MTP's own rows).
pub const PIECE_ROWS: usize = 256;

/// Prompt-only rows a piece takes under the lean flag; proposal paths keep
/// `PIECE_ROWS`.
pub const PREFILL_PIECE_ROWS: usize = 3072;

/// The batched head's requests (upstream cuda_mtp_plan.zig:10 Plan).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    /// The pass's rows to reserve: the admitted capacity bounds them, so
    /// the head never grows the shared scratch.
    pub pass_rows: usize,
    /// The score rows to reserve: the piece, as the single-stream head
    /// prices them.
    pub score_rows: usize,
    /// The rows a pass takes: the capacity's half, as the single-stream
    /// head takes them.
    pub piece: usize,
}

/// Two scratch rows per token, bounded at the head's piece (upstream
/// cuda_mtp_plan.zig:22 reserveRows).
pub fn reserve_rows(total: usize) -> usize {
    let rows = total.min(PIECE_ROWS);
    (2 * rows).max(32)
}

/// Two scratch rows per prompt-only token, bounded at the wider opt-in
/// piece (upstream cuda_mtp_plan.zig:28 reservePrefillRows).
pub fn reserve_prefill_rows(total: usize) -> usize {
    let rows = total.min(PREFILL_PIECE_ROWS);
    (2 * rows).max(32)
}

/// A lean piece's two four-stream slices fit `partRows(cap)` without growing
/// scratch (upstream cuda_mtp_plan.zig:34 prefillPiece).
pub fn prefill_piece(cap: usize) -> usize {
    PREFILL_PIECE_ROWS.min(cap / 4).max(1)
}

/// The head's plan from the admitted capacity and the rows to draft
/// (upstream cuda_mtp_plan.zig:39 plan).
pub fn plan(admitted: usize, total: usize) -> Plan {
    // the pass's rows as they stand: the head asks for at least 32, as the
    // single-stream head does
    let cap = admitted.max(32);
    let want = reserve_rows(total);
    Plan {
        pass_rows: want.min(cap),
        score_rows: PIECE_ROWS.min(cap / 2).max(1),
        piece: PIECE_ROWS.min(cap / 2).max(1),
    }
}

/// The lanes' groups: each group's rows fit the piece, the first lane
/// always in (upstream cuda_mtp_plan.zig:51 groups). Returns the group
/// count, writing each group's lane span into `out`.
pub fn groups(lanes: &[usize], piece: usize, out: &mut [usize]) -> usize {
    let mut n: usize = 0;
    let mut at: usize = 0;
    while at < lanes.len() {
        let mut g: usize = 0;
        let mut rows: usize = 0;
        while at + g < lanes.len() && (g == 0 || rows + lanes[at + g] <= piece) {
            rows += lanes[at + g];
            g += 1;
        }
        out[n] = g;
        n += 1;
        at += g;
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_plan_bounds_the_pass_at_the_capacity_and_groups_the_lanes() {
        // upstream carries no test in the file; the walk pins the arithmetic
        assert_eq!(reserve_rows(1), 32); // the floor
        assert_eq!(reserve_rows(4), 32);
        assert_eq!(reserve_rows(300), 512); // bounded at the piece
        assert_eq!(reserve_prefill_rows(4096), 2 * 3072);
        assert_eq!(prefill_piece(4 * 3072), 3072);
        assert_eq!(prefill_piece(4), 1);
        let p = plan(128, 300);
        assert_eq!(p.pass_rows, 128);
        assert_eq!(p.piece, 64);
        // groups: first lane always, the rest while they fit
        let mut out = [0usize; 4];
        let n = groups(&[100, 20, 20, 200], 64, &mut out);
        assert_eq!(&out[..n], &[1, 2, 1]);
        let n = groups(&[], 64, &mut out);
        assert_eq!(n, 0);
    }
}
