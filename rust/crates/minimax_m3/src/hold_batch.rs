//! A MiniMax-M3 drafter's hold as one pass over several streams' blocks:
//! each block stacked at its row offset.
//!
//! Port of `zig/src/families/minimax_m3/hold_batch.zig` (60 lines).

/// Blocks a pass takes: the default 8 streams' 64 rows, one 64-row tile of the
/// tensor product; more take more passes.
pub const MAX_BLOCKS: usize = 8;

/// Items the next pass takes of `left`.
///
/// Upstream: `hold_batch.zig:8  pub fn take`.
pub fn take(left: usize) -> usize {
    left.min(MAX_BLOCKS)
}

/// The first row of the pass's block `slot`: per-row work runs over every
/// block at once, the rest at this offset.
///
/// Upstream: `hold_batch.zig:13  pub fn row`.
pub fn row(slot: usize, block: usize) -> usize {
    slot * block
}

/// Each block's ids: its pending token, then `fill` (the mask or noise token)
/// through its block's rows.
///
/// Upstream: `hold_batch.zig:18  pub fn fillIds`.
pub fn fill_ids(ids: &mut [u32], pendings: &[u32], block: usize, fill: u32) {
    for (s, &p) in pendings.iter().enumerate() {
        let at = row(s, block);
        ids[at] = p;
        ids[at + 1..][..block - 1].fill(fill);
    }
}

/// A block's sequence slot: 16 words each, its pending token first, the drafts
/// after (the walk's or the steps' output).
///
/// Upstream: `hold_batch.zig:27  pub fn seqAt`.
pub fn seq_at(slot: usize) -> usize {
    slot * 16
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors hold_batch.zig:31: two streams' ids are the two single holds'
    /// ids, block after block.
    #[test]
    fn two_streams_ids_are_the_two_single_holds() {
        let mut two = [0u32; 2 * 8];
        fill_ids(&mut two, &[11, 22], 8, 7);
        let mut a = [0u32; 8];
        let mut b = [0u32; 8];
        fill_ids(&mut a, &[11], 8, 7);
        fill_ids(&mut b, &[22], 8, 7);
        assert_eq!(a, two[0..8]);
        assert_eq!(b, two[8..16]);
        // a shorter DSpark block stacks the same way
        let mut three = [0u32; 3 * 5];
        fill_ids(&mut three, &[1, 2, 3], 5, 9);
        assert_eq!(three, [1, 9, 9, 9, 9, 2, 9, 9, 9, 9, 3, 9, 9, 9, 9]);
    }

    /// Mirrors hold_batch.zig:46: blocks and sequences never overlap, and
    /// passes take eight streams at a time.
    #[test]
    fn blocks_and_sequences_never_overlap() {
        for s in 0..MAX_BLOCKS - 1 {
            assert_eq!(row(s, 8) + 8, row(s + 1, 8));
            assert_eq!(seq_at(s) + 16, seq_at(s + 1));
        }
        assert_eq!(row(MAX_BLOCKS, 8), 64);
        let mut left: usize = 17;
        let mut passes = [0usize; 3];
        let mut n: usize = 0;
        while left > 0 {
            passes[n] = take(left);
            left -= passes[n];
            n += 1;
        }
        assert_eq!(passes[..n], [8, 8, 1]);
    }
}
