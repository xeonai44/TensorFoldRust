//! A reduce-scatter by rows in rank order: an all-gather plus a rank-order
//! sum's bits (not ncclReduceScatter's order).
//!
//! Host-only port of the pure planning slice of `zig/src/cuda/rank_scatter.zig`
//! (`share` `:13`, `scratchBytes` `:21` and its inline walk `:112`). The
//! device `RankScatter` module load, `tf_rank_sum` launch and send/recv group
//! stay CUDA driver/kernel gaps; only the row split and scratch size are
//! host-safe.

/// Rank `rank`'s rows `[lo, hi)`: whole rows, the first `rows % world` ranks
/// one more (canon.partition's equal cut).
///
/// Upstream: `share` (`rank_scatter.zig:13`).
#[must_use]
pub fn share(rows: usize, world: usize, rank: usize) -> [usize; 2] {
    let base = rows / world;
    let extra = rows % world;
    let lo = rank * base + rank.min(extra);
    [lo, lo + base + usize::from(rank < extra)]
}

/// Bytes of the receive buffer `run` needs: a slot of the largest share for
/// every rank.
///
/// Upstream: `scratchBytes` (`rank_scatter.zig:21`).
#[must_use]
pub fn scratch_bytes(rows: usize, world: usize, width: usize) -> usize {
    // Upstream: `world * ((rows + world - 1) / world) * width * 4`; `div_ceil`
    // is the same ceiling without the intermediate sum overflowing.
    world * rows.div_ceil(world) * width * 4
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `rank_scatter.zig:112`: shares cover the rows in rank order,
    /// whole rows, the first `rows % world` ranks one more.
    #[test]
    fn shares_cover_the_rows_in_rank_order_whole_rows_the_first_rows_mod_world_ranks_one_more() {
        for rows in [0usize, 1, 4, 64, 2047, 2048] {
            for world in 1..6 {
                let mut at = 0usize;
                for r in 0..world {
                    let s = share(rows, world, r);
                    assert_eq!(at, s[0]);
                    assert_eq!(rows / world + usize::from(r < rows % world), s[1] - s[0]);
                    at = s[1];
                }
                assert_eq!(rows, at);
            }
        }
        assert_eq!([0, 683], share(2048, 3, 0));
        assert_eq!([1366, 2048], share(2048, 3, 2));
        assert_eq!([683, 1365], share(2047, 3, 1));
        assert_eq!(3 * 683 * 4096 * 4, scratch_bytes(2048, 3, 4096));
    }
}
