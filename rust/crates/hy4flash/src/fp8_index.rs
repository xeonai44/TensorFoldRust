//! Compressed-indexer host geometry, scratch sizing and selection arithmetic.
//!
//! Port of the host pure half of
//! `zig/src/families/hy4_flash/fp8/index.zig` (597 lines). Kernel loading,
//! device caches and every launch (`ropeTable`, `poolWith`, `poolEx`, `pool`,
//! `qMrope`, `score`, `select`, `preproject`, `run`, `runTail`) are CUDA gaps.

use crate::fp8_index_weights::{DIM, GROUPS, HEADS, RATIO, ROPE, ROPE_PAIRS};

/// Upstream: `index.zig:12  pub const heads`.
pub const HEADS_: usize = HEADS;
/// Upstream: `index.zig:13  pub const dim`.
pub const DIM_: usize = DIM;
/// Upstream: `index.zig:14  pub const ratio`.
pub const RATIO_: usize = RATIO;
/// Upstream: `index.zig:15  pub const groups`.
pub const GROUPS_: usize = GROUPS;
/// Upstream: `index.zig:16  pub const rope`.
pub const ROPE_: usize = ROPE;
/// Upstream: `index.zig:17  pub const rope_pairs`.
pub const ROPE_PAIRS_: usize = ROPE_PAIRS;
/// Upstream: `index.zig:18  pub const tokens_per_row`.
pub const TOKENS_PER_ROW: usize = GROUPS * RATIO;
/// Upstream: `index.zig:19  pub const small_max_jobs`.
pub const SMALL_MAX_JOBS: usize = 48;
/// Upstream: `index.zig:20  pub const select_cap`.
pub const SELECT_CAP: usize = 4096;
/// Upstream: `index.zig:21  pub const select_scan_span`.
pub const SELECT_SCAN_SPAN: usize = 2048;
/// Upstream: `index.zig:23  pub const score_tile`.
pub const SCORE_TILE: usize = 512;
/// Upstream: `index.zig:24  pub const tail_ring_rows`.
pub const TAIL_RING_ROWS: usize = 32;
/// Upstream: `index.zig:25  pub const pool_1cta_smem`.
pub const POOL_1CTA_SMEM: u32 = ((16 * 4 * DIM + 2 * 64 * 32) * 4) as u32;
/// Upstream: `index.zig:26  pub const pool_persist_smem`.
pub const POOL_PERSIST_SMEM: u32 = ((64 * DIM + 2 * 128 * 16 + 2 * 32) * 4) as u32;

/// The module's host-reachable refusals (upstream's error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    IndexCacheShape,
    IndexCacheOverflow,
    ScratchShape,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::IndexCacheShape => "IndexCacheShape",
            Error::IndexCacheOverflow => "IndexCacheOverflow",
            Error::ScratchShape => "ScratchShape",
        })
    }
}

impl std::error::Error for Error {}

/// Validates a persistent indexer cache capacity: nonzero and a whole number
/// of 4-token groups (`index.zig:120-121  Cache.init`).
///
/// # Errors
/// [`Error::IndexCacheShape`].
pub fn check_cache_cap(cap: usize) -> Result<(), Error> {
    if cap == 0 || cap % RATIO != 0 {
        return Err(Error::IndexCacheShape);
    }
    Ok(())
}

/// Checks an `ensureRope` request against the cache capacity (`index.zig:141`).
///
/// # Errors
/// [`Error::IndexCacheOverflow`] past `cap`.
pub fn check_rope_end(end: usize, cap: usize) -> Result<(), Error> {
    if end > cap {
        return Err(Error::IndexCacheOverflow);
    }
    Ok(())
}

/// The [7] scratch sub-buffer sizes `Scratch.init` allocates for `rows` rows
/// and `cap` tokens, with alignment padding left to the device allocator
/// (`index.zig:168-178`).
///
/// # Errors
/// [`Error::ScratchShape`] for zero rows or capacity, or a capacity not a
/// multiple of 4.
pub fn scratch_sizes(rows: usize, cap: usize) -> Result<[usize; 7], Error> {
    if rows == 0 || cap == 0 || cap % RATIO != 0 {
        return Err(Error::ScratchShape);
    }
    let score_rows = rows.min(SCORE_TILE);
    let max_groups = cap / RATIO;
    let sc_stride = max_groups.div_ceil(4) * 4;
    let words = max_groups.div_ceil(32);
    Ok([
        rows * DIM * 2,
        (rows + RATIO) * DIM * 2,
        rows * HEADS * DIM * 2,
        score_rows * HEADS * DIM * 2,
        rows * HEADS * 4,
        score_rows * sc_stride * 4,
        (score_rows * 2 * words * 4).max(16),
    ])
}

/// Newly completed 4-token groups for rows at `[first, first + rows)`: exact
/// partition `[first/4 .. (first+rows)/4)`.
///
/// Upstream: `index.zig:231  pub fn completedGroups`.
#[must_use]
pub fn completed_groups(first: usize, rows: usize) -> (usize, usize) {
    let lo = first / RATIO;
    let hi = (first + rows) / RATIO;
    (lo, hi - lo)
}

/// Selected row slice `[from, from + count)` starting at `list_from` (default
/// `pos >= recall_from`).
///
/// Upstream: `index.zig:238  pub fn selectRange`.
#[must_use]
pub fn select_range(
    first: usize,
    rows: usize,
    list_from: Option<usize>,
    recall_from: usize,
) -> (usize, usize) {
    let start = if let Some(lf) = list_from {
        lf.min(rows)
    } else if first + rows > recall_from {
        recall_from.saturating_sub(first)
    } else {
        rows
    };
    (start, rows - start)
}

/// Upstream: `index.zig:246  pub fn scoreSplit`.
#[must_use]
pub fn score_split(nb: usize, span_own: usize, sms: usize, occ_pre: usize) -> u32 {
    let ns = span_own.div_ceil(16).max(1);
    if nb == 1 {
        return (ns.min(288usize.min(ns / 8).max(48)).max(1)) as u32;
    }
    ((4 * sms * occ_pre).div_ceil(nb).min((ns / 4).max(1)).max(1)) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `index.zig:562` "Scratch sub-tile sizes stay in usize (avoid
    /// Zig 0.17 @min narrowing)".
    #[test]
    fn scratch_sub_tile_sizes_stay_in_usize() {
        let rows: usize = 4096;
        let score_rows: usize = rows.min(SCORE_TILE);
        let cap: usize = 524_288;
        let max_groups = cap / RATIO;
        let words = max_groups.div_ceil(32);
        assert_eq!(score_rows * HEADS * DIM * 2, 2_097_152);
        assert_eq!((score_rows * 2 * words * 4).max(16), 16_777_216);
        let sizes = scratch_sizes(rows, cap).expect("sizes");
        assert_eq!(sizes[3], 2_097_152);
        assert_eq!(sizes[6], 16_777_216);
        assert_eq!(scratch_sizes(0, 4), Err(Error::ScratchShape));
        assert_eq!(scratch_sizes(4, 6), Err(Error::ScratchShape));
        assert_eq!(check_cache_cap(0), Err(Error::IndexCacheShape));
        assert_eq!(check_cache_cap(6), Err(Error::IndexCacheShape));
        assert_eq!(check_cache_cap(8), Ok(()));
        assert_eq!(check_rope_end(9, 8), Err(Error::IndexCacheOverflow));
        assert_eq!(check_rope_end(8, 8), Ok(()));
    }

    /// Mirrors `index.zig:572` "completedGroups partitions any chunk and decode
    /// cut across 4-token boundaries".
    #[test]
    fn completed_groups_partitions_any_chunk_and_decode_cut_across_4_token_boundaries() {
        assert_eq!(completed_groups(0, 3), (0, 0));
        assert_eq!(completed_groups(0, 4), (0, 1));
        assert_eq!(completed_groups(0, 2051), (0, 512));
        assert_eq!(completed_groups(2051, 506), (512, 127));
        assert_eq!(completed_groups(2557, 1), (639, 0));
        assert_eq!(completed_groups(2558, 1), (639, 0));
        assert_eq!(completed_groups(2559, 1), (639, 1));
        assert_eq!(completed_groups(0, 2560), (0, 640));
    }

    /// Mirrors `index.zig:583` "selectRange selects only positions at or past
    /// recall_from across cuts".
    #[test]
    fn select_range_selects_only_positions_at_or_past_recall_from_across_cuts() {
        assert_eq!(select_range(0, 2048, None, 2048), (2048, 0));
        assert_eq!(select_range(0, 2051, None, 2048), (2048, 3));
        assert_eq!(select_range(2051, 506, None, 2048), (0, 506));
        assert_eq!(select_range(2559, 1, None, 2048), (0, 1));
        assert_eq!(select_range(0, 2560, Some(2048), 2048), (2048, 512));
    }

    /// Adapted from `index.zig:591` "every index launcher compiles on a host
    /// without kernels": only the host declarations exist in the port, so
    /// this pins them and the pure `scoreSplit` choices.
    #[test]
    fn index_host_declarations_and_score_split() {
        assert_eq!(TOKENS_PER_ROW, 2048);
        assert_eq!(POOL_1CTA_SMEM, 49_152);
        assert_eq!(POOL_PERSIST_SMEM, 49_408);
        assert_eq!(SMALL_MAX_JOBS, 48);
        assert_eq!(SELECT_CAP, 4096);
        assert_eq!(SELECT_SCAN_SPAN, 2048);
        assert_eq!(TAIL_RING_ROWS, 32);
        assert_eq!(ROPE_PAIRS_, 32);
        // nb == 1 caps the split at 288 and never goes under 1
        assert_eq!(score_split(1, 0, 132, 4), 1);
        assert_eq!(score_split(1, 4096, 132, 4), 48);
        assert_eq!(score_split(1, 64, 132, 4), 4);
        assert_eq!(score_split(1, 40_000, 132, 4), 288);
        // nb > 1: ceil(4*sms*occ/nb) clamped to [1, ns/4]
        assert_eq!(score_split(4, 4096, 132, 4), 64);
        assert_eq!(score_split(1024, 4096, 132, 4), 3);
        assert_eq!(score_split(8, 16, 4, 1), 1);
    }
}
