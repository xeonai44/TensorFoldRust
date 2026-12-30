//! The engine's separate CUDA scratch allocation: mixer and dense MLP rows share
//! one region.
//!
//! Port of the bounded host logic of `zig/src/families/qwen3_5/cuda_scratch.zig`
//! (162 lines): the alignment/slice helpers, the capacity-growth rules
//! (`growthCapacity`, `mainGrowthCeiling`, `requireCapacity`) and the inline
//! walk at `:98` (mirrored in full). The `scratch` carve itself and
//! `ensureScratch`'s device buffer replacement/graph invalidation stay with the
//! unported CUDA engine; `changes below` are the labelled host-only split.
//!
//! Upstream: `cuda_scratch.zig:15 aligned`, `:19 argmaxSlices`, `:86
//! growthCapacity`, `:93 mainGrowthCeiling`, `:100 requireCapacity` (the line
//! numbers in the port's comments follow the Zig file).

use crate::cuda_shapes::ROUND_MAX_ROWS;
use crate::loop_weights::aligned;

/// Upstream: `cuda_scratch.zig:19  pub fn argmaxSlices`.
#[must_use]
pub fn argmax_slices(vocab: usize) -> usize {
    // `(vocab + 4095) / 4096`, the checked-free form of upstream's ceiling
    vocab.div_ceil(4096)
}

/// Upstream: `cuda_scratch.zig:15  pub fn aligned` (shared helper).
#[must_use]
pub fn align256(n: usize) -> usize {
    aligned(n)
}

/// Argument rows refusal for the scratch helpers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScratchError {
    InvalidScratchRows,
    ScratchCapacityExceeded,
}

impl std::fmt::Display for ScratchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            ScratchError::InvalidScratchRows => "InvalidScratchRows",
            ScratchError::ScratchCapacityExceeded => "ScratchCapacityExceeded",
        })
    }
}

impl std::error::Error for ScratchError {}

/// A reservation for the requested rows, bounded by the ceiling: scratch_rows
/// (solo rows at most), never max_rows.
///
/// Upstream: `cuda_scratch.zig:86  pub fn growthCapacity`.
#[must_use]
pub fn growth_capacity(capacity: usize, rows: usize, ceiling: usize) -> usize {
    if capacity >= rows {
        return capacity;
    }
    if capacity == 0 {
        return rows;
    }
    rows.max(ceiling)
}

/// The main scratch also serves verify forwards, independently of the prompt
/// ceiling.
///
/// Upstream: `cuda_scratch.zig:93  fn mainGrowthCeiling`.
#[must_use]
pub fn main_growth_ceiling(prompt_rows: usize, verify_rows: usize) -> usize {
    prompt_rows.max(verify_rows)
}

/// Refuse a forward that exceeds the scratch capacity committed during startup.
///
/// Upstream: `cuda_scratch.zig:100  pub fn requireCapacity`.
///
/// # Errors
/// [`ScratchError::InvalidScratchRows`] outside `1 ..= ROUND_MAX_ROWS`,
/// [`ScratchError::ScratchCapacityExceeded`] when `rows > capacity`.
pub fn require_capacity(capacity: usize, rows: usize) -> Result<(), ScratchError> {
    if rows == 0 || rows > ROUND_MAX_ROWS {
        return Err(ScratchError::InvalidScratchRows);
    }
    if rows > capacity {
        return Err(ScratchError::ScratchCapacityExceeded);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda_mtp_memory::MOST_VERIFY;
    use crate::cuda_solo;

    /// Mirrors `cuda_scratch.zig:98  test "scratch startup capacity refuses
    /// rows beyond its reserved ceiling"` (all assertions including the
    /// `TF_QWEN35_CHUNK_SOLO` row loops).
    #[test]
    fn scratch_startup_capacity_refuses_rows_beyond_its_reserved_ceiling() {
        assert_eq!(require_capacity(128, 128), Ok(()));
        assert_eq!(
            require_capacity(128, 129),
            Err(ScratchError::ScratchCapacityExceeded)
        );
        assert_eq!(
            require_capacity(128, 0),
            Err(ScratchError::InvalidScratchRows)
        );
        assert_eq!(require_capacity(ROUND_MAX_ROWS + 1, ROUND_MAX_ROWS + 1), Err(ScratchError::InvalidScratchRows));
        assert_eq!(main_growth_ceiling(64, 128), 128);
        assert_eq!(main_growth_ceiling(256, 128), 256);
        assert_eq!(growth_capacity(0, 40, 512), 40);
        assert_eq!(growth_capacity(32, 40, 512), 512);
        assert_eq!(growth_capacity(32, 40, 64), 64);
        // TF_QWEN35_CHUNK_SOLO unset, --context 8192 and more: startup reserves
        // main's 4096 rows, 8192 only when set
        for context in [8192usize, 262144] {
            for raw in [None, Some("8192")] {
                let rows = cuda_solo::scratch_rows(
                    cuda_solo::rows_of(raw, false).unwrap(),
                    context,
                );
                let want = if raw.is_none() { 4096 } else { 8192 };
                assert_eq!(
                    growth_capacity(
                        0,
                        rows.max(MOST_VERIFY),
                        main_growth_ceiling(rows, MOST_VERIFY)
                    ),
                    want
                );
                // the INT8 workspace's growth
                assert_eq!(growth_capacity(MOST_VERIFY, rows, rows), want);
            }
        }
    }

    /// Port-added: the host alignment and argmax slice helpers.
    #[test]
    fn scratch_alignment_and_argmax_slices() {
        assert_eq!(align256(0), 0);
        assert_eq!(align256(1), 256);
        assert_eq!(align256(256), 256);
        assert_eq!(align256(257), 512);
        assert_eq!(argmax_slices(0), 0);
        assert_eq!(argmax_slices(1), 1);
        assert_eq!(argmax_slices(4096), 1);
        assert_eq!(argmax_slices(4097), 2);
        assert_eq!(argmax_slices(248320), 248320usize.div_ceil(4096));
    }
}
