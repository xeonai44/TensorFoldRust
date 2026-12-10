//! Shared 128-aligned tensor-parallel sharding primitives, the expert
//! range.
//!
//! Port of `zig/src/core/tfq_tp.zig` (458 lines), the `Range` record and
//! `computeExpertRange` the TFQ5 MoE store slices with.

/// The TP shard alignment (tfq_tp.zig:7 block_align).
pub const BLOCK_ALIGN: u32 = 128;

/// The sharding refusals (tfq_tp.zig:9 Error).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TpError {
    InvalidTpConfig,
    UnalignedTpShard,
    InvalidMatrixGeometry,
    InvalidTfqBits,
}

impl std::fmt::Display for TpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            TpError::InvalidTpConfig => "InvalidTpConfig",
            TpError::UnalignedTpShard => "UnalignedTpShard",
            TpError::InvalidMatrixGeometry => "InvalidMatrixGeometry",
            TpError::InvalidTfqBits => "InvalidTfqBits",
        })
    }
}

impl std::error::Error for TpError {}

/// A `[start, start + count)` slice of one dimension (tfq_tp.zig:17 Range).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Range {
    pub start: u32,
    pub count: u32,
}

impl Range {
    /// The slice's exclusive end.
    pub fn end(self) -> u32 {
        self.start + self.count
    }

    /// The first 128-block.
    pub fn block_start(self) -> u32 {
        self.start / BLOCK_ALIGN
    }

    /// The 128-blocks the slice covers.
    pub fn block_count(self) -> u32 {
        self.count / BLOCK_ALIGN
    }

    /// Whether the slice is the whole dimension.
    pub fn is_full(self, total: u32) -> bool {
        self.start == 0 && self.count == total
    }
}

/// An even expert-index range `[first, first + count)` for MoE ranks
/// (tfq_tp.zig:61 computeExpertRange).
///
/// # Errors
/// A zero world, a rank outside it, no experts, or experts not divisible by
/// the world.
pub fn compute_expert_range(num_experts: u32, world: u32, rank: u32) -> Result<Range, TpError> {
    if world == 0 || rank >= world {
        return Err(TpError::InvalidTpConfig);
    }
    if num_experts == 0 || num_experts % world != 0 {
        return Err(TpError::UnalignedTpShard);
    }
    let per = num_experts / world;
    Ok(Range {
        start: rank * per,
        count: per,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A bad world or an uneven split refuses; an even one is 128-block
    /// aligned and contiguous (tfq_tp_test.zig:49's refusal plus the range
    /// the store uses).
    #[test]
    fn the_expert_range_splits_evenly_or_refuses() {
        assert_eq!(
            compute_expert_range(6, 4, 0),
            Err(TpError::UnalignedTpShard)
        );
        assert_eq!(
            compute_expert_range(256, 0, 0),
            Err(TpError::InvalidTpConfig)
        );
        assert_eq!(
            compute_expert_range(256, 4, 4),
            Err(TpError::InvalidTpConfig)
        );
        let a = compute_expert_range(256, 4, 0).unwrap();
        let d = compute_expert_range(256, 4, 3).unwrap();
        assert_eq!(
            a,
            Range {
                start: 0,
                count: 64
            }
        );
        assert_eq!(
            d,
            Range {
                start: 192,
                count: 64
            }
        );
        assert_eq!(d.end(), 256);
        assert_eq!((d.block_start(), d.block_count()), (1, 0));
        assert!(compute_expert_range(64, 1, 0).unwrap().is_full(64));
        assert!(!d.is_full(256));
    }
}
