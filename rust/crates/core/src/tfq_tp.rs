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

/// A non-empty 128-aligned slice inside `total`
/// (tfq_tp.zig:39 validateAlignedSlice).
///
/// # Errors
/// A zero or unaligned total ([`TpError::InvalidMatrixGeometry`]), an
/// unaligned or empty slice ([`TpError::UnalignedTpShard`]), or a slice past
/// the total.
pub fn validate_aligned_slice(total: u32, start: u32, count: u32) -> Result<Range, TpError> {
    if total == 0 || total % BLOCK_ALIGN != 0 {
        return Err(TpError::InvalidMatrixGeometry);
    }
    if count == 0 || start % BLOCK_ALIGN != 0 || count % BLOCK_ALIGN != 0 {
        return Err(TpError::UnalignedTpShard);
    }
    let stop = start
        .checked_add(count)
        .ok_or(TpError::InvalidMatrixGeometry)?;
    if stop > total {
        return Err(TpError::InvalidMatrixGeometry);
    }
    Ok(Range { start, count })
}

/// A zero-copy Col-TP span of a TFQ5 matrix (tfq_tp.zig:78 Tfq5ColSpan).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tfq5ColSpan {
    pub word_off: usize,
    pub word_count: usize,
    pub sc_off: usize,
    pub sc_count: usize,
    pub sv_off: u32,
    pub r: u32,
    pub c: u32,
}

/// The Col-TP span of a `[r, c]` TFQ5 matrix sliced to output rows
/// (tfq_tp.zig:89 colSpanTfq5).
///
/// # Errors
/// The slice's, a bad column count, or an invalid rate.
pub fn col_span_tfq5(
    r: u32,
    c: u32,
    rate_x2: u32,
    row_range: Range,
) -> Result<Tfq5ColSpan, TpError> {
    let rr = validate_aligned_slice(r, row_range.start, row_range.count)?;
    if c == 0 || c % BLOCK_ALIGN != 0 {
        return Err(TpError::InvalidMatrixGeometry);
    }
    let rp = crate::tfq5_format::rate_params(rate_x2).map_err(|_| TpError::InvalidTfqBits)?;
    let nbc = (c / BLOCK_ALIGN) as usize;
    let br0 = rr.block_start() as usize;
    let nr_blk = rr.block_count() as usize;
    Ok(Tfq5ColSpan {
        word_off: br0 * nbc * rp.block128_words as usize,
        word_count: nr_blk * nbc * rp.block128_words as usize,
        sc_off: br0 * nbc,
        sc_count: nr_blk * nbc,
        sv_off: rr.start,
        r: rr.count,
        c,
    })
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

/// The mixed-rowblk sharding half of the TFQ5 TP contract
/// (tfq_tp.zig:450 mixed): the same module as `tfq_tp_mixed`.
pub use crate::tfq_tp_mixed as mixed;
pub use crate::tfq_tp_mixed::{
    Tfq5MixedShard, col_span_tfq5_mixed, slice_tfq5_col_mixed, slice_tfq5_row_mixed,
};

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

    /// The aligned slice refuses an unaligned or past request
    /// (tfq_tp_test.zig:49), and the TFQ5 column span is the row blocks'
    /// words and scales.
    #[test]
    fn the_aligned_slice_and_the_tfq5_span() {
        assert_eq!(
            validate_aligned_slice(512, 64, 128),
            Err(TpError::UnalignedTpShard)
        );
        assert_eq!(
            validate_aligned_slice(512, 0, 192),
            Err(TpError::UnalignedTpShard)
        );
        assert_eq!(
            validate_aligned_slice(300, 0, 128),
            Err(TpError::InvalidMatrixGeometry)
        );
        assert_eq!(
            validate_aligned_slice(256, 128, 256),
            Err(TpError::InvalidMatrixGeometry)
        );
        assert_eq!(
            validate_aligned_slice(512, 128, 256),
            Ok(Range {
                start: 128,
                count: 256
            })
        );
        let s = col_span_tfq5(
            512,
            256,
            6,
            Range {
                start: 256,
                count: 256,
            },
        )
        .unwrap();
        assert_eq!(s.word_off, 2 * 2 * 1536);
        assert_eq!(s.word_count, 2 * 2 * 1536);
        assert_eq!(s.sc_off, 4);
        assert_eq!(s.sc_count, 4);
        assert_eq!((s.sv_off, s.r, s.c), (256, 256, 256));
        assert_eq!(
            col_span_tfq5(
                512,
                256,
                2,
                Range {
                    start: 0,
                    count: 128
                }
            ),
            Err(TpError::InvalidTfqBits)
        );
    }
}
