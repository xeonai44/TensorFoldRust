//! Host-only run validation, decode-attention blocking and matvec-variant
//! selection for Spark2.5's Metal forward.
//!
//! Port of the host-portable subset of
//! `zig/src/families/spark25/metal_forward.zig` (298 lines): the launch
//! argument records (`:16`-`:22`), the `runShared` validation front (`:130`-
//! `:153`), `dense`'s row-variant choice (`:67`), and `attention`'s
//! decode block plan (`:283`-`:286`). Encoding, bindings, dispatch and GPU
//! timing stay device-bound.

use crate::config::HEAD_DIM;
use crate::config::WINDOW;
use crate::metal_model::Glue;
use crate::metal_state::{BATCH_ROWS, MAX_BLOCKS, SLIDING_CHUNK, WINDOW_ROWS, full_chunk};

/// Glue-kernel constants (`metal_forward.zig:16` `Args`, glue.metal's `sp_args`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Args {
    pub rows: u32,
    pub width: u32,
    pub heads: u32,
    pub bits: u32,
    pub group: u32,
    pub eps: f32,
}

/// Q/K/V preparation constants (`metal_forward.zig:18` `PArgs`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PArgs {
    pub rows: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub pos: u32,
    pub ring: u32,
    pub rot: u32,
    pub stride: u32,
}

/// BF16 row projection constants (`metal_forward.zig:20` `MArgs`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MArgs {
    pub rows: u32,
    pub n: u32,
    pub k: u32,
    pub ldy: u32,
}

/// Decode-attention constants (`metal_forward.zig:22` `VArgs`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VArgs {
    pub rows: u32,
    pub pos: u32,
    pub heads: u32,
    pub groups: u32,
    pub ring: u32,
    pub window: u32,
    pub blocks: u32,
    pub chunk: u32,
    pub first: u32,
    pub scale: f32,
}

// Rust layout mirrors of upstream's extern structs; sizes follow C ABI.
const _: () = assert!(std::mem::size_of::<Args>() == 24);
const _: () = assert!(std::mem::size_of::<PArgs>() == 28);
const _: () = assert!(std::mem::size_of::<MArgs>() == 16);
const _: () = assert!(std::mem::size_of::<VArgs>() == 40);
const _: () = assert!(HEAD_DIM == 256);

/// Upstream's `runShared`/`attention` refusals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    SparkRowsExceeded,
    SparkContextFull,
    InvalidSparkSegments,
    InvalidSparkToken,
    SparkTooManyBlocks,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::SparkRowsExceeded => "SparkRowsExceeded",
            Error::SparkContextFull => "SparkContextFull",
            Error::InvalidSparkSegments => "InvalidSparkSegments",
            Error::InvalidSparkToken => "InvalidSparkToken",
            Error::SparkTooManyBlocks => "SparkTooManyBlocks",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// One segment's cache extent (`metal_forward.zig:122` `Segment`, without the
/// device cache pointer).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Segment {
    pub len: usize,
    pub capacity: usize,
    pub rows: usize,
}

/// The `runShared` validation front (`metal_forward.zig:130`-`:153`).
///
/// Check order matches upstream: row-count/scratch/all/draw-mode gate, then
/// each segment's non-empty and capacity gate, the multi-segment window cap,
/// the total-rows gate, optional token ids (when `ids` is `Some`, mirroring
/// `out.ids == null`), and finally the draw gate.
///
/// # Errors
/// Upstream's named refusals in their original order.
pub fn validate_run(
    n: usize,
    scratch_rows: usize,
    all: bool,
    draw: bool,
    segments: &[Segment],
    ids: Option<&[u32]>,
    vocab: usize,
) -> Result<(), Error> {
    if n == 0 || n > scratch_rows || (all && n > BATCH_ROWS) || (!all && segments.len() != 1) {
        return Err(Error::SparkRowsExceeded);
    }
    let mut total: usize = 0;
    for seg in segments {
        let end = seg
            .len
            .checked_add(seg.rows)
            .ok_or(Error::SparkContextFull)?;
        if seg.rows == 0 || end > seg.capacity {
            return Err(Error::SparkContextFull);
        }
        if segments.len() > 1 && seg.rows > WINDOW_ROWS {
            return Err(Error::SparkRowsExceeded);
        }
        total = total
            .checked_add(seg.rows)
            .ok_or(Error::InvalidSparkSegments)?;
    }
    if total != n {
        return Err(Error::InvalidSparkSegments);
    }
    if let Some(ids) = ids {
        for &id in ids {
            if id as usize >= vocab {
                return Err(Error::InvalidSparkToken);
            }
        }
    }
    if draw && (all || segments.len() != 1) {
        return Err(Error::InvalidSparkSegments);
    }
    Ok(())
}

/// `dense`'s register-resident matvec variant for a window of `n_rows` rows
/// (`metal_forward.zig:67`).
#[must_use]
pub fn matvec_variant(n_rows: usize) -> Glue {
    if n_rows <= 1 {
        Glue::Matvec1
    } else if n_rows <= 2 {
        Glue::Matvec2
    } else if n_rows <= 4 {
        Glue::Matvec4
    } else if n_rows <= 8 {
        Glue::Matvec8
    } else if n_rows <= 16 {
        Glue::Matvec16
    } else {
        Glue::Matvec32
    }
}

/// Decode-attention key blocking (`metal_forward.zig:283`-`:286`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodePlan {
    pub chunk: usize,
    pub first: usize,
    pub blocks: usize,
}

/// Compute `(chunk, first, blocks)` for `n` decode rows starting at `start`
/// over a cache of `cache_capacity` positions.
///
/// # Errors
/// `SparkTooManyBlocks` when the plan exceeds `metal_state.MAX_BLOCKS`.
pub fn decode_plan(
    start: usize,
    n: usize,
    cache_capacity: usize,
    is_full: bool,
) -> Result<DecodePlan, Error> {
    let chunk = if is_full {
        full_chunk(cache_capacity)
    } else {
        SLIDING_CHUNK
    };
    let first = if is_full {
        0
    } else {
        (start + 1).saturating_sub(WINDOW) / chunk
    };
    let last = start
        .checked_add(n)
        .and_then(|v| v.checked_sub(1))
        .ok_or(Error::SparkTooManyBlocks)?;
    let blocks = (last / chunk)
        .checked_sub(first)
        .and_then(|v| v.checked_add(1))
        .ok_or(Error::SparkTooManyBlocks)?;
    if blocks > MAX_BLOCKS {
        return Err(Error::SparkTooManyBlocks);
    }
    Ok(DecodePlan {
        chunk,
        first,
        blocks,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: `metal_forward.zig` has no inline test; this walks the
    /// run-validation order, matvec variants, decode blocking and ABI sizes.
    #[test]
    fn metal_forward_validation_matvec_variants_and_decode_plan() {
        assert_eq!(std::mem::size_of::<Args>(), 24);
        assert_eq!(std::mem::size_of::<PArgs>(), 28);
        assert_eq!(std::mem::size_of::<MArgs>(), 16);
        assert_eq!(std::mem::size_of::<VArgs>(), 40);

        let one = Segment {
            len: 0,
            capacity: 100,
            rows: 4,
        };
        assert_eq!(
            validate_run(4, 32, false, false, &[one], Some(&[0, 1, 2, 3]), 100),
            Ok(())
        );
        assert_eq!(validate_run(4, 32, false, true, &[one], None, 100), Ok(()));
        // n == 0 / over scratch / all over batch / non-all wrong segment count
        assert_eq!(
            validate_run(0, 32, false, false, &[one], None, 100),
            Err(Error::SparkRowsExceeded)
        );
        assert_eq!(
            validate_run(
                33,
                32,
                true,
                false,
                &[Segment { rows: 33, ..one }],
                None,
                100
            ),
            Err(Error::SparkRowsExceeded)
        );
        assert_eq!(
            validate_run(
                33,
                64,
                true,
                false,
                &[Segment { rows: 33, ..one }],
                None,
                100
            ),
            Err(Error::SparkRowsExceeded)
        );
        let split = [Segment { rows: 4, ..one }, Segment { rows: 4, ..one }];
        assert_eq!(
            validate_run(8, 32, false, false, &split, None, 100),
            Err(Error::SparkRowsExceeded)
        );
        assert_eq!(validate_run(8, 32, true, false, &split, None, 100), Ok(()));
        // segment rows zero or context overflow
        assert_eq!(
            validate_run(
                4,
                32,
                false,
                false,
                &[Segment { rows: 0, ..one }],
                None,
                100
            ),
            Err(Error::SparkContextFull)
        );
        assert_eq!(
            validate_run(
                4,
                32,
                false,
                false,
                &[Segment { len: 99, ..one }],
                None,
                100
            ),
            Err(Error::SparkContextFull)
        );
        assert_eq!(
            validate_run(
                4,
                32,
                false,
                false,
                &[Segment {
                    len: usize::MAX,
                    ..one
                }],
                None,
                100
            ),
            Err(Error::SparkContextFull)
        );
        // multi-segment per-segment window cap, total mismatch
        let wide = [Segment { rows: 17, ..one }, Segment { rows: 1, ..one }];
        assert_eq!(
            validate_run(18, 32, true, false, &wide, None, 100),
            Err(Error::SparkRowsExceeded)
        );
        assert_eq!(
            validate_run(5, 32, false, false, &[one], None, 100),
            Err(Error::InvalidSparkSegments)
        );
        // token check and draw gate
        assert_eq!(
            validate_run(4, 32, false, false, &[one], Some(&[0, 100]), 100),
            Err(Error::InvalidSparkToken)
        );
        assert_eq!(
            validate_run(4, 32, false, true, &[one], Some(&[0, 1, 2, 3]), 100),
            Ok(())
        );
        let both = [Segment { rows: 1, ..one }, Segment { rows: 3, ..one }];
        assert_eq!(
            validate_run(4, 32, true, true, &both, None, 100),
            Err(Error::InvalidSparkSegments)
        );

        assert_eq!(matvec_variant(0), Glue::Matvec1);
        assert_eq!(matvec_variant(1), Glue::Matvec1);
        assert_eq!(matvec_variant(2), Glue::Matvec2);
        assert_eq!(matvec_variant(3), Glue::Matvec4);
        assert_eq!(matvec_variant(4), Glue::Matvec4);
        assert_eq!(matvec_variant(5), Glue::Matvec8);
        assert_eq!(matvec_variant(8), Glue::Matvec8);
        assert_eq!(matvec_variant(9), Glue::Matvec16);
        assert_eq!(matvec_variant(16), Glue::Matvec16);
        assert_eq!(matvec_variant(17), Glue::Matvec32);
        assert_eq!(matvec_variant(32), Glue::Matvec32);

        // full layer: chunk 32 at capacity 4096, one row at position 0.
        assert_eq!(
            decode_plan(0, 1, 4096, true),
            Ok(DecodePlan {
                chunk: 32,
                first: 0,
                blocks: 1
            })
        );
        // full layer at the end of capacity, 16 rows.
        assert_eq!(
            decode_plan(4095, 16, 4096, true),
            Ok(DecodePlan {
                chunk: 32,
                first: 0,
                blocks: 129
            })
        );
        // sliding layer: window 512, chunk 16, start below window -> first 0.
        assert_eq!(
            decode_plan(0, 1, 4096, false),
            Ok(DecodePlan {
                chunk: 16,
                first: 0,
                blocks: 1
            })
        );
        // start 511, n 1: first=(512-512)/16=0, blocks=(511/16)+1=32.
        assert_eq!(
            decode_plan(511, 1, 4096, false),
            Ok(DecodePlan {
                chunk: 16,
                first: 0,
                blocks: 32
            })
        );
        // start 512, n 1: first=(513-512)/16=0, blocks=33.
        assert_eq!(
            decode_plan(512, 1, 4096, false),
            Ok(DecodePlan {
                chunk: 16,
                first: 0,
                blocks: 33
            })
        );
        // start 1024, n 16: first=(1025-512)/16=32, blocks=64-32+1=33.
        assert_eq!(
            decode_plan(1024, 16, 4096, false),
            Ok(DecodePlan {
                chunk: 16,
                first: 32,
                blocks: 33
            })
        );
        // too many blocks: n=0 (last underflow) and > MAX_BLOCKS.
        assert_eq!(
            decode_plan(0, 0, 4096, true),
            Err(Error::SparkTooManyBlocks)
        );
        assert_eq!(
            decode_plan(4096, 16, 4096, true),
            Ok(DecodePlan {
                chunk: 32,
                first: 0,
                blocks: 129
            })
        );
        assert_eq!(
            decode_plan(32 * MAX_BLOCKS, 16, 4096, true).unwrap_err(),
            Error::SparkTooManyBlocks
        );
        assert_eq!(Error::SparkRowsExceeded.name(), "SparkRowsExceeded");
        assert_eq!(Error::SparkContextFull.name(), "SparkContextFull");
        assert_eq!(Error::InvalidSparkSegments.name(), "InvalidSparkSegments");
        assert_eq!(Error::InvalidSparkToken.name(), "InvalidSparkToken");
        assert_eq!(Error::SparkTooManyBlocks.name(), "SparkTooManyBlocks");
    }
}
