//! Inkling 2 Mini's shared DSpark pass: one projection and one batched kernel
//! launch per layer across active streams.
//!
//! Port of `zig/src/families/inkling2/dspark_head.zig` (238 lines). The pure
//! host capacity/chunk geometry and the admission checks (`Head.init`'s
//! transient-draft reservation and `draftMany`'s geometry guard) are ported.
//! The CUDA `Head` buffers, `absorb`, `draftMany` and launch bodies stay a
//! documented GPU/runtime gap.

use crate::dspark::{self, ROWS};
use crate::dspark_ops::CHUNK;

/// The most streams a batched head pass takes (upstream `dspark_head.zig:14`).
pub const MAX_STREAMS: usize = 16;

/// Why a DSpark head geometry was refused (upstream's `DSparkHoldGeometry`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    DSparkHoldGeometry,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("DSparkHoldGeometry")
    }
}

impl std::error::Error for Error {}

/// `Head.init`'s capacity: the configured context plus `ROWS` transient draft
/// rows, refusing overflow (upstream `dspark_head.zig:50-51`).
///
/// # Errors
/// [`Error::DSparkHoldGeometry`] on `usize` overflow.
pub fn reserve_capacity(context: usize) -> Result<usize, Error> {
    context
        .checked_add(ROWS as usize)
        .ok_or(Error::DSparkHoldGeometry)
}

/// The attention chunk plan's row count (`Head.init`'s `maxc`,
/// upstream `dspark_head.zig:54`).
#[must_use]
pub fn max_chunks(context: u32) -> usize {
    (context as usize + ROWS as usize) / CHUNK + 2
}

/// The host geometry guard of a batched draft pass at `end`
/// (upstream `dspark_head.zig:111-112` and the chunk check in `draftMany`).
///
/// # Errors
/// [`Error::DSparkHoldGeometry`] when the transient rows would pass the
/// capacity, the ring, or the allocated chunk slots.
pub fn check_context(context: u32, end: u64) -> Result<(), Error> {
    let cap = reserve_capacity(context as usize)? as u64;
    let ring = u64::from(dspark::global_ring(context));
    let stop = end
        .checked_add(u64::from(ROWS))
        .ok_or(Error::DSparkHoldGeometry)?;
    if stop > cap || stop > ring || end + u64::from(ROWS) - 1 > usize::MAX as u64 {
        return Err(Error::DSparkHoldGeometry);
    }
    let hi = (stop - 1) as usize;
    if crate::dspark_ops::chunks(0, hi) > max_chunks(context) {
        return Err(Error::DSparkHoldGeometry);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dspark_ops::chunks;

    /// Mirrors `dspark_head.zig:225  test "dspark head reserves transient draft rows past configured context without aliasing or chunk overflow"`.
    #[test]
    fn dspark_head_reserves_transient_draft_rows_past_configured_context() {
        for context in [64u32, 512, 1024, 2042, 4096, 8192] {
            let cap = reserve_capacity(context as usize).unwrap() as u64;
            let ring = u64::from(dspark::global_ring(context));
            let maxc = max_chunks(context);
            for end in [
                u64::from(context - 4),
                u64::from(context - 1),
                u64::from(context),
            ] {
                assert!(end + u64::from(ROWS) <= cap);
                assert!(end + u64::from(ROWS) <= ring);
                assert!(chunks(0, (end + u64::from(ROWS) - 1) as usize) <= maxc);
                assert_eq!(Ok(()), check_context(context, end));
            }
            // Even a non-zero starting offset spans at most maxc chunks.
            assert!(
                chunks(
                    CHUNK - 1,
                    CHUNK - 1 + context as usize + ROWS as usize - 1
                ) <= maxc
            );
        }
    }
}
