//! Flash Next's streams beside the first take attention-cache pages from the
//! core pool (`TF_FLASHNEXT_KV_PAGES=n`).
//!
//! Port of the host-testable construction validation of
//! `zig/src/families/flashnext/cuda_kv_lanes.zig` (`Pool.init`/`initOn`,
//! lines 118-160): page-id, capacity and byte-size refusals before any device
//! allocation. The live pool, device fills and arena mapping stay device-bound.

use crate::cuda_pages;
use crate::cuda_prompt_wt::WINDOW;
use tensorfold_core::kv_pool::Layout;

/// `maxInt(c_int)` + 1: the largest page count accepted upstream.
///
/// Upstream: `cuda_kv_lanes.zig:124  initOn`.
pub const MAX_PAGES: usize = i32::MAX as usize + 1;

/// The pool constructor's host-side refusals (upstream's `error` set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoolInitError {
    /// Upstream: `error.BadFlashNextKvPages`.
    BadFlashNextKvPages,
    /// Upstream: `std.math.mul`/`std.math.add` `error.Overflow`.
    Overflow,
}

impl std::fmt::Display for PoolInitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            PoolInitError::BadFlashNextKvPages => "BadFlashNextKvPages",
            PoolInitError::Overflow => "Overflow",
        })
    }
}

impl std::error::Error for PoolInitError {}

/// The validated pool's byte sizes.
///
/// Upstream: `cuda_kv_lanes.zig:124  initOn` (`page_bytes` and the arena charge).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolPlan {
    pub page_bytes: usize,
    pub arena_bytes: usize,
}

/// Validates the layout, capacity and page count before any allocation.
///
/// Upstream: `cuda_kv_lanes.zig:124  Pool.initOn`.
///
/// # Errors
/// [`PoolInitError::BadFlashNextKvPages`] for an invalid page size, an
/// over-window capacity or too many pages; [`PoolInitError::Overflow`] for a
/// page/arena/run-size arithmetic overflow.
pub fn validate_pool_layout(
    layout: &Layout,
    capacity: usize,
    count: usize,
) -> Result<PoolPlan, PoolInitError> {
    if !cuda_pages::valid(layout.page_tokens as usize)
        || capacity > WINDOW
        || count > MAX_PAGES
    {
        return Err(PoolInitError::BadFlashNextKvPages);
    }
    let page_bytes_u64 = layout
        .token_bytes
        .checked_mul(u64::from(layout.page_tokens))
        .ok_or(PoolInitError::Overflow)?;
    let page_bytes = usize::try_from(page_bytes_u64).map_err(|_| PoolInitError::Overflow)?;
    if page_bytes == 0 {
        return Err(PoolInitError::BadFlashNextKvPages);
    }
    layout
        .run_bytes
        .checked_add(page_bytes_u64 - 1)
        .ok_or(PoolInitError::Overflow)?;
    let arena_bytes = count
        .checked_mul(page_bytes)
        .ok_or(PoolInitError::Overflow)?;
    Ok(PoolPlan { page_bytes, arena_bytes })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layout() -> Layout {
        Layout {
            fixed_bytes: 0,
            token_bytes: 64,
            page_tokens: 16,
            snap_bytes: 0,
            run_bytes: 64,
            full_layers: 0,
            window: None,
        }
    }

    /// Mirrors the host-testable half of `cuda_kv_init_test.zig:111  test "kv safety: Flash Next page IDs and arena size refuse before allocation"`.
    #[test]
    fn page_ids_and_arena_size_refuse_before_allocation() {
        let ok = validate_pool_layout(&layout(), 64, 8).unwrap();
        assert_eq!(ok.page_bytes, 64 * 16);
        assert_eq!(ok.arena_bytes, 8 * 64 * 16);
        // the page count past the c_int limit refuses before any allocation
        assert_eq!(
            validate_pool_layout(&layout(), 64, i32::MAX as usize + 2),
            Err(PoolInitError::BadFlashNextKvPages)
        );
        // an exploded token width overflows before any allocation
        let mut oversized = layout();
        oversized.token_bytes = u64::MAX;
        assert_eq!(
            validate_pool_layout(&oversized, 64, 8),
            Err(PoolInitError::Overflow)
        );
        // an over-window capacity or invalid page size refuses
        assert_eq!(
            validate_pool_layout(&layout(), WINDOW + 1, 8),
            Err(PoolInitError::BadFlashNextKvPages)
        );
        let mut bad_page = layout();
        bad_page.page_tokens = 6;
        assert_eq!(
            validate_pool_layout(&bad_page, 64, 8),
            Err(PoolInitError::BadFlashNextKvPages)
        );
        let mut zero_page = layout();
        zero_page.token_bytes = 0;
        assert_eq!(
            validate_pool_layout(&zero_page, 64, 8),
            Err(PoolInitError::BadFlashNextKvPages)
        );
    }
}
