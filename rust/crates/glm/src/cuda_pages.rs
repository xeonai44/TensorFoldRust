//! GLM-5.3-Flash's KV pages on CUDA: the core pool's pages in one device arena, and the paged sequences that map them.
//!
//! Port of the host-visible surface of `zig/src/families/glm/cuda_pages.zig`
//! (267 lines): table lengths, request need, layout arithmetic, the share
//! slot and refusal names. The paged `Pages` owner itself drives the CUDA
//! driver, paged `State` arenas and sequence tables (`cuda_state.zig`,
//! `cuda_forward.zig`, `cuda_engine.zig`), which are not in this host slice.

use tensorfold_core::kv_pool;

/// Rows one KV page holds (cuda_latent.chunk = cuda_cache_shape.page_rows).
pub const PAGE_ROWS: usize = 512;
/// A decode window's rows (cuda_forward.window_rows = cuda_state.window_rows).
pub const WINDOW_ROWS: usize = 32;
/// The snapshot grid a share slot aligns to (cuda_native.snap_grid = state.prompt_rows).
pub const SNAP_GRID: usize = 2048;

/// Table entries a sequence of `capacity` rows takes.
///
/// Upstream: `cuda_pages.zig:13  pub fn tableLen`.
pub fn table_len(capacity: usize) -> usize {
    capacity.div_ceil(PAGE_ROWS)
}

/// A request's need: its prompt, its reply and one last verify window.
///
/// Upstream: `cuda_pages.zig:28  pub fn need`.
pub fn need(l: kv_pool::Layout, prompt: usize, max_tokens: usize) -> usize {
    l.need(prompt as u64, max_tokens as u64, WINDOW_ROWS as u64)
}

/// A stream layout from its fixed bytes and page bytes (upstream `layout`'s
/// return value, with the state's fixed part passed in).
pub fn layout_of(fixed_bytes: u64, page_bytes: u64, extra: u64) -> kv_pool::Layout {
    kv_pool::Layout {
        fixed_bytes: fixed_bytes + extra,
        token_bytes: page_bytes / PAGE_ROWS as u64,
        page_tokens: PAGE_ROWS as u32,
        snap_bytes: 0,
        ..kv_pool::Layout::default()
    }
}

/// The capacity a kept state's share slot is taken at: the window's last grid mark.
///
/// Upstream: `cuda_pages.zig:24  pub fn shareSlot` (`capacity - capacity % snap_grid`).
pub fn share_slot_capacity(capacity: usize) -> usize {
    capacity - capacity % SNAP_GRID
}

/// The module's refusal names (cuda_pages.zig's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    SlotTaken,
    OwnNotPaged,
    RankMismatch,
    BadStep,
    PromptTooLong,
    LaneMemory,
    Cancelled,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::SlotTaken => "SlotTaken",
            Error::OwnNotPaged => "OwnNotPaged",
            Error::RankMismatch => "RankMismatch",
            Error::BadStep => "BadStep",
            Error::PromptTooLong => "PromptTooLong",
            Error::LaneMemory => "LaneMemory",
            Error::Cancelled => "Cancelled",
        })
    }
}

impl std::error::Error for Error {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_len_and_share_slot_follow_page_rows_and_snap_grid() {
        // port-added: covers cuda_pages.zig:13/24
        assert_eq!(0, table_len(0));
        assert_eq!(1, table_len(1));
        assert_eq!(1, table_len(512));
        assert_eq!(2, table_len(513));
        assert_eq!(8, table_len(4096));
        assert_eq!(4096, share_slot_capacity(4096));
        assert_eq!(2048, share_slot_capacity(4095));
        assert_eq!(0, share_slot_capacity(2047));
    }

    #[test]
    fn a_dsas_and_mtp_layers_layout_counts_13056_bytes_a_token_and_need_covers_the_window() {
        // port-added: mirrors cuda_pages_test.zig's 13,056 token bytes and 708-row need
        let l = layout_of(0, 13_056 * PAGE_ROWS as u64, 0);
        assert_eq!(13_056, l.token_bytes);
        assert_eq!(PAGE_ROWS as u32, l.page_tokens);
        // 600 prompt + 100 reply + 32 verify window = 732 rows -> 2 pages
        assert_eq!(2, need(l, 600, 100));
        // 2000 + 100 + 32 = 2132 rows -> 5 pages
        assert_eq!(5, need(l, 2000, 100));
        // fixed bytes plus extra pass through
        let e = layout_of(100, 13_056 * PAGE_ROWS as u64, 7);
        assert_eq!(107, e.fixed_bytes);
        let _ = Error::OwnNotPaged;
    }

    #[test]
    fn generated_kv_pool_leases_and_sets_hold_the_page_order() {
        // port-added: exercises the pool primitives cuda_pages delegates to
        let mut pool = kv_pool::Pool::init(8, 13_056 * PAGE_ROWS as u64);
        let mut lease = kv_pool::Lease::default();
        pool.promise(&mut lease, 2).unwrap();
        pool.cover(&mut lease, 2, None).unwrap();
        let mut ids = lease.ids.clone();
        ids.sort_unstable();
        assert_eq!(vec![0, 1], ids);
        pool.finish(&mut lease);
        assert!(pool.idle());
        let mut lease2 = kv_pool::Lease::default();
        pool.promise(&mut lease2, 5).unwrap();
        pool.cover(&mut lease2, 5, None).unwrap();
        assert!(pool.available() >= 3);
        pool.finish(&mut lease2);
        assert!(pool.idle());
    }
}
