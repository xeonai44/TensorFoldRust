//! Dory's full-attention caches in pages: the host page-sizing plan a
//! `Paging` host record owns (arena/table addresses are device-bound).
//!
//! Port of `zig/src/families/dory/cuda_pages.zig` (111 lines). The device
//! upload and `Paging` arena construction stay unported; the pure host sizing
//! (`slotsOf`, `max_slots`, `tokens`, `windowOf`, `perSlot`, `pagesOf`,
//! `pageElems`, `layout`, `need`, `Paging::pageBytes`) is complete.

use tensorfold_core::kv_pool;

use crate::config::Config;
use crate::memory;

/// Decode rows one round takes (`cuda_model.zig:20  pub const round_rows`).
/// Upstream: `cuda_pages.zig:14  pub const max_slots`.
pub const ROUND_ROWS: usize = 128;
/// Rows one decode window holds (`cuda_model.zig:22  pub const window_rows`).
/// Upstream: `cuda_pages.zig:14  pub const max_slots`.
pub const WINDOW_ROWS: usize = 16;

/// Slots a round of `round` rows holds over windows of `window` rows.
///
/// Upstream: `cuda_pages.zig:9  pub fn slotsOf`.
#[must_use]
pub const fn slots_of(round: usize, window: usize) -> usize {
    round / window
}

/// Slots a round holds: its rows over the widest window.
///
/// Upstream: `cuda_pages.zig:14  pub const max_slots`.
pub const MAX_SLOTS: usize = slots_of(ROUND_ROWS, WINDOW_ROWS);

/// Positions a page holds: `window_rows.cu`'s decode chunk, so a chunk and a
/// prompt tile stay inside one page.
///
/// Upstream: `cuda_pages.zig:16  pub const tokens`.
pub const TOKENS: usize = 256;

/// The paging refusal (`cuda_pages.zig:44  error.BadAttach`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PagingError {
    BadAttach,
}

impl std::fmt::Display for PagingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            PagingError::BadAttach => "BadAttach",
        })
    }
}

impl std::error::Error for PagingError {}

/// The arena of `pool` pages, every slot's leases among them, and the slots'
/// page tables.
///
/// Upstream: `cuda_pages.zig:19  pub const Paging`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Paging {
    pub pool: usize,
    /// Table entries a slot.
    pub per_slot: usize,
    /// bf16 elements a page, over every full cache's K and V.
    pub page_elems: usize,
    pub arena: u64,
    pub table: u64,
    /// The table on the host, `[max_slots * per_slot]`.
    pub ids: Vec<u32>,
    /// Positions the slot's pages cover.
    pub caps: [usize; MAX_SLOTS],
    /// `w` when the slot's pages are ids from `w * per_slot` on (contiguous
    /// slot `w`).
    pub wins: [Option<u32>; MAX_SLOTS],
}

impl Paging {
    /// Upstream: `cuda_pages.zig:29  pub fn pageBytes`.
    #[must_use]
    pub fn page_bytes(&self) -> usize {
        self.page_elems * 2
    }
}

/// `w` when `ids` are consecutive from `w * per` (a contiguous slot of the
/// arena's caches), else `None`.
///
/// Upstream: `cuda_pages.zig:35  pub fn windowOf`.
#[must_use]
pub fn window_of(ids: &[u32], per: usize) -> Option<u32> {
    if ids.is_empty() || (ids[0] as usize) % per != 0 {
        return None;
    }
    let first = ids[0] as usize;
    for (i, &id) in ids.iter().enumerate() {
        if id as usize != first + i {
            return None;
        }
    }
    u32::try_from((ids[0] as usize) / per).ok()
}

/// Table entries a slot of `context` positions takes: whole pages only, else
/// `BadAttach`.
///
/// Upstream: `cuda_pages.zig:42  pub fn perSlot`.
///
/// # Errors
/// [`PagingError::BadAttach`] when `context` is not a positive multiple of
/// [`TOKENS`].
pub fn per_slot(context: usize) -> Result<usize, PagingError> {
    let n = pages_of(context);
    if n == 0 || n * TOKENS != context {
        return Err(PagingError::BadAttach);
    }
    Ok(n)
}

/// Pages that hold `positions`.
///
/// Upstream: `cuda_pages.zig:49  pub fn pagesOf`.
#[must_use]
pub fn pages_of(positions: usize) -> usize {
    positions.div_ceil(TOKENS)
}

/// bf16 elements a page holds across `full` caches: `tokens` rows of
/// `kv_dim` in each cache's K and V.
///
/// Upstream: `cuda_pages.zig:54  pub fn pageElems`.
#[must_use]
pub fn page_elems(c: &Config, full: usize) -> usize {
    2 * full * TOKENS * c.kv_dim()
}

/// What the host's pool plans: a slot costs its rings and table row, a token
/// its full caches' rows.
///
/// Upstream: `cuda_pages.zig:59  pub fn layout`.
#[must_use]
pub fn layout(
    c: &Config,
    full: usize,
    sliding: usize,
    context: usize,
    ring: usize,
) -> kv_pool::Layout {
    kv_pool::Layout {
        fixed_bytes: (sliding * ring * memory::token_bytes(c) + pages_of(context) * 4) as u64,
        token_bytes: (full * memory::token_bytes(c)) as u64,
        page_tokens: TOKENS as u32,
        snap_bytes: 0,
        run_bytes: 0,
        full_layers: 0,
        window: None,
    }
}

/// Pages a request holds: its prompt, its reply and one last verify window
/// (positions written, from 0).
///
/// Upstream: `cuda_pages.zig:69  pub fn need`.
#[must_use]
pub fn need(prompt: usize, max_new: usize, window: usize) -> usize {
    pages_of(prompt + max_new + window)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{self, Why};

    fn pinned() -> Config {
        let text = config::pinned_text();
        let mut why = Why::default();
        config::parse(&text, &mut why).unwrap()
    }

    /// Mirrors `cuda_pages.zig:73`: a page holds 256 positions of every full
    /// cache: 9, 14 and 24 MiB at 1, 2 and 4 loops.
    #[test]
    fn a_page_holds_256_positions_of_every_full_cache() {
        let c = pinned();
        for (loops, full) in [(1usize, 9usize), (2, 14), (4, 24)] {
            let l = layout(&c.with_loops(loops).unwrap(), full, 3 * full, 32768, 3072);
            assert_eq!(l.page_bytes(), (full << 20) as u64);
        }
        assert_eq!(129, pages_of(32768 + 1));
        assert_eq!(1, need(1, 1, 16));
    }

    /// Mirrors `cuda_pages.zig:86`: a window: consecutive ids from a multiple
    /// of the slot's pages; a gap, a step back, an offset or none is not.
    #[test]
    fn a_window_is_consecutive_ids_from_a_multiple_of_the_slots_pages() {
        assert_eq!(Some(2), window_of(&[8, 9, 10], 4));
        assert_eq!(Some(0), window_of(&[0], 4));
        assert_eq!(None, window_of(&[7, 8], 4));
        assert_eq!(None, window_of(&[8, 10], 4));
        assert_eq!(None, window_of(&[9, 8], 4));
        assert_eq!(None, window_of(&[], 4));
    }

    /// Mirrors `cuda_pages.zig:95`: a round's slots are its rows over the
    /// widest window, not a number kept beside them.
    #[test]
    fn a_rounds_slots_are_its_rows_over_the_widest_window() {
        assert_eq!(8, slots_of(128, 16));
        assert_eq!(4, slots_of(128, 32));
        assert_eq!(16, slots_of(256, 16));
        assert_eq!(ROUND_ROWS / WINDOW_ROWS, MAX_SLOTS);
        const { assert!(MAX_SLOTS * WINDOW_ROWS <= ROUND_ROWS) };
    }

    /// Mirrors `cuda_pages.zig:103`: a slot's table is whole pages: a context
    /// off the page size refuses to attach.
    #[test]
    fn a_slots_table_is_whole_pages() {
        assert_eq!(Ok(132), per_slot(33792));
        assert_eq!(Ok(4), per_slot(1024));
        for bad in [33793, 1000, 255, 0] {
            assert_eq!(Err(PagingError::BadAttach), per_slot(bad));
        }
        for k in 1..200 {
            assert_eq!(Ok(k), per_slot(k * TOKENS));
        }
    }
}
