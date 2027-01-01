//! Kolibri-1's backend page count for one request.
//!
//! Port of the host formula in `families/kolibri1/backend.zig` (`max_window`
//! `:23`, `pagesFor` `:43`, `pagesOf` `:48`, inline walk `:590`). The CUDA
//! backend, page leases, pool promises and device buffers stay device gaps;
//! `paging::pages_for` is the separate model-table view from `paging.zig:58`.

use crate::context;
use crate::forward::PAGE_TOKENS;

/// The widest window a stream verifies: the bounded verification reserve
/// (`backend.zig:23  pub const max_window = limits.reserve`).
pub const MAX_WINDOW: usize = context::RESERVE;

/// Pages a request holds at most: its prompt, its reply and the verify
/// reserve in whole pages of 512 positions (`backend.zig:43  pub fn pagesFor`).
///
/// Labelled adaptation: saturating addition keeps absurd inputs from trapping
/// in Rust; every non-overflowing input matches upstream exactly.
#[must_use]
pub fn pages_for(prompt: usize, max_new: usize) -> usize {
    pages_of(prompt.saturating_add(max_new).saturating_add(MAX_WINDOW))
}

/// Pages that hold positions `[0, positions)` (`backend.zig:48  fn pagesOf`).
///
/// Labelled adaptation: `div_ceil` is upstream's ceiling division without the
/// near-`usize::MAX` addition overflow.
#[must_use]
pub fn pages_of(positions: usize) -> usize {
    positions.div_ceil(PAGE_TOKENS)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `backend.zig:590` test "a request holds its prompt, its reply
    /// and the verify reserve in whole pages of 512 positions".
    #[test]
    fn a_request_holds_its_prompt_its_reply_and_the_verify_reserve_in_whole_pages_of_512_positions()
    {
        assert_eq!(1, pages_for(1, 1));
        assert_eq!(1, pages_for(400, 96));
        assert_eq!(2, pages_for(400, 97));
        assert_eq!(65, pages_for(32768, 0));
    }

    /// Port-added: the exact page boundaries around the 16-row reserve, the
    /// zero-position page count and the saturating overflow edges.
    #[test]
    fn pages_for_counts_whole_512_position_pages_with_the_16_row_reserve() {
        assert_eq!(MAX_WINDOW, 16);
        assert_eq!(PAGE_TOKENS, 512);
        assert_eq!(pages_of(0), 0);
        assert_eq!(pages_of(1), 1);
        assert_eq!(pages_of(512), 1);
        assert_eq!(pages_of(513), 2);
        // 0 + 0 + 16 = 16 -> one page; an empty prompt still reserves a window
        assert_eq!(pages_for(0, 0), 1);
        // 240 + 256 + 16 = 512 -> exactly one page; one more reply row -> two
        assert_eq!(pages_for(240, 256), 1);
        assert_eq!(pages_for(240, 257), 2);
        // 496 + 0 + 16 = 512 -> one; 497 + 0 + 16 = 513 -> two
        assert_eq!(pages_for(496, 0), 1);
        assert_eq!(pages_for(497, 0), 2);
        assert_eq!(pages_for(usize::MAX, 1), usize::MAX.div_ceil(PAGE_TOKENS));
        assert_eq!(pages_for(1, usize::MAX), usize::MAX.div_ceil(PAGE_TOKENS));
    }
}
