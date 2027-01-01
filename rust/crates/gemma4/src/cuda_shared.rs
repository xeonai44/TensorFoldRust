//! Host page arithmetic of Gemma 4's paged leases and prompt store: a request
//! holds its prompt, its reply and one verify window in whole 256-position
//! pages.
//!
//! Port of the pure-host helpers of `zig/src/families/gemma4/cuda_shared.zig`
//! (`pagesFor` `:11`, `pagesOf` `:15`, inline test `:183`). The device lease
//! pool, attach/save/restore/drop copies and lane opening stay device gaps.

use crate::cuda_native::MAX_WINDOW;
use crate::cuda_pages::TOKENS;

/// Pages a request holds at most: its prompt, its reply and the verify window.
///
/// Upstream: `cuda_shared.zig:11  pub fn pagesFor`.
#[must_use]
pub fn pages_for(prompt: usize, max_new: usize) -> usize {
    pages_of(prompt + max_new + MAX_WINDOW as usize)
}

/// Pages that hold `n` positions, rounded up to whole 256-position pages.
///
/// Upstream: `cuda_shared.zig:15  fn pagesOf`.
#[must_use]
pub fn pages_of(n: usize) -> usize {
    n.div_ceil(TOKENS)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda_shared.zig:183`: a request holds its prompt, its reply and
    /// one verify window in whole pages of 256 positions.
    #[test]
    fn a_request_holds_its_prompt_its_reply_and_one_verify_window_in_whole_pages_of_256_positions()
    {
        assert_eq!(pages_for(1, 1), 1);
        assert_eq!(pages_for(200, 40), 1);
        assert_eq!(pages_for(200, 41), 2);
        assert_eq!(pages_for(32768, 0), 129);
    }

    /// Port-added: the private `pagesOf` edges (zero and exact page multiples)
    /// and the 16-row verify window added by `pagesFor`.
    #[test]
    fn pages_of_rounds_up_and_pages_for_adds_the_sixteen_row_window() {
        assert_eq!(pages_of(0), 0);
        assert_eq!(pages_of(1), 1);
        assert_eq!(pages_of(256), 1);
        assert_eq!(pages_of(257), 2);
        assert_eq!(pages_for(240, 0), 1);
        assert_eq!(pages_for(241, 0), 2);
        assert_eq!(pages_for(0, 0), 1);
    }
}
