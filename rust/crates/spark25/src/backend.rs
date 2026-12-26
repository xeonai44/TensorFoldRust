//! Spark2.5 on CUDA behind lanes.Backend: a slot a stream, a chunk a prompt
//! step, one forward a round of windows.
//!
//! Port of the host-testable paging arithmetic of `zig/src/families/spark25/backend.zig`
//! (504 lines; CUDA buffers, lanes and the KV pool runtime are skipped) and its
//! host test (`backend.zig:497`).

use crate::forward::{PAGE_TOKENS, PROMPT_ROWS, ROUND_ROWS};

/// Prompt rows a step takes: the forward's chunk grid, from position 0.
pub const PROMPT_ROWS_BACKEND: usize = PROMPT_ROWS;
/// Window rows a round takes over every stream.
pub const ROUND_ROWS_BACKEND: usize = ROUND_ROWS;
/// The widest window a stream verifies: one-row steps and every wider window
/// give a row the same bits.
pub const MAX_WINDOW: usize = 16;
/// Drawn tokens a handle names (a ring; read before the round loop could wrap it).
pub const RING: usize = 1024;

/// Pages a request holds at most: its prompt, its reply and one last verify
/// window.
///
/// Upstream: `backend.zig:48  pub fn pagesFor`.
#[must_use]
pub fn pages_for(prompt: usize, max_new: usize) -> usize {
    pages_of(prompt + max_new + MAX_WINDOW)
}

/// Pages that hold positions `[0, positions)`.
///
/// Upstream: `backend.zig:52  fn pagesOf`.
#[must_use]
pub fn pages_of(positions: usize) -> usize {
    positions.div_ceil(PAGE_TOKENS)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_request_holds_its_prompt_its_reply_and_one_verify_window_in_whole_pages_of_256_positions() {
        // Mirrors backend.zig:497.
        assert_eq!(1, pages_for(1, 1));
        assert_eq!(1, pages_for(200, 40));
        assert_eq!(2, pages_for(200, 41));
        assert_eq!(129, pages_for(32768, 0));
    }
}
