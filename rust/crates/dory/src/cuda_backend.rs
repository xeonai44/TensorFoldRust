//! Dory behind lanes.Backend: host slot capacity and request fitting.
//!
//! Port of the host portions of `zig/src/families/dory/cuda_backend.zig`
//! (`prompt_rows`/`round_rows`/`max_window`/`reserve` `:17`-`:25`, `ring`
//! `:27`, `capacity` `:45`-`:48`, `fits` `:51`-`:53`, `openBytes` `:82`-`:84`,
//! and the inline walk `:476`). The device backend, lanes map, page pool and
//! verify/queue paths stay unported.

use crate::cuda_model::{
    PROMPT_ROWS as MODEL_PROMPT_ROWS, ROUND_ROWS as MODEL_ROUND_ROWS,
    WINDOW_ROWS as MODEL_WINDOW_ROWS,
};

/// Prompt rows a step takes: the forward's chunk grid, from position 0.
/// Upstream: `cuda_backend.zig:17  pub const prompt_rows`.
pub const PROMPT_ROWS: usize = MODEL_PROMPT_ROWS;
/// Window rows a round takes over every stream.
/// Upstream: `cuda_backend.zig:19  pub const round_rows`.
pub const ROUND_ROWS: usize = MODEL_ROUND_ROWS;
/// The widest window a stream verifies.
/// Upstream: `cuda_backend.zig:22  pub const max_window`.
pub const MAX_WINDOW: usize = MODEL_WINDOW_ROWS;
/// Positions a slot keeps past a reply for a verify window's rows.
/// Upstream: `cuda_backend.zig:24  pub const reserve`.
pub const RESERVE: usize = MAX_WINDOW;
/// Drawn tokens a handle names (a ring; read before the round loop could
/// wrap it).
/// Upstream: `cuda_backend.zig:27  const ring`.
pub const RING: usize = 1024;
/// Upstream `cuda/sample.zig:22  pub const Rule` size (asserted 32 there).
pub const RULE_BYTES: usize = 32;

/// The backend's capacity refusal (`cuda_backend.zig:46  error.BadContext`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendError {
    BadContext,
}

impl std::fmt::Display for BackendError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadContext")
    }
}

impl std::error::Error for BackendError {}

/// The physical positions a slot holds for a served window: the window, the
/// verify reserve, in whole 1,024s.
///
/// Upstream: `cuda_backend.zig:45  pub fn capacity`.
///
/// # Errors
/// [`BackendError::BadContext`] when `window` is zero.
pub fn capacity(window: usize) -> Result<usize, BackendError> {
    if window == 0 {
        return Err(BackendError::BadContext);
    }
    Ok((window + RESERVE).div_ceil(1024) * 1024)
}

/// A prompt and its reply fit `physical` positions with the verify reserve
/// left over.
///
/// Upstream: `cuda_backend.zig:51  pub fn fits`.
#[must_use]
pub fn fits(physical: usize, prompt: usize, reply: usize) -> bool {
    prompt <= physical && reply <= physical - prompt && RESERVE <= physical - prompt - reply
}

/// The device bytes `init` allocates: bf16 logits, the token ring, metas,
/// each slot's last row and rule.
///
/// Upstream: `cuda_backend.zig:82  pub fn openBytes`.
#[must_use]
pub fn open_bytes(vocab: usize, slots: usize) -> usize {
    ROUND_ROWS * vocab * 2
        + (RING + ROUND_ROWS) * 4
        + ROUND_ROWS * 16
        + slots * (vocab * 4 + RULE_BYTES)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda_backend.zig:476` test "a slot holds the window and a
    /// verify window past it, in whole 1,024s; a reply past them does not
    /// fit".
    #[test]
    fn a_slot_holds_the_window_and_a_verify_window_past_it_in_whole_1024s() {
        assert_eq!(Ok(33792), capacity(32768));
        assert_eq!(Ok(1024), capacity(1000));
        assert_eq!(Err(BackendError::BadContext), capacity(0));
        let physical = capacity(32768).unwrap();
        assert!(fits(physical, 30000, 2768));
        assert!(fits(physical, physical - RESERVE - 1, 1));
        assert!(!fits(physical, physical - RESERVE, 1));
        assert!(!fits(physical, physical + 1, 0));
        // openBytes: four slot buffers plus the round's logits, ring and metas
        assert_eq!(
            ROUND_ROWS * 100 * 2
                + (RING + ROUND_ROWS) * 4
                + ROUND_ROWS * 16
                + 2 * (100 * 4 + RULE_BYTES),
            open_bytes(100, 2)
        );
    }
}
