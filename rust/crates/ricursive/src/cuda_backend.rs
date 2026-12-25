//! Ripple behind lanes.Backend on CUDA: the verify reserve, opened context
//! positions and stream facts.
//!
//! Port of the host admission/facts arithmetic of
//! `zig/src/families/ricursive/cuda_backend.zig` (`prompt_rows`, `round_rows`,
//! `max_window`, `reserve`, `physical`, `fits`, `Ripple.openBytes`,
//! `Ripple.slotStride`, `facts`). The GPU backend itself needs a driver and is
//! not part of this slice.

use crate::config;

pub const PROMPT_ROWS: u32 = crate::cuda_model::PROMPT_ROWS as u32;
/// Rows a round takes over every stream: the model's scratch for rounds is
/// opened at this many.
pub const ROUND_ROWS: u32 = 128;
/// The widest window a stream verifies (B1: a window's rows are the one-row
/// steps' rows).
pub const MAX_WINDOW: u32 = 16;
/// Positions a slot keeps past a reply for a verify window's rows.
pub const RESERVE: usize = MAX_WINDOW as usize;
/// Drawn tokens a handle names (a ring; read before the round loop could wrap it).
pub const RING: usize = 1024;
/// Rows of logprob words at once: a round's, or a prompt pass's head rows.
pub const WORD_ROWS: usize = ROUND_ROWS as usize; // max(round_rows, head_rows) = 128
/// `lanes.logprob.words` (row words a logprob row holds in the port).
pub const LOGPROB_WORDS: usize = 8;

/// The positions opened for an asked context: it and the verify reserve, within
/// the maximum, at least a round's rows.
///
/// Upstream: `cuda_backend.zig:27  pub fn physical`.
#[must_use]
pub fn physical(context: usize) -> usize {
    context
        .saturating_add(RESERVE)
        .clamp(ROUND_ROWS as usize, config::MAX_CONTEXT)
}

/// A prompt and its reply fit `positions` with the verify reserve left over.
///
/// Upstream: `cuda_backend.zig:31  pub fn fits`.
#[must_use]
pub fn fits(positions: usize, prompt: usize, reply: usize) -> bool {
    prompt <= positions
        && reply <= positions - prompt
        && RESERVE <= positions - prompt - reply
}

/// A slot's share of the backend's slot buffers: its last row's logits, then
/// its rule.
///
/// Upstream: `cuda_backend.zig:67  Ripple.slotStride`.
#[must_use]
pub fn slot_stride(vocab: usize) -> usize {
    align_up(vocab * 2, 256) + 256
}

/// The device bytes init allocates for `slots` slots, beside the model's
/// caches.
///
/// Upstream: `cuda_backend.zig:72  Ripple.openBytes`.
#[must_use]
pub fn open_bytes(vocab: usize, slots: usize) -> usize {
    (RING + ROUND_ROWS as usize) * 4
        + ROUND_ROWS as usize * 16
        + WORD_ROWS * LOGPROB_WORDS * 4
        + crate::cuda_model::HEAD_ROWS * 4
        + slots * slot_stride(vocab)
}

/// The round loop's facts the host checks read (`exact_width`, `batch_rows`,
/// `max_streams`).
///
/// Upstream: `cuda_backend.zig:100  Ripple.facts`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Facts {
    pub exact_width: u32,
    pub batch_rows: u32,
    pub max_streams: u32,
    pub hidden_rows: bool,
    pub copy_drafts: bool,
    pub mtp: bool,
    pub gpu_tokens: bool,
}

impl Facts {
    /// Facts for a model with `round_rows` rows and `slots` cache slots.
    #[must_use]
    pub fn of(round_rows: usize, slots: usize) -> Facts {
        Facts {
            exact_width: (MAX_WINDOW as usize).min(round_rows) as u32,
            batch_rows: round_rows as u32,
            max_streams: slots.min(round_rows) as u32,
            hidden_rows: true,
            copy_drafts: true,
            mtp: false,
            gpu_tokens: false,
        }
    }
}

fn align_up(n: usize, a: usize) -> usize {
    n.div_ceil(a) * a
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `cuda_backend.zig:439  test "ricursive cuda backend: the verify reserve past a reply; positions opened for a context"`.
    #[test]
    fn ricursive_cuda_backend_the_verify_reserve_past_a_reply_positions_opened_for_a_context() {
        assert!(fits(32784, 30000, 2768));
        assert!(fits(32784, 32784 - RESERVE - 1, 1));
        assert!(!fits(32784, 32784 - RESERVE, 1));
        assert!(!fits(32784, 32785, 0));
        assert_eq!(physical(32768), 32768 + RESERVE);
        assert!(fits(physical(32768), 32000, 768));
        assert_eq!(physical(262144), 262144);
        assert_eq!(physical(1), ROUND_ROWS as usize);
    }

    /// Upstream: `cuda_backend.zig:450  test "ricursive cuda backend: windows of 16 rows, a stream a slot, rows a round"`.
    #[test]
    fn ricursive_cuda_backend_windows_of_16_rows_a_stream_a_slot_rows_a_round() {
        let f = Facts::of(ROUND_ROWS as usize, 6);
        assert_eq!(f.exact_width, 16);
        assert_eq!(f.max_streams, 6);
        assert_eq!(f.batch_rows, 128);
        assert!(f.hidden_rows && f.copy_drafts && !f.mtp && !f.gpu_tokens);
        assert!(slot_stride(100352) >= 100352 * 2 + 256);
        let bytes = open_bytes(100352, 2);
        assert_eq!(bytes % 4, 0);
        // logprob words use the round rows' count
        assert!(bytes > 2 * slot_stride(100352));
    }
}
