//! Host arithmetic of Kolibri-1's `lanes.Backend` request sizing: the
//! prompt/reply/verify-reserve page count and the bytes `init` allocates.
//!
//! Port of the host-only parts of `zig/src/families/kolibri1/backend.zig`
//! (`max_window` `:23`, `ring` `:25`, `pagesFor` `:43`, `pagesOf` `:48`,
//! `Kolibri.openBytes` `:76`, and the inline walk `:590`). The lane table,
//! CUDA buffers, graphs, taps and the backend vtable need a driver and are
//! not part of this slice.

use crate::context::RESERVE;
use crate::forward::{PAGE_TOKENS, ROUND_ROWS};

/// The widest window a stream verifies (upstream `max_window = limits.reserve`).
pub const MAX_WINDOW: usize = RESERVE;
/// Drawn tokens a handle names, a ring read before the round loop could wrap it.
pub const RING: usize = 1024;
/// `@sizeOf(cuda.sample.Rule)` (`zig/src/cuda/sample.zig:22`, pinned 32 bytes
/// at `:49`; the host rule is eight words: seed, inv_t, top_p, near, min_log, top_k).
pub const SAMPLE_RULE_BYTES: usize = 32;

/// Pages that hold positions `[0, positions)` (`backend.zig:48  fn pagesOf`).
///
/// Labelled adaptation: `div_ceil` saturates instead of upstream's unchecked
/// ReleaseFast arithmetic on an overflowing position count.
#[must_use]
pub fn pages_of(positions: usize) -> usize {
    positions.div_ceil(PAGE_TOKENS)
}

/// Pages a request holds at most: its prompt, its reply and the verify reserve
/// (`backend.zig:43  pub fn pagesFor`).
///
/// Labelled adaptation: `saturating_add` replaces upstream's unchecked add;
/// any realistic prompt/reply pair is identical.
#[must_use]
pub fn pages_for(prompt: usize, max_new: usize) -> usize {
    pages_of(prompt.saturating_add(max_new).saturating_add(MAX_WINDOW))
}

/// The device bytes `init` allocates: a round's logits (fp32 then bf16), the
/// token ring, per-round metadata, and each slot's last-row logits and rule
/// (`backend.zig:76  Kolibri.openBytes`).
///
/// Labelled adaptation: the rule's 32-byte size is the documented constant
/// [`SAMPLE_RULE_BYTES`] because the Rust CUDA crate does not carry the
/// `cuda.sample.Rule` `extern struct`.
#[must_use]
pub fn open_bytes(vocab: usize, slots: usize) -> usize {
    ROUND_ROWS * vocab * 6
        + (RING + ROUND_ROWS) * 4
        + ROUND_ROWS * 16
        + slots * (vocab * 4 + SAMPLE_RULE_BYTES)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `backend.zig:590`: a request holds its prompt, its reply and the
    /// verify reserve in whole pages of 512 positions.
    #[test]
    fn a_request_holds_its_prompt_its_reply_and_the_verify_reserve_in_whole_pages_of_512_positions()
    {
        assert_eq!(1, pages_for(1, 1));
        assert_eq!(1, pages_for(400, 96));
        assert_eq!(2, pages_for(400, 97));
        assert_eq!(65, pages_for(32768, 0));
    }

    /// Port-added: the openBytes formula at two geometries, the rule's 32
    /// bytes and zero slots.
    #[test]
    fn port_added_open_bytes_matches_the_device_allocation_formula() {
        // 64 * 100 * 6 + (1024 + 64) * 4 + 64 * 16 + 4 * (100 * 4 + 32)
        assert_eq!(38_400 + 4_352 + 1_024 + 1_728, open_bytes(100, 4));
        assert_eq!(45_504, open_bytes(100, 4));
        // zero slots and zero vocab still hold the token ring and round metadata
        assert_eq!((RING + ROUND_ROWS) * 4 + ROUND_ROWS * 16, open_bytes(0, 0));
        // one more vocab entry costs 64*6 in the logits plus 4 per slot
        assert_eq!(open_bytes(100, 4) + 64 * 6 + 4 * 4, open_bytes(101, 4));
    }
}
