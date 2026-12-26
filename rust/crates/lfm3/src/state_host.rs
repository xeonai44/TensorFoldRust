//! LFM3 per-stream context and storage geometry: the checkpoint window, the
//! convolution history, and a cache's byte count.
//!
//! Port of the host constants and functions of `zig/src/families/lfm3/state.zig`
//! (lines 6-16, 203-215). The Metal `Storage`, `Cache` and `Scratch` types and
//! the device-backed keep/restore test (`state.zig:246`) need a Metal device and
//! are not part of this slice.

use crate::config::{LayerType, CONV_TAPS, HEAD_DIM, HIDDEN, KV_HEADS, LAYERS, VOCAB};

/// The six Bx rows before the next token (bf16 [6, hidden]).
pub const CONV_BYTES: usize = (CONV_TAPS - 1) * HIDDEN * 2;
pub const WINDOW_ROWS: usize = 16;
pub const BATCH_ROWS: usize = 32;
/// Rows a prompt attention pass takes at most: its partials are sized for these,
/// a longer chunk goes in slices.
pub const ATTN_SLICE: usize = 64;
/// Key chunks a row's attention splits into at most (the kernel's CHUNKS), and
/// keys a chunk (its PER).
pub const CHUNKS: usize = 64;
pub const CHUNK_KEYS: usize = 4096;
/// Positions a stream's attention holds: the partials and the merge have room
/// for `chunks` chunks, no more.
pub const MAX_CONTEXT: usize = CHUNKS * CHUNK_KEYS;

/// The served window: --context, else the checkpoint's, never past
/// `MAX_CONTEXT`; `None` when --context is outside it.
/// Upstream: `state.zig:204  pub fn window`.
#[must_use]
pub fn window(checkpoint: usize, requested: Option<i64>) -> Option<usize> {
    let most = checkpoint.min(MAX_CONTEXT);
    let Some(w) = requested else {
        return Some(most);
    };
    if w >= 1 && w <= most as i64 {
        usize::try_from(w).ok()
    } else {
        None
    }
}

/// Bytes a stream's cache takes: fixed convolution history, full-addressed KV
/// and the current logits.
/// Upstream: `state.zig:211  pub fn cacheBytes`.
#[must_use]
pub fn cache_bytes(layer_types: &[LayerType; LAYERS], capacity: usize) -> u64 {
    let mut bytes = (VOCAB * 2) as u64;
    for &kind in layer_types {
        bytes += if kind != LayerType::Conv {
            (2 * capacity * KV_HEADS * HEAD_DIM * 2) as u64
        } else {
            CONV_BYTES as u64
        };
    }
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::SCHEDULE;

    /// Mirrors state.zig:217 "LFM3 context and storage retain the full and sliding
    /// layers at the checkpoint window".
    #[test]
    fn context_and_storage_retain_full_and_sliding_layers_at_the_checkpoint_window() {
        assert_eq!(MAX_CONTEXT, 262144);
        assert_eq!(window(262144, None), Some(262144));
        assert_eq!(window(128000, None), Some(128000));
        assert_eq!(window(262144, Some(262145)), None);
        assert_eq!(window(128000, Some(0)), None);
        assert_eq!(CONV_BYTES, 24576);
        assert_eq!(
            cache_bytes(&SCHEDULE, 1) - cache_bytes(&SCHEDULE, 0),
            (11 * 2 * KV_HEADS * HEAD_DIM * 2) as u64
        );
    }
}
