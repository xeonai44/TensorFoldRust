//! Per-stream conv state and KV constants, and the cache byte formulas.
//!
//! Port of `zig/src/families/lfm2_moe/state.zig` host constants and cache
//! size arithmetic. Metal buffer allocation, commit/keep copies and the scratch
//! layouts need a device and are not part of this slice.

use crate::config;

/// The two Bx rows before the next token (bf16 `[2, hidden]`).
pub const CONV_BYTES: usize = (config::CONV_TAPS - 1) * config::HIDDEN * 2;
/// Rows one stream's decode window takes at most.
pub const WINDOW_ROWS: usize = 16;
/// Rows a shared decode forward takes at most.
pub const BATCH_ROWS: usize = 32;
/// Rows a prompt attention pass takes at most: its partials are sized for these,
/// a longer chunk goes in slices.
pub const ATTN_SLICE: usize = 2048;
/// Key chunks a row's attention splits into at most (the kernel's CHUNKS), and keys a chunk (its PER).
pub const CHUNKS: usize = 32;
pub const CHUNK_KEYS: usize = 4096;
/// Positions a stream's attention holds: the partials and the merge have room
/// for `CHUNKS` chunks, no more.
pub const MAX_CONTEXT: usize = CHUNKS * CHUNK_KEYS;
/// Sub-spans a chunk, one a threadgroup for rows of up to `split_rows` (the
/// kernel's SUBS), folded by the merge.
pub const SUBS: usize = 8;
pub const SPLIT_ROWS: usize = 8;
/// Query rows a prompt attention tile (two 8-row blocks a simdgroup); rows of
/// up to `split_rows` take 8-row tiles.
pub const ATTN_ROWS: usize = 16;
/// Layers a drafter reads at most (each layer's output, hidden wide).
pub const MAX_TAPS: usize = 8;

/// Bytes of keys and values for one attention layer's cache.
///
/// Upstream: `state.zig:54  Cache.init` attention branch.
#[must_use]
pub fn attention_cache_bytes(capacity: usize) -> usize {
    capacity * config::KV_HEADS * config::HEAD_DIM * 2
}

/// Bytes a cache holds: the logits row, then every layer's conv state or
/// attention keys and values.
///
/// Upstream: `state.zig:54  Cache.init`.
#[must_use]
pub fn cache_bytes(attention: &[bool; config::LAYERS], capacity: usize) -> usize {
    let mut bytes = config::VOCAB * 2;
    for &a in attention {
        bytes += if a {
            2 * attention_cache_bytes(capacity)
        } else {
            CONV_BYTES
        };
    }
    bytes
}

/// Attention partials a scratch of `rows` holds: a prompt slice's, and a
/// recorded call's streams kept apart.
///
/// Upstream: `state.zig:226  pub fn partialCount`.
#[must_use]
pub fn partial_count(rows: usize) -> usize {
    let slice_rows = rows.min(ATTN_SLICE);
    // usize: @min with a constant narrows its type, and `most * subs` would overflow it.
    let most = rows.min(BATCH_ROWS);
    slice_rows.max(SPLIT_ROWS * SUBS).max(most * SUBS) * config::QUERY_HEADS * CHUNKS
}

/// The served window: --context, else the checkpoint's, never past
/// `MAX_CONTEXT`; `None` when --context is outside it.
///
/// Upstream: `state.zig:234  pub fn window`.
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

/// The prompt-attention chunk slice count for a window of `len` keys: chunks
/// of `CHUNK_KEYS`, at most `CHUNKS`.
#[must_use]
pub fn key_chunks(len: usize) -> usize {
    len.div_ceil(CHUNK_KEYS).clamp(1, CHUNKS)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `state.zig:240` "a shared round's 32 rows keep their attention
    /// partials apart".
    #[test]
    fn a_shared_rounds_32_rows_keep_their_attention_partials_apart() {
        // 32 rows of 8 sub-spans each, every row's 32 heads over 32 chunks; a
        // prompt chunk's rows hold more.
        assert_eq!(32 * SUBS * config::QUERY_HEADS * CHUNKS, partial_count(32));
        assert_eq!(
            SPLIT_ROWS * SUBS * config::QUERY_HEADS * CHUNKS,
            partial_count(1)
        );
        assert_eq!(2048 * config::QUERY_HEADS * CHUNKS, partial_count(2048));
    }

    /// Mirrors `state.zig:247` "the served window stays inside the attention's
    /// 131,072 positions".
    #[test]
    fn the_served_window_stays_inside_the_attentions_131_072_positions() {
        assert_eq!(MAX_CONTEXT, 131_072);
        assert_eq!(window(131_072, None), Some(131_072));
        assert_eq!(window(131_074, None), Some(131_072));
        assert_eq!(window(131_074, Some(70_000)), Some(70_000));
        assert_eq!(window(262_144, Some(131_072)), Some(131_072));
        assert_eq!(window(131_074, Some(131_073)), None);
        assert_eq!(window(8192, Some(8193)), None);
        assert_eq!(window(131_072, Some(0)), None);
    }

    /// Mirrors `state.zig:265` "a stream's cache bytes: logits and conv windows
    /// at any length, keys and values a row on attention layers".
    #[test]
    fn a_streams_cache_bytes_logits_and_conv_windows_at_any_length_keys_and_values_a_row_on_attention_layers()
     {
        let mut attention = [false; config::LAYERS];
        assert_eq!(
            config::VOCAB * 2 + config::LAYERS * CONV_BYTES,
            cache_bytes(&attention, 4096)
        );
        attention[1] = true;
        attention[3] = true;
        assert_eq!(
            2 * 2 * config::KV_HEADS * config::HEAD_DIM * 2,
            cache_bytes(&attention, 1) - cache_bytes(&attention, 0)
        );
    }

    /// Port-added: the constants match the release and the cache size grows with attention capacity.
    #[test]
    fn port_added_constants_and_cache_bytes_match_the_release() {
        assert_eq!(CONV_BYTES, 8192);
        assert_eq!(MAX_CONTEXT, 131072);
        let mut attention = [false; config::LAYERS];
        let base = cache_bytes(&attention, 64);
        assert_eq!(base, config::VOCAB * 2 + config::LAYERS * CONV_BYTES);
        attention[0] = true;
        let one = cache_bytes(&attention, 64);
        assert_eq!(one - base, 2 * attention_cache_bytes(64) - CONV_BYTES);
        assert_eq!(key_chunks(1), 1);
        assert_eq!(key_chunks(4096), 1);
        assert_eq!(key_chunks(4097), 2);
        assert_eq!(key_chunks(MAX_CONTEXT), CHUNKS);
        assert_eq!(key_chunks(MAX_CONTEXT * 2), CHUNKS);
    }
}
