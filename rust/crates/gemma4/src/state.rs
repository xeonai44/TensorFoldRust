//! Gemma 4 dense decode state sizing: each stream's caches (a ring a sliding
//! layer, a buffer a global one) and scratch.
//!
//! Port of `zig/src/families/gemma4/state.zig` (190 lines), the host half:
//! the window constants and the byte/slot arithmetic. The `Cache` and
//! `Scratch` records own Metal buffers and ride the Metal device tranche.

use crate::config::{self, Geometry, VOCAB, WINDOW};

/// A verify window's rows at most (the exact width), and a prompt window's
/// (the reg projection's widest) (state.zig:10).
pub const MAX_ROWS: usize = 16;
pub const PROMPT_ROWS: usize = 128;

/// Ints a row's attention meta takes: first chunk, chunks, ring, rows, first
/// new key, padding (state.zig:13).
pub const META_INTS: usize = 8;

/// Rows a prompt chunk takes (state.zig:15).
pub const CHUNK_ROWS: usize = 512;

/// A sliding layer's ring: the window plus a chunk written past it
/// (state.zig:16).
pub const RING: usize = WINDOW + CHUNK_ROWS;

/// Cache slots for layer `i`: the ring on a sliding layer, the whole
/// capacity on a global one (state.zig:106 slotsOf).
pub fn slots_of(i: usize, capacity: usize) -> usize {
    if config::global(i) { capacity } else { RING }
}

/// Bytes a stream's caches take at `capacity` (state.zig:99 cacheBytes).
pub fn cache_bytes(geo: Geometry, capacity: usize) -> u64 {
    let mut total: u64 = VOCAB as u64 * 2;
    for i in 0..geo.layers {
        total += 2
            * geo.kv_heads(i) as u64
            * slots_of(i, capacity) as u64
            * config::head_dim(i) as u64
            * 2;
    }
    total
}

/// The attention partial slots one window needs (state.zig:148, the
/// `Scratch.slots` field).
pub fn scratch_slots(geo: Geometry, capacity: usize) -> usize {
    geo.query_heads * MAX_ROWS * (capacity / 256 + 2).max((WINDOW + MAX_ROWS) / 128 + 2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{GLOBAL_DIM, SLIDING_DIM};

    fn g(layers: usize) -> Geometry {
        Geometry {
            name: "t",
            hidden: 32,
            layers,
            intermediate: 64,
            query_heads: 2,
            sliding_kv_heads: 1,
            global_kv_heads: 1,
            sliding_window: WINDOW,
            layer_input: 0,
            shared_layers: 0,
            keys_are_values: false,
        }
    }

    /// A sliding layer holds the ring whatever the capacity; a global one
    /// holds the whole capacity (state.zig:106).
    #[test]
    fn sliding_layers_hold_the_ring_and_global_ones_the_capacity() {
        assert_eq!(RING, 1536);
        assert!(!config::global(0) && config::global(5));
        assert_eq!(slots_of(0, 8), RING);
        assert_eq!(slots_of(5, 8), 8);
        assert_eq!(slots_of(0, 4096), RING);
        assert_eq!(slots_of(5, 4096), 4096);
    }

    /// The cache bytes are the logits plus each layer's two K/V buffers at
    /// its slots and head dim (state.zig:99).
    #[test]
    fn the_cache_bytes_sum_every_layer() {
        // one sliding layer: the ring, sliding dim, one kv head
        assert_eq!(
            cache_bytes(g(1), 8),
            VOCAB as u64 * 2 + 2 * RING as u64 * SLIDING_DIM as u64 * 2
        );
        // six layers: five sliding rings and the sixth (global) at capacity
        let want = VOCAB as u64 * 2
            + 5 * (2 * RING as u64 * SLIDING_DIM as u64 * 2)
            + 2 * 8 * GLOBAL_DIM as u64 * 2;
        assert_eq!(cache_bytes(g(6), 8), want);
        // the global layer's bytes follow the capacity, the rings do not
        assert_eq!(
            cache_bytes(g(6), 16) - cache_bytes(g(6), 8),
            2 * 8 * GLOBAL_DIM as u64 * 2
        );
    }

    /// The partial slots are the per-row floor until the capacity outgrows
    /// it (state.zig:148).
    #[test]
    fn the_scratch_slots_take_the_larger_term() {
        let geo = g(1);
        let rows = geo.query_heads * MAX_ROWS;
        assert_eq!(
            scratch_slots(geo, 1536),
            rows * ((WINDOW + MAX_ROWS) / 128 + 2)
        );
        assert_eq!(scratch_slots(geo, 4096), rows * (4096 / 256 + 2));
    }
}
