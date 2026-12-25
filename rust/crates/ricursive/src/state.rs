//! Ripple on Metal: a stream's caches (global layers hold every position,
//! sliding layers a ring) and the scratch: the pure layout arithmetic.
//!
//! Port of the host formulas of `zig/src/families/ricursive/state.zig`
//! (`slots`, `ring`, `chunk`, `kvBytes`, `layerSlots`, `cacheBytes`, `fields`,
//! `scratchBytes`). Metal buffer allocation and the Cache/Scratch handles need a
//! device and are not part of this slice.

use crate::config::{self, Config};

/// Rows one stream's decode window takes at most (a verify window: the pending token and its drafts).
pub const WINDOW_ROWS: usize = 16;
/// Rows a shared decode forward takes at most (several streams' windows, row kernels); more take the prompt path.
pub const BATCH_ROWS: usize = 32;
/// Rows a prompt chunk takes at most.
pub const PROMPT_ROWS: usize = 2048;
/// Keys a sliding layer's decode attention block takes: its window spans a handful of blocks.
pub const RING_CHUNK: usize = 128;

/// Slots of a global layer for `capacity` positions: whole 64-key blocks, so a
/// prompt tile's reads stay in the layer.
///
/// Upstream: `state.zig:17  pub fn slots`.
#[must_use]
pub fn slots(capacity: usize) -> usize {
    capacity.div_ceil(64) * 64
}

/// Slots of a sliding layer: a chunk's rows and the window behind its first row,
/// in whole 128-key blocks.
///
/// Upstream: `state.zig:22  pub fn ring`.
#[must_use]
pub fn ring(c: &Config, capacity: usize) -> usize {
    slots(capacity).min((c.window - 1 + PROMPT_ROWS).div_ceil(RING_CHUNK) * RING_CHUNK)
}

/// Keys a global layer's decode attention block takes for a stream of
/// `capacity`: at most 512 blocks, 32 to 2,048 keys.
///
/// Upstream: `state.zig:27  pub fn chunk`.
#[must_use]
pub fn chunk(capacity: usize) -> usize {
    let n = capacity.div_ceil(512).max(1);
    n.next_power_of_two().clamp(32, 2048)
}

/// Partials a decode row's head holds at most: a layer's blocks at capacity, and more.
pub const MAX_BLOCKS: usize = 544;
/// The longest stream the blocks reach (512 of 2,048 keys).
pub const MAX_CAPACITY: usize = 512 * 2048;

/// Bytes one position takes in one layer: its keys and values.
///
/// Upstream: `state.zig:35  pub fn kvBytes`.
#[must_use]
pub fn kv_bytes(c: &Config) -> usize {
    c.kv_width() * 2 * 2
}

/// Slots layer `l` holds for a stream of `capacity`.
///
/// Upstream: `state.zig:40  pub fn layerSlots`.
#[must_use]
pub fn layer_slots(c: &Config, l: usize, capacity: usize) -> usize {
    if c.global[l] {
        slots(capacity)
    } else {
        ring(c, capacity)
    }
}

/// Bytes a stream of `capacity` positions holds in caches, its logits row included.
///
/// Upstream: `state.zig:45  pub fn cacheBytes`.
#[must_use]
pub fn cache_bytes(c: &Config, capacity: usize) -> usize {
    let mut total = c.vocab * 2;
    for l in 0..c.layers {
        total += layer_slots(c, l, capacity) * kv_bytes(c);
    }
    total
}

/// Upstream: `state.zig:113  const fields`.
pub const FIELDS: [&str; 17] = [
    "ids", "resid", "v0", "x", "vx", "q", "g", "qn", "att", "y", "gu", "act", "logits_all",
    "pm", "pl", "po", "wq",
];

/// Bytes of each Scratch buffer for `rows` rows at once, in `FIELDS` order.
///
/// Upstream: `state.zig:116  fn sizes`.
#[must_use]
pub fn scratch_sizes(c: &Config, rows: usize) -> [usize; 17] {
    let r = rows;
    let prompt = rows > BATCH_ROWS;
    let hb = r * c.hidden * 2;
    let qw = r * c.query_width() * 2;
    let partials = r.min(WINDOW_ROWS) * c.heads * MAX_BLOCKS * 4;
    [
        r * 4,
        hb,
        hb,
        hb,
        hb,
        r * c.qkv_width() * 2,
        qw,
        qw,
        qw,
        hb,
        r * 2 * c.intermediate * 2,
        r * c.intermediate * 2,
        r.min(BATCH_ROWS) * c.vocab * 2,
        if prompt { 16 } else { partials },
        if prompt { 16 } else { partials },
        if prompt {
            16
        } else {
            partials * config::HEAD_DIM
        },
        if prompt && c.fp4_mlp {
            c.intermediate * c.hidden * 2
        } else {
            16
        },
    ]
}

/// Bytes a Scratch for `rows` rows holds.
///
/// Upstream: `state.zig:137  pub fn scratchBytes`.
#[must_use]
pub fn scratch_bytes(c: &Config, rows: usize) -> usize {
    scratch_sizes(c, rows).iter().sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `state.zig:171  test "ricursive state: global layers hold every position, sliding layers a ring of 3,072"`.
    #[test]
    fn ricursive_state_global_layers_hold_every_position_sliding_layers_a_ring_of_3072() {
        let c = crate::config::parse(crate::config::FIXTURE).unwrap();
        assert_eq!(ring(&c, 262144), 3072);
        assert_eq!(ring(&c, 100), 128);
        assert_eq!(kv_bytes(&c), 4096);
        // 16 global layers of 262,144 positions, 64 sliding layers of 3,072, 4 KiB a position a layer, and a logits row
        assert_eq!(
            cache_bytes(&c, 262144),
            100352 * 2 + (16 * 262144 + 64 * 3072) * 4096
        );
        assert!(ring(&c, MAX_CAPACITY) % RING_CHUNK == 0);
        assert!(ring(&c, MAX_CAPACITY) >= c.window - 1 + PROMPT_ROWS);
        assert!(MAX_CAPACITY.div_ceil(chunk(MAX_CAPACITY)) <= 512);
        assert!(scratch_bytes(&c, PROMPT_ROWS) > scratch_bytes(&c, BATCH_ROWS));
        assert_eq!(scratch_sizes(&c, BATCH_ROWS).len(), FIELDS.len());
    }
}
