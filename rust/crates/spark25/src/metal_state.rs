//! Spark2.5 on Metal: a stream's caches (sliding layers: a ring; full layers: every
//! position), and a window's scratch bytes.
//!
//! Port of `zig/src/families/spark25/metal_state.zig` (171 lines, host byte
//! accounting: constants, `fullSlots`, `fullChunk`, `cacheBytes`, `scratchBytes`).

use crate::config::{full, Geometry, SPARK4B, VOCAB, WINDOW};

/// Rows one stream's decode window takes at most (a verify window: the pending token
/// and its drafts).
pub const WINDOW_ROWS: usize = 16;
/// Rows a shared decode forward takes at most (several streams' windows, row kernels);
/// more take the prompt path.
pub const BATCH_ROWS: usize = 32;
/// Rows a prompt chunk takes at most.
pub const PROMPT_ROWS: usize = 2048;

/// The fused projection's rows: q, k, v, the gate a head, and zero rows to a whole 64
/// (the prompt matmul's tile).
#[must_use]
pub fn qkvg_rows(geo: Geometry) -> usize {
    geo.qkvg_width().next_multiple_of(64)
}

/// The gate's first column in a fused projection row.
#[must_use]
pub fn gate_col(geo: Geometry) -> usize {
    geo.query_width() + 2 * geo.kv_width()
}

/// Ring slots of a sliding layer: its window and one more prompt chunk, to a multiple
/// of 64 (no key block wraps).
#[must_use]
pub fn sliding_ring() -> usize {
    (WINDOW + PROMPT_ROWS).next_multiple_of(64)
}

/// Slots of a full layer for `capacity` positions: whole 64-key blocks, so a block's
/// reads stay in the layer.
/// Upstream: `metal_state.zig:23  pub fn fullSlots`.
#[must_use]
pub fn full_slots(capacity: usize) -> usize {
    capacity.next_multiple_of(64)
}

/// Keys a decode attention block takes: a run of positions, at the same absolute place
/// for every row.
pub const SLIDING_CHUNK: usize = 16;

/// A full layer's block for a stream of `capacity`: at most 512 blocks at capacity,
/// 32 to 2,048 keys each.
/// Upstream: `metal_state.zig:30  pub fn fullChunk`.
#[must_use]
pub fn full_chunk(capacity: usize) -> usize {
    let chunks = capacity.div_ceil(512).max(1);
    let pow2 = chunks.next_power_of_two().max(1);
    pow2.clamp(32, 2048)
}

/// Partials a decode row's head holds at most: a full layer's blocks at capacity (or
/// a sliding window's), and more.
pub const MAX_BLOCKS: usize = 544;
/// The longest stream the full layers' blocks reach (512 of 2,048 keys).
pub const MAX_CAPACITY: usize = 512 * 2048;

/// Bytes a stream of `capacity` positions holds in caches.
/// Upstream: `metal_state.zig:41  pub fn cacheBytes`.
#[must_use]
pub fn cache_bytes(capacity: usize) -> usize {
    let geo = SPARK4B;
    let kv_bytes = geo.kv_width() * 2 * 2;
    let mut total = VOCAB * 2;
    for i in 0..geo.layers {
        total += (if full(i) {
            full_slots(capacity)
        } else {
            sliding_ring()
        }) * kv_bytes;
    }
    total
}

/// Bytes of each Scratch buffer for `rows` rows at once, in `FIELDS` order.
/// Upstream: `metal_state.zig:139  fn sizes`.
#[must_use]
pub fn scratch_sizes(rows: usize) -> [usize; 15] {
    let geo = SPARK4B;
    let r = rows;
    let prompt = rows > BATCH_ROWS;
    let h = geo.hidden;
    let qw = r * geo.query_width() * 2;
    let widest = h.max(geo.intermediate).max(geo.query_width());
    let partials = r.min(WINDOW_ROWS) * geo.query_heads * MAX_BLOCKS * 4;
    [
        r * 4,
        r * h * 4,
        r * h * 2,
        r * qkvg_rows(geo) * 2,
        qw,
        qw,
        qw,
        r * h * 2,
        r * 2 * geo.intermediate * 2,
        r * geo.intermediate * 2,
        if prompt { r * widest / 32 * 4 } else { 16 },
        r.min(BATCH_ROWS) * VOCAB * 2,
        if prompt { 16 } else { partials },
        if prompt { 16 } else { partials },
        if prompt { 16 } else { partials * crate::config::HEAD_DIM },
    ]
}

/// Bytes a Scratch for `rows` rows holds.
/// Upstream: `metal_state.zig:152  pub fn scratchBytes`.
#[must_use]
pub fn scratch_bytes(rows: usize) -> usize {
    scratch_sizes(rows).iter().sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors metal_state.zig:163 "spark metal state: the fused rows, the ring and a
    /// stream's caches".
    #[test]
    fn fused_rows_ring_and_stream_caches() {
        assert_eq!(qkvg_rows(SPARK4B), 6208);
        assert_eq!(gate_col(SPARK4B), 6144);
        assert_eq!(sliding_ring(), 2560);
        assert_eq!(
            cache_bytes(4096),
            VOCAB * 2 + (27 * 2560 + 9 * 4096) * 4096
        );
        assert!(MAX_CAPACITY.div_ceil(full_chunk(MAX_CAPACITY)) <= 512);
        assert_eq!(full_chunk(4096), 32);
        assert!(scratch_bytes(1) > 0 && scratch_bytes(2048) > scratch_bytes(1));
    }
}
