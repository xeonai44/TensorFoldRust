//! A stream's caches (sliding layers: a ring; full layers: every position), and
//! a window's scratchs: the pure layout arithmetic.
//!
//! Port of `zig/src/families/flint/state.zig` host formulas (`slidingRing`,
//! `fullSlots`, `fullChunk`, `cacheBytes`, `fields`, `scratchBytes`). Metal
//! buffer allocation and the `Cache`/`Scratch` handles need a device and are not
//! part of this slice.

use crate::config::Config;

/// Rows one stream's decode window takes at most (a verify window: the pending token and its drafts).
pub const WINDOW_ROWS: usize = 16;
/// Rows a shared decode forward takes at most (several streams' windows, row kernels); more take the prompt path.
pub const BATCH_ROWS: usize = 32;
/// Rows a prompt chunk takes at most: each expert's weights are read once a chunk.
pub const PROMPT_ROWS: usize = 2048;

/// Ring slots of a sliding layer: its window and one more prompt chunk, to a
/// multiple of 64 (no key block wraps).
///
/// Upstream: `state.zig:14  pub fn slidingRing`.
#[must_use]
pub fn sliding_ring(c: &Config) -> usize {
    align_up(c.window as usize + PROMPT_ROWS, 64)
}

/// Slots of a full layer for `capacity` positions: whole 64-key blocks, so a
/// block's reads stay in the layer.
///
/// Upstream: `state.zig:19  pub fn fullSlots`.
#[must_use]
pub fn full_slots(capacity: usize) -> usize {
    align_up(capacity, 64)
}

/// Keys a decode attention block takes: a run of positions, at the same absolute
/// place for every row.
pub const SLIDING_CHUNK: usize = 16;

/// A full layer's block for a stream of `capacity`: about 512 blocks at
/// capacity, 32 to 512 keys each.
///
/// Upstream: `state.zig:26  pub fn fullChunk`.
#[must_use]
pub fn full_chunk(capacity: usize) -> usize {
    let n = capacity.div_ceil(512).max(1);
    n.next_power_of_two().clamp(32, 512)
}

/// Partials a decode row's head holds at most: a full layer's blocks at
/// capacity (or a sliding window's), and more.
pub const MAX_BLOCKS: usize = 544;

fn align_up(n: usize, a: usize) -> usize {
    n.div_ceil(a) * a
}

/// Bytes a stream of `capacity` positions holds in caches.
///
/// Upstream: `state.zig:33  pub fn cacheBytes`.
#[must_use]
pub fn cache_bytes(c: &Config, capacity: usize) -> usize {
    let mut total: usize = c.vocab as usize * 2;
    let kv: usize = c.kv_width() as usize * 2 * 2;
    for l in &c.layer[..c.layers as usize] {
        total += (if l.kind == crate::config::Kind::Sliding {
            sliding_ring(c)
        } else {
            full_slots(capacity)
        }) * kv;
    }
    total
}

/// Upstream: `state.zig:96  const fields`.
pub const FIELDS: [&str; 25] = [
    "ids",
    "resid",
    "x",
    "q",
    "qn",
    "o",
    "y",
    "shared",
    "gate",
    "act",
    "eg",
    "eu",
    "ea",
    "ey",
    "logits32",
    "pick",
    "wts",
    "xs",
    "sums",
    "offsets",
    "order",
    "logits_all",
    "pm",
    "pl",
    "po",
];

/// Bytes of each Scratch buffer for `rows` rows at once, in `FIELDS` order.
///
/// Upstream: `state.zig:99  fn sizes`.
fn sizes(c: &Config, rows: usize) -> [usize; 25] {
    let r = rows;
    let prompt = rows > BATCH_ROWS;
    let h = c.hidden as usize;
    let slots = r * c.topk as usize;
    let qw = r * c.heads as usize * c.head_dim as usize * 2;
    let qkv: usize = (c.heads as usize + 2 * c.kv_heads as usize) * c.head_dim as usize;
    let widest: usize = h
        .max(c.intermediate as usize)
        .max(c.heads as usize * c.head_dim as usize);
    let partials = r.min(WINDOW_ROWS) * c.heads as usize * MAX_BLOCKS * 4;
    let sums = if prompt {
        (r * widest).max(slots * h.max(c.moe_intermediate as usize)) / 32 * 4
    } else {
        16
    };
    [
        r * 4,
        r * h * 4,
        r * h * 2,
        r * qkv * 2,
        qw,
        qw,
        r * h * 2,
        r * h * 2,
        r * 2 * c.intermediate as usize * 2,
        r * c.intermediate as usize * 2,
        slots * c.moe_intermediate as usize * 2,
        slots * c.moe_intermediate as usize * 2,
        slots * c.moe_intermediate as usize * 2,
        slots * h * 2,
        r * c.experts as usize * 4,
        slots * 4,
        slots * 4,
        if prompt { slots * h * 2 } else { 16 },
        sums,
        c.experts as usize * 4,
        slots * 4,
        r.min(BATCH_ROWS) * c.vocab as usize * 2,
        if prompt { 16 } else { partials },
        if prompt { 16 } else { partials },
        if prompt { 16 } else { partials * c.head_dim as usize },
    ]
}

/// Bytes a Scratch for `rows` rows holds, its router buffers included.
///
/// Upstream: `state.zig:120  pub fn scratchBytes`.
#[must_use]
pub fn scratch_bytes(c: &Config, rows: usize) -> usize {
    sizes(c, rows).iter().sum()
}

/// The fields' byte sizes for `rows` rows (port-added access to `sizes`).
#[must_use]
pub fn scratch_sizes(c: &Config, rows: usize) -> [usize; 25] {
    sizes(c, rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config;

    fn config() -> Config {
        config::parse(include_str!("../fixtures/config_fixture.json")).unwrap()
    }

    /// Port-added: the formulas match the release's geometry and grow by rows.
    #[test]
    fn port_added_cache_and_scratch_layout_match_the_release_geometry() {
        let c = config();
        assert_eq!(sliding_ring(&c), 2624); // 513 + 2048 = 2561 -> 2624
        assert_eq!(full_slots(1000), 1024);
        assert_eq!(full_chunk(262144), 512);
        assert_eq!(full_chunk(16384), 32);
        assert_eq!(full_chunk(100000), 256);
        // 14 full layers of capacity + 35 sliding rings, 512*4 bytes a slot, plus 2 bytes a vocab row
        let want = c.vocab as usize * 2 + (14 * 1024 + 35 * 2624) * 512 * 4;
        assert_eq!(cache_bytes(&c, 1000), want);
        assert!(scratch_bytes(&c, PROMPT_ROWS) > scratch_bytes(&c, BATCH_ROWS));
        assert_eq!(scratch_sizes(&c, BATCH_ROWS).len(), FIELDS.len());
        // prompt scratch carries fp32 partials per pick slot and a prompt-sized sums buffer
        assert!(scratch_sizes(&c, PROMPT_ROWS)[18] > 16);
    }
}
