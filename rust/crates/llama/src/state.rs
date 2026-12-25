//! Llama on Metal: a stream's caches (every layer holds every position), and a
//! window's or a chunk's scratch.
//!
//! Host-only subset of `zig/src/families/llama/state.zig`: the geometry and
//! byte-count helpers (lines 1-35) used by the load budget and host planning.
//! The Metal `Cache`/`Scratch` buffers stay device-bound and are documented as
//! gaps.

use crate::config::Config;

/// Rows one stream's decode window takes at most (a verify window: the
/// pending token and its drafts).
pub const WINDOW_ROWS: usize = 16;
/// Rows a shared decode forward takes at most (several streams' windows, row
/// kernels); more take the prompt path.
pub const BATCH_ROWS: usize = 32;
/// Rows a prompt chunk takes at most.
pub const PROMPT_ROWS: usize = 2048;

/// Slots of a layer for `capacity` positions: whole 64-key blocks, so a prompt
/// tile's reads stay in the layer.
///
/// Upstream: `state.zig:14  pub fn slots`.
#[must_use]
pub fn slots(capacity: usize) -> usize {
    capacity.div_ceil(64) * 64
}

/// Keys a decode attention block takes for a stream of `capacity`: at most
/// 512 blocks, 32 to 2,048 keys each.
///
/// Upstream: `state.zig:19  pub fn chunk`.
#[must_use]
pub fn chunk(capacity: usize) -> usize {
    let blocks = capacity.div_ceil(512).max(1);
    let next = blocks.next_power_of_two();
    next.clamp(32, 2048)
}

/// Partials a decode row's head holds at most: a layer's blocks at capacity,
/// and more.
pub const MAX_BLOCKS: usize = 544;
/// The longest stream the blocks reach (512 of 2,048 keys).
pub const MAX_CAPACITY: usize = 512 * 2048;

/// Bytes one position takes in one layer: its keys and values.
///
/// Upstream: `state.zig:29  pub fn kvBytes`.
#[must_use]
pub fn kv_bytes(c: &Config) -> usize {
    c.kv_width() * 2 * 2
}

/// Bytes a stream of `capacity` positions holds in caches, its logits row
/// included.
///
/// Upstream: `state.zig:33  pub fn cacheBytes`.
#[must_use]
pub fn cache_bytes(c: &Config, capacity: usize) -> usize {
    c.vocab * 2 + c.layers * slots(capacity) * kv_bytes(c)
}

/// The pure piece of a cache the snapshot planner reads: its buffer offsets,
/// slot count and layer count (upstream `Cache` keys/values, state.zig:37).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CacheShape {
    pub layers: usize,
    pub kv_width: usize,
    pub capacity: usize,
    pub layer_at: [usize; 128],
}

impl CacheShape {
    #[must_use]
    pub fn new(c: &Config, capacity: usize) -> CacheShape {
        let mut layer_at = [0usize; 128];
        let mut kv = 0usize;
        for (i, at) in layer_at.iter_mut().enumerate().take(c.layers) {
            *at = kv;
            kv += 2 * slots(capacity) * c.kv_width() * 2;
            let _ = i;
        }
        CacheShape {
            layers: c.layers,
            kv_width: c.kv_width(),
            capacity,
            layer_at,
        }
    }

    /// Upstream: `state.zig:66  Cache.keys`.
    #[must_use]
    pub fn keys(&self, l: usize) -> usize {
        self.layer_at[l]
    }

    /// Upstream: `state.zig:70  Cache.values`.
    #[must_use]
    pub fn values(&self, l: usize) -> usize {
        self.layer_at[l] + slots(self.capacity) * self.kv_width * 2
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURE: &str = include_str!("../fixtures/config.json");

    /// Mirrors state.zig:150 (host geometry half): a stream's caches on
    /// Nanbeige4.3-33B's geometry, and the decode blocks.
    #[test]
    fn llama_state_a_streams_caches_on_nanbeige4333bs_geometry_and_the_decode_blocks() {
        let c = crate::config::parse(FIXTURE.as_bytes()).unwrap();
        // 52 layers of 4,096 positions, 4 KiB a position a layer, and a logits row
        assert_eq!(166912 * 2 + 52 * 4096 * 4096, cache_bytes(&c, 4096));
        assert_eq!(208 << 10, c.layers * kv_bytes(&c));
        assert!(MAX_CAPACITY.div_ceil(chunk(MAX_CAPACITY)) <= 512);
        assert_eq!(32, chunk(4096));
        assert_eq!(1024, chunk(524288));
    }
}
