//! A stream's caches (every layer's keys, values and index keys by position),
//! and a window's scratch.
//!
//! Port of `zig/src/families/minimax_m3/state.zig` (209 lines): the cache and
//! scratch byte formulas and layouts. Metal buffer allocation, residency
//! follow hooks and device copies need a device and stay gaps.

use crate::config::{self, Config};

/// Rows one stream's decode window takes at most (a verify window: the pending
/// token and its drafts).
///
/// Upstream: `state.zig:7  pub const window_rows`.
pub const WINDOW_ROWS: usize = 16;
/// Rows a shared decode forward takes at most (several streams' windows, row
/// kernels); more take the prompt path.
///
/// Upstream: `state.zig:9  pub const batch_rows`.
pub const BATCH_ROWS: usize = 32;
/// Rows a prompt chunk takes at most: each expert's weights are read once a
/// chunk.
///
/// Upstream: `state.zig:11  pub const prompt_rows`.
pub const PROMPT_ROWS: usize = 4096;

/// Slots of a layer for `capacity` positions: whole index blocks, so a block's
/// reads stay in the layer.
///
/// Upstream: `state.zig:14  pub fn slots`.
#[must_use]
pub fn slots(c: &Config, capacity: usize) -> usize {
    let block = c.block as usize;
    capacity.next_multiple_of(block)
}

/// Bytes of one position in one layer: its bf16 key and value heads, and its
/// bf16 index key.
///
/// Upstream: `state.zig:19  pub fn rowBytes`.
#[must_use]
pub fn row_bytes(c: &Config) -> usize {
    (c.kv_width() as usize * 2 + c.index_dim as usize) * 2
}

/// Bytes a stream of `capacity` positions holds in caches.
///
/// Upstream: `state.zig:24  pub fn cacheBytes`.
#[must_use]
pub fn cache_bytes(c: &Config, capacity: usize) -> usize {
    c.vocab as usize * 2
        + c.layers as usize * slots(c, capacity) * row_bytes(c)
}

/// A cache's host layout: each layer's byte offset in the kv buffer, its
/// capacity and its filled length.
///
/// Upstream: `state.zig:31  pub const Cache` (the offset fields).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CacheLayout {
    pub layer_at: [usize; config::MAX_LAYERS],
    pub capacity: usize,
    pub len: usize,
}

impl CacheLayout {
    /// A cache for `capacity` positions: whole index blocks a layer, every
    /// layer's keys, values then index keys at `layer_at`.
    ///
    /// Upstream: `state.zig:53  Cache.init`.
    #[must_use]
    pub fn new(c: &Config, capacity: usize) -> CacheLayout {
        let per = slots(c, capacity) * row_bytes(c);
        let mut layer_at = [0usize; config::MAX_LAYERS];
        for (i, at) in layer_at.iter_mut().enumerate().take(c.layers as usize) {
            *at = i * per;
        }
        CacheLayout {
            layer_at,
            capacity,
            len: 0,
        }
    }

    /// Upstream: `state.zig:62  pub fn keys`.
    #[must_use]
    pub fn keys(&self, l: usize) -> usize {
        self.layer_at[l]
    }

    /// Upstream: `state.zig:66  pub fn values`.
    #[must_use]
    pub fn values(&self, c: &Config, l: usize) -> usize {
        self.layer_at[l] + slots(c, self.capacity) * c.kv_width() as usize * 2
    }

    /// Upstream: `state.zig:70  pub fn indexKeys`.
    #[must_use]
    pub fn index_keys(&self, c: &Config, l: usize) -> usize {
        self.layer_at[l] + slots(c, self.capacity) * c.kv_width() as usize * 2 * 2
    }
}

/// The prompt scratch's buffer names, in `sizes` order.
///
/// Upstream: `state.zig:80  pub const fields`.
pub const FIELDS: [&str; 30] = [
    "ids", "resid", "x", "q", "qn", "iq", "o", "y", "shared", "gate", "act", "egu", "ea", "ey",
    "logits32", "pick", "wts", "xs", "sums", "offsets", "order", "logits_all", "pm", "pl", "po",
    "scores", "sel", "bits", "groups", "members",
];

/// A prompt scratch's buffers in another's memory, never live at once (each
/// host is dead before its guest is written).
///
/// Upstream: `state.zig:83  const shares`.
pub const SHARES: [(&str, &str); 6] = [
    ("gate", "egu"),
    ("act", "ea"),
    ("ey", "xs"),
    ("scores", "xs"),
    ("shared", "o"),
    ("y", "qn"),
];

/// Whether `field` is the sharing half of a prompt scratch's pair.
///
/// Upstream: `state.zig:85  fn shared`.
#[must_use]
pub fn shared(field: &str) -> bool {
    SHARES.iter().any(|(host, _)| *host == field)
}

/// The position of `field` in [`FIELDS`].
///
/// Upstream: `state.zig:90  fn index`.
fn index(field: &str) -> Option<usize> {
    FIELDS.iter().position(|g| *g == field)
}

/// Bitmap words of a row's selected blocks: the model's whole window (the
/// prompt attention is compiled for it).
///
/// Upstream: `state.zig:96  pub fn selWords`.
#[must_use]
pub fn sel_words(c: &Config) -> usize {
    c.blocks(c.context as usize).div_ceil(32)
}

/// Bytes of each Scratch buffer for `rows` rows at once over at most `context`
/// positions, in [`FIELDS`] order.
///
/// Upstream: `state.zig:101  fn sizes`.
///
/// # Panics
/// Never in practice: the field names in [`SHARES`] are all in [`FIELDS`].
#[must_use]
pub fn scratch_sizes(c: &Config, rows: usize, context: usize) -> [usize; 30] {
    let r: usize = rows;
    let prompt = rows > BATCH_ROWS;
    let h: usize = c.hidden as usize;
    let slots_ = r * c.topk as usize;
    let qw = r * c.heads as usize * c.head_dim as usize * 2;
    let inter: usize = (c.dense_intermediate as usize).max(c.shared_intermediate as usize);
    // a prompt chunk's fp32 group sums: groups of 32 at the finest, over the
    // widest input a projection reads
    let widest: usize = h
        .max(inter)
        .max(c.heads as usize * c.head_dim as usize);
    let decode = r.min(BATCH_ROWS);
    let partials = decode * c.heads as usize * c.topk_blocks as usize * 4 * 4;
    let widest_slots = h.max(c.moe_intermediate as usize);
    let sums = if prompt {
        (r * widest).max(slots_ * widest_slots) / 32 * 4
    } else {
        16
    };
    let nb = c.blocks(context);
    let sel_rows = r * c.kv_heads as usize;
    let index_heads = c.index_heads as usize;
    let index_dim = c.index_dim as usize;
    let moe_inter = c.moe_intermediate as usize;
    let mut out: [usize; 30] = [
        r * 4,
        r * h * 4,
        r * h * 2,
        r * c.qkv_rows() as usize * 2,
        qw,
        (r + 32) * index_heads * index_dim * 2,
        qw,
        r * h * 2,
        r * h * 2,
        r * 2 * inter * 2,
        r * inter * 2,
        slots_ * 2 * moe_inter * 2,
        slots_ * moe_inter * 2,
        slots_ * h * 2,
        r * c.experts as usize * 4,
        slots_ * 4,
        slots_ * 4,
        if prompt { slots_ * h * 2 } else { 16 },
        sums,
        c.experts as usize * 4,
        slots_ * 4,
        decode * c.vocab as usize * 2,
        if prompt { 16 } else { partials },
        if prompt { 16 } else { partials },
        if prompt {
            16
        } else {
            partials * c.head_dim as usize
        },
        sel_rows * nb * 4,
        sel_rows * c.topk_blocks as usize * 4,
        if r > WINDOW_ROWS {
            sel_rows * sel_words(c) * 4
        } else {
            16
        },
        (1 + 2 * slots_) * 4,
        slots_ * 4,
    ];
    if prompt {
        for (host, guest) in SHARES {
            let gi = index(guest).expect("share guest is a scratch field");
            let hi = index(host).expect("share host is a scratch field");
            out[gi] = out[gi].max(out[hi]);
            out[hi] = 0;
        }
    }
    out
}

/// Bytes a Scratch for `rows` rows over `context` positions holds.
///
/// Upstream: `state.zig:131  pub fn scratchBytes`.
#[must_use]
pub fn scratch_bytes(c: &Config, rows: usize, context: usize) -> usize {
    scratch_sizes(c, rows, context).into_iter().sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config;

    /// Mirrors state.zig:204: a position's bytes in every layer, slots by whole
    /// blocks.
    #[test]
    fn a_positions_bytes_in_every_layer_slots_by_whole_blocks() {
        let c = config::Config::default();
        assert_eq!(row_bytes(&c), 2304);
        assert_eq!(slots(&c, 129), 256);
        assert_eq!(
            cache_bytes(&c, 100),
            200_064 * 2 + 60 * 128 * 2304
        );
    }

    /// Port-added: a layer's keys, values and index keys sit back to back and
    /// cover exactly one slot row in every layer.
    #[test]
    fn port_added_cache_layout_packs_keys_values_and_index_keys_per_layer() {
        let c = config::Config::default();
        let cache = CacheLayout::new(&c, 100);
        assert_eq!(cache.keys(0), 0);
        assert_eq!(cache.values(&c, 0), 128 * 512 * 2);
        assert_eq!(cache.index_keys(&c, 0), 128 * 512 * 2 * 2);
        for l in 0..c.layers as usize {
            assert_eq!(
                cache.values(&c, l) - cache.keys(l),
                slots(&c, 100) * c.kv_width() as usize * 2
            );
            assert_eq!(
                cache.index_keys(&c, l) - cache.values(&c, l),
                slots(&c, 100) * c.kv_width() as usize * 2
            );
            let per = slots(&c, 100) * row_bytes(&c);
            assert_eq!(cache.keys(l), l * per);
            assert_eq!(
                cache.index_keys(&c, l) + slots(&c, 100) * c.index_dim as usize * 2 - cache.keys(l),
                per
            );
        }
        assert_eq!(cache.len, 0);
        assert_eq!(cache.capacity, 100);
    }

    /// Port-added: field names and share pairs line up; the bitmap words follow
    /// the fixture's context; a prompt scratch shares its hosts' memory.
    #[test]
    fn port_added_fields_shares_and_scratch_sizes_follow_upstream() {
        const FIXTURE: &str = include_str!("../fixtures/config_fixture.json");
        let c = config::parse(FIXTURE.as_bytes()).expect("the release");
        assert_eq!(FIELDS.len(), 30);
        for (host, guest) in SHARES {
            assert!(index(host).is_some());
            assert!(index(guest).is_some());
            assert!(shared(host));
            assert!(!shared(guest));
        }
        assert_eq!(sel_words(&c), c.blocks(c.context as usize).div_ceil(32));
        let decode = scratch_sizes(&c, BATCH_ROWS, 100);
        let prompt = scratch_sizes(&c, BATCH_ROWS + 1, 100);
        for (i, name) in FIELDS.iter().enumerate() {
            if shared(name) {
                assert_eq!(prompt[i], 0, "{name} is the sharing host");
            } else {
                assert!(prompt[i] >= 16, "{name} has room");
            }
        }
        // the shared guest holds at least the union of both sizes
        for (host, guest) in SHARES {
            let hi = index(host).expect("host");
            let gi = index(guest).expect("guest");
            assert!(prompt[gi] >= decode[hi].max(decode[gi]));
        }
        let small = scratch_sizes(&c, 8, 100);
        assert_eq!(
            small[22],
            8 * c.heads as usize * c.topk_blocks as usize * 4 * 4
        );
        assert_eq!(small[27], 16);
        let wide = scratch_sizes(&c, 17, 100);
        assert_eq!(
            wide[27],
            17 * c.kv_heads as usize * sel_words(&c) * 4
        );
        assert_eq!(
            wide[10],
            17 * c.dense_intermediate.max(c.shared_intermediate) as usize * 2
        );
        assert_eq!(
            scratch_bytes(&c, 8, 100),
            scratch_sizes(&c, 8, 100).into_iter().sum::<usize>()
        );
        assert_eq!(
            scratch_bytes(&c, BATCH_ROWS, 100),
            decode.into_iter().sum::<usize>()
        );
    }
}
