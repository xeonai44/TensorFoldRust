//! A stream's prompt state kept for reuse: full layers' first `at` keys, values and
//! summaries, the rings' live rows.
//!
//! Port of `zig/src/families/step5/snapshot.zig` (122 lines, host piece planning) and
//! the cache layout methods of `state.zig` (208 lines, `slidingRing`, `indexRing`,
//! `regions`, cache offsets and `cacheBytes`).

use crate::config::{Config, Kind, MAX_LAYERS};

/// Rows a decode forward takes at most: the router's launch limit; more take the prompt
/// path (tensor-unit matmuls).
pub const WINDOW_ROWS: usize = 16;
/// Rows a prompt chunk takes at most: each expert's weights are read once a chunk.
pub const PROMPT_ROWS: usize = 2048;
/// Rows the indexer scores at once: its scores buffer is these rows by every region.
pub const SCORE_ROWS: usize = 64;
/// Token rows of the indexer's k and z kept for regions still filling: a region (8) plus
/// a prompt chunk, and spare.
pub const INDEX_RING: usize = PROMPT_ROWS + 16;

/// Ring slots of a sliding layer: its window and one more prompt chunk.
/// Upstream: `state.zig:15  slidingRing`.
#[must_use]
pub fn sliding_ring(c: &Config) -> usize {
    c.window as usize + PROMPT_ROWS
}

/// Regions of `capacity` positions, plus the one filling.
/// Upstream: `state.zig:34  pub fn regions`.
#[must_use]
pub fn regions(c: &Config, capacity: usize) -> usize {
    capacity / c.region as usize + 1
}

/// Bytes a stream of `capacity` positions holds in caches.
/// Upstream: `state.zig:20  pub fn cacheBytes`.
#[must_use]
pub fn cache_bytes(c: &Config, capacity: usize) -> usize {
    let mut total = c.vocab as usize * 2;
    let kv = c.kv_width() as usize * 2 * 2;
    total += WINDOW_ROWS * c.hidden as usize * 4;
    for l in &c.layer[..(c.layers + c.mtp) as usize] {
        total += if l.kind == Kind::Sliding {
            sliding_ring(c) * kv
        } else {
            capacity * kv + regions(c, capacity) * c.proxy as usize * 2
                + 2 * INDEX_RING * c.proxy as usize * 2
        };
    }
    total
}

/// The scratch buffer names in upstream's `fields` order (`state.zig:109`).
pub const FIELDS: [&str; 36] = [
    "ids",
    "resid",
    "x",
    "q",
    "qn",
    "k",
    "v",
    "g",
    "o",
    "y",
    "shared",
    "gate",
    "up",
    "act",
    "eg",
    "eu",
    "ea",
    "ey",
    "logits32",
    "pick",
    "wts",
    "iq",
    "iqn",
    "ik",
    "iz",
    "iw",
    "scores",
    "sel",
    "xs",
    "sums",
    "offsets",
    "order",
    "cat",
    "hid",
    "chain",
    "logits_all",
];

/// Bytes of each scratch buffer for `rows` rows at once, in [`FIELDS`] order.
/// Upstream: `state.zig:112  fn sizes`.
#[must_use]
pub fn sizes(c: &Config, capacity: usize, rows: usize) -> [usize; 36] {
    let r = rows;
    let prompt = rows > WINDOW_ROWS;
    let h = c.hidden as usize;
    let slots = r * c.topk as usize;
    let qw = r * c.heads as usize * c.head_dim as usize * 2;
    let ix = r * c.index_heads as usize * c.proxy as usize * 2;
    let kv = r * c.kv_width() as usize * 2;
    let inter = r * c.intermediate as usize * 2;
    let moe = slots * c.moe_intermediate as usize * 2;
    let proxy = r * c.proxy as usize * 2;
    let head = r * c.heads as usize * 2;
    [
        r * 4,
        r * h * 4,
        r * h * 2,
        qw,
        qw,
        kv,
        kv,
        head,
        qw,
        r * h * 2,
        r * h * 2,
        inter,
        inter,
        inter,
        moe,
        moe,
        moe,
        slots * h * 2,
        r * c.experts as usize * 4,
        slots * 4,
        slots * 4,
        ix,
        ix,
        proxy,
        proxy,
        r * c.index_heads as usize * 4,
        r.min(SCORE_ROWS) * c.kv_heads as usize * regions(c, capacity) * 4,
        r * c.kv_heads as usize * c.index_topk as usize * 4,
        if prompt { slots * h * 2 } else { 16 },
        if prompt {
            (r * c.intermediate as usize / 64).max(slots * h / 128) * 4
        } else {
            16
        },
        c.experts as usize * 4,
        slots * 4,
        r * h * 2 * 2,
        r * h * 4,
        h * 4,
        r.min(WINDOW_ROWS) * c.vocab as usize * 2,
    ]
}

/// Bytes a scratch for `rows` rows holds, its router buffers included.
/// Upstream: `state.zig:137  pub fn scratchBytes`.
#[must_use]
pub fn scratch_bytes(c: &Config, capacity: usize, rows: usize) -> usize {
    let mut total = 7 * (c.experts as usize * WINDOW_ROWS * 4 + 4096);
    for n in sizes(c, capacity, rows) {
        total += n;
    }
    total
}

/// A cache's layout facts the snapshot reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheLayout {
    pub layer_at: [usize; MAX_LAYERS],
    pub index_at: [usize; MAX_LAYERS],
    pub capacity: usize,
}

impl Default for CacheLayout {
    fn default() -> CacheLayout {
        CacheLayout {
            layer_at: [0; MAX_LAYERS],
            index_at: [0; MAX_LAYERS],
            capacity: 0,
        }
    }
}

impl CacheLayout {
    fn ring(&self, c: &Config, l: usize) -> usize {
        if c.layer[l].kind == Kind::Sliding {
            sliding_ring(c)
        } else {
            0
        }
    }

    fn slots(&self, c: &Config, l: usize) -> usize {
        let r = self.ring(c, l);
        if r > 0 { r } else { self.capacity }
    }

    #[must_use]
    pub fn keys(&self, l: usize) -> usize {
        self.layer_at[l]
    }

    #[must_use]
    pub fn values(&self, c: &Config, l: usize) -> usize {
        self.layer_at[l] + self.slots(c, l) * c.kv_width() as usize * 2
    }

    #[must_use]
    pub fn summaries(&self, l: usize) -> usize {
        self.index_at[l]
    }

    /// The indexer's k ring of full layer `l` (its z ring follows).
    #[must_use]
    pub fn index_keys(&self, c: &Config, l: usize) -> usize {
        self.index_at[l] + regions(c, self.capacity) * c.proxy as usize * 2
    }

    #[must_use]
    pub fn index_z(&self, c: &Config, l: usize) -> usize {
        self.index_keys(c, l) + INDEX_RING * c.proxy as usize * 2
    }
}

/// One contiguous piece of a cache (offset into its kv or index buffer) and its length.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece {
    pub index: bool,
    pub off: usize,
    pub len: usize,
}

/// Positions `[lo, hi)` of a ring of `ring_` slots, `width` bytes each, from `base`: one
/// piece, or two where it wraps.
fn ring(index: bool, base: usize, ring_: usize, width: usize, lo: usize, hi: usize, out: &mut Vec<Piece>) {
    if hi <= lo {
        return;
    }
    let first = lo % ring_;
    let n = (hi - lo).min(ring_ - first);
    out.push(Piece {
        index,
        off: base + first * width,
        len: n * width,
    });
    if n < hi - lo {
        out.push(Piece {
            index,
            off: base,
            len: (hi - lo - n) * width,
        });
    }
}

/// The pieces a state at `at` holds, in the snapshot's order: what the next rows read,
/// nothing older.
/// Upstream: `snapshot.zig:30  fn pieces`.
#[must_use]
pub fn pieces(c: &Config, cache: &CacheLayout, at: usize) -> Vec<Piece> {
    let mut out = Vec::new();
    let row = c.kv_width() as usize * 2;
    let proxy = c.proxy as usize * 2;
    for i in 0..(c.layers + c.mtp) as usize {
        let l = c.layer[i];
        if l.kind == Kind::Sliding {
            let lo = at.saturating_sub(c.window as usize);
            ring(
                false,
                cache.keys(i),
                sliding_ring(c),
                row,
                lo,
                at,
                &mut out,
            );
            ring(
                false,
                cache.values(c, i),
                sliding_ring(c),
                row,
                lo,
                at,
                &mut out,
            );
            continue;
        }
        out.push(Piece {
            index: false,
            off: cache.keys(i),
            len: at * row,
        });
        out.push(Piece {
            index: false,
            off: cache.values(c, i),
            len: at * row,
        });
        out.push(Piece {
            index: true,
            off: cache.summaries(i),
            len: at / c.region as usize * proxy,
        });
        let filling = at - at % c.region as usize;
        ring(
            true,
            cache.index_keys(c, i),
            INDEX_RING,
            proxy,
            filling,
            at,
            &mut out,
        );
        ring(
            true,
            cache.index_z(c, i),
            INDEX_RING,
            proxy,
            filling,
            at,
            &mut out,
        );
    }
    out
}

/// Bytes a state after `at` prompt tokens takes.
/// Upstream: `snapshot.zig:53  pub fn bytes`.
#[must_use]
pub fn bytes(c: &Config, at: usize) -> u64 {
    let row = c.kv_width() as u64 * 2;
    let proxy = c.proxy as u64 * 2;
    let mut total = 0u64;
    for l in &c.layer[..(c.layers + c.mtp) as usize] {
        total += if l.kind == Kind::Sliding {
            2 * at.min(c.window as usize) as u64 * row
        } else {
            2 * at as u64 * row
                + at as u64 / c.region as u64 * proxy
                + 2 * (at % c.region as usize) as u64 * proxy
        };
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors snapshot.zig:105 "a state's bytes match its pieces, rings wrapped or not".
    #[test]
    fn state_bytes_match_pieces_rings_wrapped_or_not() {
        let mut c = Config {
            layers: 4,
            mtp: 0,
            ..Config::default()
        };
        for (i, l) in c.layer[..4].iter_mut().enumerate() {
            *l = crate::config::Layer {
                kind: if i == 3 { Kind::Full } else { Kind::Sliding },
                span: 0,
                theta: 0.0,
                limit: 0.0,
                shared_limit: 0.0,
                moe: false,
            };
        }
        let cache = CacheLayout {
            capacity: 1 << 20,
            ..CacheLayout::default()
        };
        for at in [5usize, 300, 1000, 2600, 100_003] {
            let list = pieces(&c, &cache, at);
            let sum: u64 = list.iter().map(|p| p.len as u64).sum();
            assert_eq!(bytes(&c, at), sum, "at {at}");
        }
    }

    #[test]
    fn cache_layout_offsets_follow_the_layer_kinds() {
        let mut c = Config {
            layers: 4,
            mtp: 0,
            ..Config::default()
        };
        for (i, l) in c.layer[..4].iter_mut().enumerate() {
            l.kind = if i == 3 { Kind::Full } else { Kind::Sliding };
        }
        let mut cache = CacheLayout {
            capacity: 4096,
            ..CacheLayout::default()
        };
        let mut kv = 0usize;
        for (i, l) in c.layer[..4].iter().enumerate() {
            cache.layer_at[i] = kv;
            kv += (if l.kind == Kind::Sliding {
                sliding_ring(&c)
            } else {
                4096
            }) * c.kv_width() as usize * 2 * 2;
        }
        assert_eq!(cache.keys(0), 0);
        assert_eq!(cache.values(&c, 0), sliding_ring(&c) * 768 * 2);
        assert_eq!(cache.keys(3), 3 * sliding_ring(&c) * 768 * 2 * 2);
        assert!(cache_bytes(&c, 4096) > cache.values(&c, 3));
    }

    /// Port-added: the scratch field order, per-row sizes and total bytes of
    /// `state.zig:109-141` (upstream has no walks in `state.zig`).
    #[test]
    fn scratch_sizes_follow_the_field_order_and_prompt_path() {
        let c = Config::default();
        assert_eq!(FIELDS.len(), 36);
        assert_eq!(FIELDS[0], "ids");
        assert_eq!(FIELDS[35], "logits_all");
        let decode = sizes(&c, 4096, WINDOW_ROWS);
        assert_eq!(decode[0], WINDOW_ROWS * 4);
        assert_eq!(decode[3], WINDOW_ROWS * 64 * 192 * 2);
        assert_eq!(decode[28], 16);
        assert_eq!(decode[29], 16);
        assert_eq!(decode[30], 352 * 4);
        assert_eq!(decode[35], WINDOW_ROWS * 128_896 * 2);
        let prompt = sizes(&c, 4096, PROMPT_ROWS);
        let slots = PROMPT_ROWS * 8;
        assert_eq!(prompt[28], slots * 4096 * 2);
        assert_eq!(prompt[29], (slots * 4096 / 128).max(PROMPT_ROWS * 13_824 / 64) * 4);
        assert_eq!(prompt[35], 16 * 128_896 * 2);
        assert_eq!(
            scratch_bytes(&c, 4096, WINDOW_ROWS),
            7 * (352 * WINDOW_ROWS * 4 + 4096) + decode.iter().sum::<usize>()
        );
        assert_eq!(
            scratch_bytes(&c, 4096, PROMPT_ROWS),
            7 * (352 * WINDOW_ROWS * 4 + 4096) + prompt.iter().sum::<usize>()
        );
    }
}
