//! A stream's prompt state kept for reuse on Metal: full layers' first `at` keys and
//! values, the rings' live rows.
//!
//! Port of `zig/src/families/spark25/metal_snapshot.zig` (122 lines, host piece
//! accounting; the Metal blit is not ported).

use crate::config::{full, SPARK4B, WINDOW};
use crate::metal_state::sliding_ring;

/// One contiguous piece of a cache's kv buffer (offset) and its length.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece {
    pub off: usize,
    pub len: usize,
}

/// Most pieces a state holds: two a sliding layer's keys and values (a ring may wrap),
/// one a full layer's.
pub const MAX_PIECES: usize = 4 * SPARK4B.layers;

/// Bytes a position takes in one layer's keys (or values).
const ROW: usize = SPARK4B.kv_heads * crate::config::HEAD_DIM * 2;

/// A cache's layout facts the snapshot reads: per-layer offsets and capacity.
#[derive(Clone, Copy, Debug)]
pub struct CacheLayout {
    pub layer_at: [usize; SPARK4B.layers],
    pub capacity: usize,
}

impl Default for CacheLayout {
    fn default() -> CacheLayout {
        CacheLayout {
            layer_at: [0; SPARK4B.layers],
            capacity: 0,
        }
    }
}

impl CacheLayout {
    fn slots(&self, l: usize) -> usize {
        if full(l) {
            crate::metal_state::full_slots(self.capacity)
        } else {
            sliding_ring()
        }
    }

    #[must_use]
    pub fn keys(&self, l: usize) -> usize {
        self.layer_at[l]
    }

    #[must_use]
    pub fn values(&self, l: usize) -> usize {
        self.layer_at[l] + self.slots(l) * SPARK4B.kv_width() * 2
    }
}

/// Positions `[lo, hi)` of the ring from `base`: one piece, or two where it wraps.
fn ring(base: usize, lo: usize, hi: usize, out: &mut Vec<Piece>) {
    if hi <= lo {
        return;
    }
    let first = lo % sliding_ring();
    let n = (hi - lo).min(sliding_ring() - first);
    out.push(Piece {
        off: base + first * ROW,
        len: n * ROW,
    });
    if n < hi - lo {
        out.push(Piece {
            off: base,
            len: (hi - lo - n) * ROW,
        });
    }
}

/// A sliding layer's first kept position: its window's 64-key block start.
/// Upstream: `metal_snapshot.zig:68  fn slidingFrom`.
#[must_use]
pub fn sliding_from(at: usize) -> usize {
    at.saturating_sub(WINDOW - 1) & !63
}

/// The pieces a state at `at` holds, in the snapshot's order: what the next rows read,
/// nothing older.
/// Upstream: `metal_snapshot.zig:55  fn pieces`.
#[must_use]
pub fn pieces(cache: &CacheLayout, at: usize) -> Vec<Piece> {
    let mut out = Vec::with_capacity(MAX_PIECES);
    for i in 0..SPARK4B.layers {
        if !full(i) {
            let lo = sliding_from(at);
            ring(cache.keys(i), lo, at, &mut out);
            ring(cache.values(i), lo, at, &mut out);
            continue;
        }
        out.push(Piece {
            off: cache.keys(i),
            len: at * ROW,
        });
        out.push(Piece {
            off: cache.values(i),
            len: at * ROW,
        });
    }
    out
}

/// Bytes a state after `at` prompt tokens takes.
/// Upstream: `metal_snapshot.zig:75  pub fn bytes`.
#[must_use]
pub fn bytes(at: usize) -> u64 {
    let mut total: u64 = 0;
    for i in 0..SPARK4B.layers {
        let n = if full(i) { at } else { at - sliding_from(at) };
        total += 2 * ROW as u64 * n as u64;
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors metal_snapshot.zig:96 "spark metal snapshot: a state's bytes match its
    /// pieces, rings wrapped or not".
    #[test]
    fn state_bytes_match_pieces_rings_wrapped_or_not() {
        let cache = CacheLayout {
            layer_at: [0; SPARK4B.layers],
            capacity: 1 << 20,
        };
        for at in [5usize, 300, 511, 512, 513, 1000, 2600, 100_003] {
            let list = pieces(&cache, at);
            let sum: u64 = list.iter().map(|p| p.len as u64).sum();
            assert_eq!(bytes(at), sum, "at {at}");
        }
    }

    #[test]
    fn sliding_from_floors_to_the_64_key_block_and_clamps() {
        assert_eq!(sliding_from(0), 0);
        assert_eq!(sliding_from(100), 0);
        assert_eq!(sliding_from(511), 0);
        assert_eq!(sliding_from(512), 0);
        assert_eq!(sliding_from(513), 0);
        assert_eq!(sliding_from(576), 64);
        assert_eq!(sliding_from(1500), 960);
    }
}
