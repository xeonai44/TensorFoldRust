//! A stream's prompt state kept for reuse: full layers' first `at` keys and
//! values, the sliding rings' live rows, as byte pieces.
//!
//! Port of the host piece planning of `zig/src/families/flint/snapshot.zig`
//! (`Piece`, `ring`, `pieces`, `slidingFrom`, `bytes`). Metal snapshot buffers,
//! blit copies and residency hooks need a device and are not part of this slice.

use crate::config::{Config, Kind, MAX_LAYERS};
use crate::state;

/// One contiguous piece of a cache's kv buffer (offset) and its length.
///
/// Upstream: `snapshot.zig:25  const Piece`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece {
    pub off: usize,
    pub len: usize,
}

/// Most pieces a state holds: two a sliding layer's keys and values (a ring may
/// wrap), one a full layer's.
pub const MAX_PIECES: usize = 4 * MAX_LAYERS;

/// The pure part of a cache the piece planner reads: its buffer base offsets
/// and slot counts.
///
/// Mirrors `st.Cache`'s `keys`/`values`/`capacity`/`len` without a device buffer.
#[derive(Clone, Debug)]
pub struct CacheShape {
    pub kv_width: usize,
    pub capacity: usize,
    pub len: usize,
    pub layer_at: [usize; MAX_LAYERS],
    pub layer_slots: [usize; MAX_LAYERS],
    pub layers: usize,
}

impl CacheShape {
    /// A cache whose layers start at `layer_at` with `layer_slots` slots each.
    #[must_use]
    pub fn new(c: &Config, capacity: usize) -> CacheShape {
        let mut layer_at = [0usize; MAX_LAYERS];
        let mut layer_slots = [0usize; MAX_LAYERS];
        let mut kv = 0usize;
        for (i, l) in c.layer[..c.layers as usize].iter().enumerate() {
            layer_at[i] = kv;
            layer_slots[i] = if l.kind == Kind::Sliding {
                state::sliding_ring(c)
            } else {
                state::full_slots(capacity)
            };
            kv += layer_slots[i] * c.kv_width() as usize * 4;
        }
        CacheShape {
            kv_width: c.kv_width() as usize,
            capacity,
            len: 0,
            layer_at,
            layer_slots,
            layers: c.layers as usize,
        }
    }

    /// Upstream: `state.zig` `Cache.keys`.
    #[must_use]
    pub fn keys(&self, l: usize) -> usize {
        self.layer_at[l]
    }

    /// Upstream: `state.zig` `Cache.values`.
    #[must_use]
    pub fn values(&self, l: usize) -> usize {
        self.layer_at[l] + self.layer_slots[l] * self.kv_width * 2
    }
}

/// Positions `[lo, hi)` of a ring of `ring` slots, `width` bytes each, from
/// `base`: one piece, or two where it wraps.
///
/// Upstream: `snapshot.zig:31  fn ring`.
pub fn ring(base: usize, ring: usize, width: usize, lo: usize, hi: usize, out: &mut Vec<Piece>) {
    if hi <= lo {
        return;
    }
    let first = lo % ring;
    let n = (hi - lo).min(ring - first);
    out.push(Piece {
        off: base + first * width,
        len: n * width,
    });
    if n < hi - lo {
        out.push(Piece {
            off: base,
            len: (hi - lo - n) * width,
        });
    }
}

/// A sliding layer's first kept position: its window's 64-key block start
/// (masked keys' values meet a 0, never NaN).
///
/// Upstream: `snapshot.zig:55  fn slidingFrom`.
#[must_use]
pub fn sliding_from(c: &Config, at: usize) -> usize {
    let raw = at.saturating_sub(c.window as usize - 1);
    raw / 64 * 64
}

/// The pieces a state at `at` holds, in the snapshot's order: what the next rows
/// read, nothing older.
///
/// Upstream: `snapshot.zig:40  fn pieces`.
pub fn pieces(c: &Config, cache: &CacheShape, at: usize, out: &mut Vec<Piece>) {
    let row: usize = c.kv_width() as usize * 2;
    for (i, l) in c.layer[..c.layers as usize].iter().enumerate() {
        if l.kind == Kind::Sliding {
            // the window behind the next row, from its 64-key block: masked keys' values stay real
            let lo = sliding_from(c, at);
            ring(cache.keys(i), state::sliding_ring(c), row, lo, at, out);
            ring(cache.values(i), state::sliding_ring(c), row, lo, at, out);
            continue;
        }
        out.push(Piece {
            off: cache.keys(i),
            len: at * row,
        });
        out.push(Piece {
            off: cache.values(i),
            len: at * row,
        });
    }
}

/// Bytes a state after `at` prompt tokens takes.
///
/// Upstream: `snapshot.zig:60  pub fn bytes`.
#[must_use]
pub fn bytes(c: &Config, at: usize) -> u64 {
    let row: u64 = c.kv_width() as u64 * 2;
    let mut total: u64 = 0;
    for l in &c.layer[..c.layers as usize] {
        let held = if l.kind == Kind::Sliding {
            at - sliding_from(c, at)
        } else {
            at
        };
        total += 2 * row * held as u64;
    }
    total
}

/// A state after `at` prompt tokens copied in `pieces` order: the pure blit runs
/// (source offset, snapshot offset, length) for a save (`out` true) or restore.
#[must_use]
pub fn runs(c: &Config, cache: &CacheShape, at: usize, out: bool) -> Vec<(usize, usize, usize)> {
    let mut list = Vec::new();
    pieces(c, cache, at, &mut list);
    let mut at_off: usize = 0;
    let mut runs = Vec::new();
    for p in list {
        if p.len == 0 {
            continue;
        }
        if out {
            runs.push((p.off, at_off, p.len));
        } else {
            runs.push((at_off, p.off, p.len));
        }
        at_off += p.len;
    }
    runs
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `snapshot.zig:109  test "flint snapshot: a state's bytes match its pieces, rings wrapped or not"`.
    #[test]
    fn flint_snapshot_a_states_bytes_match_its_pieces_rings_wrapped_or_not() {
        let c = crate::config::parse(include_str!("../fixtures/config_fixture.json")).unwrap();
        let cache = CacheShape {
            kv_width: c.kv_width() as usize,
            capacity: 1 << 20,
            len: 0,
            layer_at: [0; MAX_LAYERS],
            layer_slots: [0; MAX_LAYERS],
            layers: c.layers as usize,
        };
        for at in [5usize, 300, 512, 513, 1000, 2600, 100_003] {
            let mut list = Vec::new();
            pieces(&c, &cache, at, &mut list);
            let sum: u64 = list.iter().map(|p| p.len as u64).sum();
            assert_eq!(bytes(&c, at), sum);
        }
    }

    /// Port-added: the save runs pack pieces in order and the restore runs mirror them.
    #[test]
    fn port_added_save_and_restore_runs_pack_pieces_in_order() {
        let c = crate::config::parse(include_str!("../fixtures/config_fixture.json")).unwrap();
        let mut cache = CacheShape::new(&c, 1024);
        cache.len = 300;
        let save = runs(&c, &cache, 300, true);
        let total: usize = save.iter().map(|r| r.2).sum();
        assert_eq!(total as u64, bytes(&c, 300));
        let mut at = 0;
        for &(_off, snap, len) in &save {
            assert_eq!(snap, at);
            at += len;
        }
        let restore = runs(&c, &cache, 300, false);
        assert_eq!(restore.len(), save.len());
        for (s, r) in save.iter().zip(&restore) {
            assert_eq!((s.0, s.1, s.2), (r.1, r.0, r.2));
        }
    }
}
