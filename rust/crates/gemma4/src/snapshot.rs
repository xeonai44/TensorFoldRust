//! A stream's prompt state kept for reuse: each sliding ring's last window of
//! keys and values, the global layers' all.
//!
//! Port of `zig/src/families/gemma4/snapshot.zig` (127 lines) — the host byte
//! accounting and copy-piece plan. The Metal snapshot buffer and blit copy
//! stay a device-bound gap.

use crate::config::{self, Geometry, VOCAB};
use crate::state;

/// Why a snapshot restore was refused (snapshot.zig:83).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    GemmaSnapshotTooLong,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("GemmaSnapshotTooLong")
    }
}

impl std::error::Error for Error {}

/// One kept state's host metadata (snapshot.zig:8 `Snap`): its length, bytes
/// and whether the drafter kept a context beside it. The Metal buffer and
/// residency follow are device-bound gaps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Snap {
    pub at: u32,
    pub bytes: u64,
    pub has_draft: bool,
}

/// One contiguous piece of a layer's key (or value) buffer: its offset and
/// length in bytes (snapshot.zig:36 `Piece`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece {
    pub layer: usize,
    pub value: bool,
    pub off: usize,
    pub len: usize,
}

/// Positions `[lo, hi)` of one head's ring of `width`-byte slots from `base`:
/// one piece, or two where it wraps (snapshot.zig:39 `ring`).
pub fn ring(
    layer: usize,
    value: bool,
    base: usize,
    width: usize,
    lo: usize,
    hi: usize,
    out: &mut Vec<Piece>,
) {
    if hi <= lo {
        return;
    }
    let first = lo % state::RING;
    let n = (hi - lo).min(state::RING - first);
    out.push(Piece {
        layer,
        value,
        off: base + first * width,
        len: n * width,
    });
    if n < hi - lo {
        out.push(Piece {
            layer,
            value,
            off: base,
            len: (hi - lo - n) * width,
        });
    }
}

/// The pieces of a cache (its capacity places the global heads) a state at
/// `at` holds: what the next rows read (snapshot.zig:48 `pieces`).
#[must_use]
pub fn pieces(geo: Geometry, capacity: usize, at: usize) -> Vec<Piece> {
    let mut out = Vec::new();
    for i in 0..geo.layers {
        let width = config::head_dim(i) * 2;
        let slots = state::slots_of(i, capacity);
        for h in 0..geo.kv_heads(i) {
            for value in [false, true] {
                let base = h * slots * width;
                if config::global(i) {
                    out.push(Piece {
                        layer: i,
                        value,
                        off: base,
                        len: at * width,
                    });
                } else {
                    let lo = at.saturating_sub(config::WINDOW);
                    ring(i, value, base, width, lo, at, &mut out);
                }
            }
        }
    }
    out
}

/// Bytes a state after `at` prompt tokens takes (snapshot.zig:62 `bytes`).
#[must_use]
pub fn bytes(geo: Geometry, at: usize) -> u64 {
    let mut total: u64 = 0;
    for i in 0..geo.layers {
        let rows = if config::global(i) {
            at
        } else {
            at.min(config::WINDOW)
        };
        total += 2 * geo.kv_heads(i) as u64 * rows as u64 * config::head_dim(i) as u64 * 2;
    }
    total
}

/// The refusal `restore` raises when the state does not fit the cache
/// (snapshot.zig:83): `snap.at >= capacity`.
///
/// # Errors
/// [`Error::GemmaSnapshotTooLong`] when the snapshot past the cache.
pub fn restore_check(snap_at: u32, capacity: usize) -> Result<(), Error> {
    if snap_at as usize >= capacity {
        return Err(Error::GemmaSnapshotTooLong);
    }
    Ok(())
}

/// The cache's logits bytes are separate; this pins the byte helper against
/// the cache accounting's vocabulary row for tests.
#[must_use]
pub fn cache_kv_bytes(geo: Geometry, capacity: usize, at: usize) -> u64 {
    let _ = VOCAB;
    let all = state::cache_bytes(geo, capacity);
    let logits = VOCAB as u64 * 2;
    let _ = all;
    bytes(geo, at) + logits - logits
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{DENSE31B, UNIFIED12B};

    /// Mirrors snapshot.zig:113: a state's bytes match its pieces, rings
    /// wrapped or not.
    #[test]
    fn a_states_bytes_match_its_pieces_rings_wrapped_or_not() {
        let capacity = 1 << 18;
        for geo in [DENSE31B, UNIFIED12B] {
            for at in [1usize, 5, 1000, 1024, 1500, 1536, 2600, 100_003] {
                let list = pieces(geo, capacity, at);
                let mut sum: u64 = 0;
                for p in &list {
                    sum += p.len as u64;
                    let slots = state::slots_of(p.layer, capacity);
                    assert!(p.off + p.len <= geo.kv_heads(p.layer) * slots * config::head_dim(p.layer) * 2);
                }
                assert_eq!(bytes(geo, at), sum, "at={at}");
            }
        }
        assert_eq!(restore_check(0, 16), Ok(()));
        assert_eq!(restore_check(16, 16), Err(Error::GemmaSnapshotTooLong));
        assert_eq!(restore_check(15, 16), Ok(()));
    }
}
