//! A stream's prompt state kept for reuse on Metal: every layer's first `at`
//! keys and values.
//!
//! Port of the host byte accounting and blit piece plan of
//! `zig/src/families/llama/snapshot.zig` (`Snap`, `bytes`, copy pieces). Metal
//! snapshot buffers and blit copies need a device and are not part of this
//! slice.

use crate::config::Config;
use crate::state;

/// One kept state: its bytes and the prompt tokens it holds.
///
/// Upstream: `snapshot.zig:8  pub const Snap`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Snap {
    pub at: u32,
    pub bytes: u64,
    pub freed: bool,
}

/// Bytes a state after `at` prompt tokens takes: the keys and values of `at`
/// positions in every layer.
///
/// Upstream: `snapshot.zig:25  pub fn bytes`.
#[must_use]
pub fn bytes(c: &Config, at: usize) -> u64 {
    c.layers as u64 * state::kv_bytes(c) as u64 * at as u64
}

/// One copy piece: cache offset, snapshot offset, length.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece {
    pub cache_off: usize,
    pub snap_off: usize,
    pub len: usize,
}

/// The pieces between the cache and a snapshot buffer (a layer's keys, then
/// its values), in `snapshot.zig:56 copy` order.
///
/// Upstream: `snapshot.zig:56  fn copy`.
#[must_use]
pub fn pieces(cache: &state::CacheShape, at: usize) -> Vec<Piece> {
    let row = cache.kv_width * 2;
    let mut out_pieces = Vec::new();
    let mut snap_off = 0usize;
    for l in 0..cache.layers {
        for off in [cache.keys(l), cache.values(l)] {
            let len = at * row;
            if len == 0 {
                continue;
            }
            out_pieces.push(Piece {
                cache_off: off,
                snap_off,
                len,
            });
            snap_off += len;
        }
    }
    out_pieces
}

/// Whether a restore into a cache with `capacity` accepts a snapshot at
/// `snap_at` (not freed and strictly inside capacity).
///
/// Upstream: `snapshot.zig:40  pub fn restore` guard.
#[must_use]
pub fn restore_ok(snap: &Snap, capacity: usize) -> bool {
    !snap.freed && (snap.at as usize) < capacity
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `snapshot.zig:72  test "llama snapshot: a state's bytes are every layer's keys and values to its length"`.
    #[test]
    fn llama_snapshot_a_states_bytes_are_every_layers_keys_and_values_to_its_length() {
        let c = crate::config::parse(include_bytes!("../fixtures/config.json")).unwrap();
        assert_eq!(bytes(&c, 0), 0);
        assert_eq!(bytes(&c, 1000), 52 * 4096 * 1000);
        assert_eq!(
            bytes(&c, 4096),
            state::cache_bytes(&c, 4096) as u64 - c.vocab as u64 * 2
        );
        let cache = state::CacheShape::new(&c, 4096);
        let pieces = pieces(&cache, 1000);
        let total: usize = pieces.iter().map(|p| p.len).sum();
        assert_eq!(total as u64, bytes(&c, 1000));
        let snap = Snap {
            at: 1000,
            bytes: total as u64,
            freed: false,
        };
        assert!(restore_ok(&snap, 4096));
        assert!(!restore_ok(
            &Snap {
                freed: true,
                ..snap.clone()
            },
            4096
        ));
        assert!(!restore_ok(&snap, 1000));
    }
}
