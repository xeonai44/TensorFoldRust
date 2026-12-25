//! A stream's prompt state kept for reuse on Metal: each layer's held keys and
//! values (a sliding layer's ring).
//!
//! Port of the host byte accounting of `zig/src/families/ricursive/snapshot.zig`
//! (`held`, `bytes`). Device snapshot buffers and blit copies need Metal and are
//! not part of this slice.

use crate::config::Config;
use crate::state;

/// Slots of layer `l` a state after `at` tokens holds: every position, or a
/// sliding layer's full ring past it.
///
/// Upstream: `snapshot.zig:25  fn held`.
#[must_use]
pub fn held(c: &Config, l: usize, at: usize) -> usize {
    if c.global[l] {
        at
    } else {
        at.min(state::ring(c, state::MAX_CAPACITY))
    }
}

/// Bytes a state after `at` prompt tokens takes.
///
/// Upstream: `snapshot.zig:31  pub fn bytes`.
#[must_use]
pub fn bytes(c: &Config, at: usize) -> u64 {
    let mut total: u64 = 0;
    for l in 0..c.layers {
        total += held(c, l, at) as u64 * state::kv_bytes(c) as u64;
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `snapshot.zig:79  test "ricursive snapshot: global layers keep every position, sliding layers at most their ring"`.
    #[test]
    fn ricursive_snapshot_global_layers_keep_every_position_sliding_layers_at_most_their_ring() {
        let c = crate::config::parse(crate::config::FIXTURE).unwrap();
        assert_eq!(bytes(&c, 0), 0);
        assert_eq!(bytes(&c, 1000), 80 * 1000 * 4096);
        assert_eq!(bytes(&c, 100000), (16 * 100000 + 64 * 3072) * 4096);
        assert_eq!(
            bytes(&c, 262144),
            state::cache_bytes(&c, 262144) as u64 - c.vocab as u64 * 2
        );
    }
}
