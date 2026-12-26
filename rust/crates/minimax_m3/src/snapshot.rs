//! A stream's prompt state kept for reuse: every layer's first `at` keys,
//! values and index keys.
//!
//! Port of `zig/src/families/minimax_m3/snapshot.zig` (98 lines): host byte
//! accounting, the piece layout and the restore guard. Device buffer copies and
//! residency follows need Metal and stay gaps.

use crate::config::{self, Config};
use crate::state::{self, CacheLayout};

/// A kept state's host side: the prompt tokens it holds, its bytes and whether
/// its storage was given back early.
///
/// Upstream: `snapshot.zig:8  pub const Snap`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Snap {
    pub at: u32,
    pub bytes: u64,
    /// Its storage given back early (a stream needed the room); its entry goes
    /// at the pass's report.
    pub freed: bool,
}

impl Snap {
    /// Upstream: `snapshot.zig:15  pub fn free`.
    pub fn free(&mut self) {
        self.freed = true;
    }
}

/// One contiguous piece of a cache's kv buffer (offset) and its length.
///
/// Upstream: `snapshot.zig:25  const Piece`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece {
    pub off: usize,
    pub len: usize,
}

/// Most pieces a state holds: a layer's keys, values and index keys.
///
/// Upstream: `snapshot.zig:28  const max_pieces`.
pub const MAX_PIECES: usize = 3 * config::MAX_LAYERS;

/// The snapshot refusals.
///
/// Upstream: `snapshot.zig:56  error.MiniMaxSnapshotGone`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SnapshotError {
    MiniMaxSnapshotGone,
    TooManyPieces,
}

impl std::fmt::Display for SnapshotError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            SnapshotError::MiniMaxSnapshotGone => "MiniMaxSnapshotGone",
            SnapshotError::TooManyPieces => "TooManyPieces",
        })
    }
}

impl std::error::Error for SnapshotError {}

/// A state's pieces at `at`, in order: every layer's first `at` keys, values
/// and index keys. Returns the filled prefix of `out`.
///
/// Upstream: `snapshot.zig:31  fn pieces`.
///
/// # Errors
/// `TooManyPieces` when `out` cannot hold `3 * c.layers` pieces.
pub fn pieces<'a>(
    c: &Config,
    cache: &CacheLayout,
    at: usize,
    out: &'a mut [Piece],
) -> Result<&'a [Piece], SnapshotError> {
    let need = 3 * c.layers as usize;
    if out.len() < need {
        return Err(SnapshotError::TooManyPieces);
    }
    let row: usize = c.kv_width() as usize * 2;
    let mut n = 0usize;
    for i in 0..c.layers as usize {
        out[n] = Piece {
            off: cache.keys(i),
            len: at * row,
        };
        out[n + 1] = Piece {
            off: cache.values(c, i),
            len: at * row,
        };
        out[n + 2] = Piece {
            off: cache.index_keys(c, i),
            len: at * c.index_dim as usize * 2,
        };
        n += 3;
    }
    Ok(&out[..n])
}

/// Bytes a state after `at` prompt tokens takes.
///
/// Upstream: `snapshot.zig:41  pub fn bytes`.
#[must_use]
pub fn bytes(c: &Config, at: usize) -> u64 {
    c.layers as u64 * at as u64 * state::row_bytes(c) as u64
}

/// The capacity check a restore makes before copying: the cache holds `snap`'s
/// state, or `MiniMaxSnapshotGone` when the snapshot was freed or is past the
/// cache's capacity.
///
/// Upstream: `snapshot.zig:56  pub fn restore` (its guard).
///
/// # Errors
/// `MiniMaxSnapshotGone` when `snap.freed` or `snap.at >= capacity`.
pub fn restore_len(snap: &Snap, capacity: usize) -> Result<usize, SnapshotError> {
    if snap.freed || snap.at as usize >= capacity {
        return Err(SnapshotError::MiniMaxSnapshotGone);
    }
    Ok(snap.at as usize)
}

/// The whole copy plan's destination offsets in snapshot order: the concatenation
/// of `pieces` at `at`, dropping zero-length pieces as `copy` does.
///
/// Upstream: `snapshot.zig:64  fn copy` (its piece walk).
#[must_use]
pub fn copy_plan(c: &Config, cache: &CacheLayout, at: usize) -> Vec<(Piece, usize)> {
    let mut store = [Piece { off: 0, len: 0 }; MAX_PIECES];
    let list = pieces(c, cache, at, &mut store).expect("MAX_PIECES holds every layer");
    let mut out = Vec::new();
    let mut dst: usize = 0;
    for &p in list {
        if p.len == 0 {
            continue;
        }
        out.push((p, dst));
        dst += p.len;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config;

    /// Mirrors snapshot.zig:87: a state's bytes match its pieces.
    #[test]
    fn a_states_bytes_match_its_pieces() {
        const FIXTURE: &str = include_str!("../fixtures/config_fixture.json");
        let c = config::parse(FIXTURE.as_bytes()).expect("the release");
        let cache = CacheLayout::new(&c, 1 << 20);
        for at in [5usize, 128, 2049, 100_003] {
            let mut store = [Piece { off: 0, len: 0 }; MAX_PIECES];
            let list = pieces(&c, &cache, at, &mut store).expect("room for every layer");
            let sum: u64 = list.iter().map(|p| p.len as u64).sum();
            assert_eq!(bytes(&c, at), sum);
        }
    }

    /// Port-added: the copy plan's destinations are contiguous, start at zero
    /// and fill the state's bytes; the restore guard and early free refuse.
    #[test]
    fn port_added_copy_plan_is_contiguous_and_restore_guard_refuses_gone_states() {
        const FIXTURE: &str = include_str!("../fixtures/config_fixture.json");
        let c = config::parse(FIXTURE.as_bytes()).expect("the release");
        let cache = CacheLayout::new(&c, 256);
        let plan = copy_plan(&c, &cache, 5);
        let mut dst = 0usize;
        for (p, at) in &plan {
            assert_eq!(*at, dst);
            assert!(p.len > 0);
            dst += p.len;
        }
        assert_eq!(dst as u64, bytes(&c, 5));
        assert!(copy_plan(&c, &cache, 0).is_empty());
        assert_eq!(pieces(&c, &cache, 5, &mut []), Err(SnapshotError::TooManyPieces));
        let snap = Snap {
            at: 5,
            bytes: bytes(&c, 5),
            freed: false,
        };
        assert_eq!(restore_len(&snap, 256), Ok(5));
        assert_eq!(restore_len(&snap, 5), Err(SnapshotError::MiniMaxSnapshotGone));
        let mut freed = snap.clone();
        freed.free();
        assert!(freed.freed);
        assert_eq!(
            restore_len(&freed, 256),
            Err(SnapshotError::MiniMaxSnapshotGone)
        );
    }
}
