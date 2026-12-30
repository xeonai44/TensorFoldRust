//! Kept prompt states: a stream's conv states and its keys and values through
//! `at` tokens, copied to host memory.
//!
//! Port of `zig/src/families/lfm3/snapshot.zig` (69 lines) and its one inline
//! test. The Metal-backed `state.zig` `Cache` (device buffers held in
//! `st.Cache`) is not ported, so the host adapter [`HostCache`] /
//! [`HostBlock`] models its blocks as owned byte vectors (`capacity` rows of
//! full-addressed KV per attention layer, `CONV_BYTES` per conv layer).
//! `drop` has no Rust analogue: owned [`Snap::bytes`] are released by `Drop`.

use crate::config::{HEAD_DIM, KV_HEADS, LAYERS, LayerType};
use crate::state_host::CONV_BYTES;

/// A row's keys or values for every kv head of one attention layer.
///
/// Upstream: `snapshot.zig:10  const row_bytes`.
pub const ROW_BYTES: usize = KV_HEADS * HEAD_DIM * 2;

/// Why a snapshot was refused.
///
/// Upstream: `snapshot.zig:20  error.LfmSnapshotPosition` and
/// `snapshot.zig:44  error.LfmSnapshotSize`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    LfmSnapshotPosition,
    LfmSnapshotSize,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::LfmSnapshotPosition => "LfmSnapshotPosition",
            Error::LfmSnapshotSize => "LfmSnapshotSize",
        })
    }
}

impl std::error::Error for Error {}

/// One state: conv states by conv layer, then keys and values [kv head][at][head
/// dim] by attention layer.
///
/// Upstream: `snapshot.zig:7  pub const Snap`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Snap {
    pub at: u32,
    pub bytes: Vec<u8>,
}

/// One host cache block: the conv history or the full-addressed keys and values
/// of one layer, as the Metal `st.Cache` blocks are laid out.
///
/// Upstream: `state.zig`'s `Block` union (`.conv` / `.attention`), retained here
/// as byte storage so the snapshot copy rules stay host-testable.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HostBlock {
    Conv(Vec<u8>),
    Attention { keys: Vec<u8>, values: Vec<u8> },
}

/// The host stand-in for `zig/src/families/lfm3/state.zig`'s `Cache`: its
/// length, capacity, last token and one block per scheduled layer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostCache {
    pub len: u32,
    pub capacity: u32,
    pub last: Option<u32>,
    pub blocks: Vec<HostBlock>,
}

impl HostCache {
    /// A zeroed host cache for `layer_types` at `capacity` rows, with `len`
    /// rows already held.
    #[must_use]
    pub fn new(layer_types: &[LayerType; LAYERS], capacity: u32, len: u32) -> HostCache {
        let conv = CONV_BYTES;
        let kv = capacity as usize * ROW_BYTES;
        let blocks = layer_types
            .iter()
            .map(|&kind| match kind {
                LayerType::Conv => HostBlock::Conv(vec![0; conv]),
                LayerType::FullAttention | LayerType::SlidingAttention => HostBlock::Attention {
                    keys: vec![0; kv],
                    values: vec![0; kv],
                },
            })
            .collect();
        HostCache {
            len,
            capacity,
            last: None,
            blocks,
        }
    }
}

/// Bytes of a snapshot after `at` tokens for a schedule.
///
/// Upstream: `snapshot.zig:12  pub fn bytes`.
#[must_use]
pub fn bytes(layer_types: &[LayerType; LAYERS], at: u32) -> u64 {
    let mut n: u64 = 0;
    for &kind in layer_types {
        n += if kind != LayerType::Conv {
            2 * u64::from(at) * ROW_BYTES as u64
        } else {
            CONV_BYTES as u64
        };
    }
    n
}

/// One attention buffer's `n` bytes for head `h` at `capacity` rows.
fn head_range(capacity: u32, h: usize, n: usize) -> std::ops::Range<usize> {
    let at = h * capacity as usize * HEAD_DIM * 2;
    at..at + n
}

/// Copy `cache`'s state after `at` tokens (`cache.len == at`, nothing in flight).
///
/// Upstream: `snapshot.zig:19  pub fn save`.
///
/// # Errors
/// `LfmSnapshotPosition` when the cache is not at `at` or `at` exceeds its
/// capacity; `LfmSnapshotSize` when a block is shorter than the layout or the
/// schedule is not [`LAYERS`] long.
pub fn save(layer_types: &[LayerType; LAYERS], cache: &HostCache, at: u32) -> Result<Snap, Error> {
    if cache.len != at || at > cache.capacity {
        return Err(Error::LfmSnapshotPosition);
    }
    if cache.blocks.len() != LAYERS {
        return Err(Error::LfmSnapshotSize);
    }
    let expected = usize::try_from(bytes(layer_types, at)).map_err(|_| Error::LfmSnapshotSize)?;
    let mut out = vec![0u8; expected];
    let mut off: usize = 0;
    for (kind, block) in layer_types.iter().zip(&cache.blocks) {
        match (kind, block) {
            (LayerType::Conv, HostBlock::Conv(conv)) => {
                if conv.len() < CONV_BYTES {
                    return Err(Error::LfmSnapshotSize);
                }
                out[off..off + CONV_BYTES].copy_from_slice(&conv[..CONV_BYTES]);
                off += CONV_BYTES;
            }
            (
                LayerType::FullAttention | LayerType::SlidingAttention,
                HostBlock::Attention { keys, values },
            ) => {
                let n = at as usize * HEAD_DIM * 2;
                for buf in [keys, values] {
                    if buf.len() < cache.capacity as usize * ROW_BYTES {
                        return Err(Error::LfmSnapshotSize);
                    }
                    for h in 0..KV_HEADS {
                        let range = head_range(cache.capacity, h, n);
                        out[off..off + n].copy_from_slice(&buf[range]);
                        off += n;
                    }
                }
            }
            _ => return Err(Error::LfmSnapshotSize),
        }
    }
    Ok(Snap { at, bytes: out })
}

/// Make a fresh `cache` hold `snap`'s state (`cache.len` becomes `snap.at`).
///
/// Upstream: `snapshot.zig:40  pub fn restore`.
///
/// # Errors
/// `LfmSnapshotPosition` when the cache is not fresh or `snap.at` exceeds its
/// capacity; `LfmSnapshotSize` when the snapshot bytes do not match the
/// expected layout or a block is too short or of the wrong kind.
pub fn restore(cache: &mut HostCache, snap: &Snap) -> Result<(), Error> {
    if cache.len != 0 || snap.at > cache.capacity {
        return Err(Error::LfmSnapshotPosition);
    }
    if cache.blocks.len() != LAYERS {
        return Err(Error::LfmSnapshotSize);
    }
    let mut expected: usize = 0;
    for block in &cache.blocks {
        expected += match block {
            HostBlock::Conv(_) => CONV_BYTES,
            HostBlock::Attention { .. } => 2 * snap.at as usize * ROW_BYTES,
        };
    }
    if snap.bytes.len() != expected {
        return Err(Error::LfmSnapshotSize);
    }
    let mut off: usize = 0;
    for block in &mut cache.blocks {
        match block {
            HostBlock::Conv(conv) => {
                if conv.len() < CONV_BYTES {
                    return Err(Error::LfmSnapshotSize);
                }
                conv[..CONV_BYTES].copy_from_slice(&snap.bytes[off..off + CONV_BYTES]);
                off += CONV_BYTES;
            }
            HostBlock::Attention { keys, values } => {
                let n = snap.at as usize * HEAD_DIM * 2;
                for buf in [keys, values] {
                    if buf.len() < cache.capacity as usize * ROW_BYTES {
                        return Err(Error::LfmSnapshotSize);
                    }
                    for h in 0..KV_HEADS {
                        let range = head_range(cache.capacity, h, n);
                        buf[range].copy_from_slice(&snap.bytes[off..off + n]);
                        off += n;
                    }
                }
            }
        }
    }
    cache.len = snap.at;
    cache.last = None;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::SCHEDULE;

    /// Mirrors snapshot.zig:66 "snapshots store full-addressed KV for full and
    /// sliding layers and seven-tap convolution history".
    #[test]
    fn snapshots_store_full_addressed_kv_for_full_and_sliding_layers_and_seven_tap_convolution_history()
     {
        assert_eq!(u64::from(13u32) * CONV_BYTES as u64, bytes(&SCHEDULE, 0));
        assert_eq!(
            u64::from(11u32) * 2 * ROW_BYTES as u64,
            bytes(&SCHEDULE, 1) - bytes(&SCHEDULE, 0)
        );
    }

    /// Port-added host walk: save/restore moves every conv block and every kv
    /// head's `at` rows between caches of different capacities, clears `last`,
    /// and leaves rows past `at` and other heads' bytes untouched.
    #[test]
    fn save_and_restore_round_trip_across_capacities_and_refuse_bad_positions() {
        let mut source = HostCache::new(&SCHEDULE, 5, 3);
        source.last = Some(41);
        let mut layer = 0usize;
        for block in &mut source.blocks {
            layer += 1;
            match block {
                HostBlock::Conv(conv) => {
                    for (i, b) in conv.iter_mut().enumerate() {
                        *b = (layer * 17 + i) as u8;
                    }
                }
                HostBlock::Attention { keys, values } => {
                    for (h, buf) in [&mut *keys, &mut *values].into_iter().enumerate() {
                        for head in 0..KV_HEADS {
                            let base = head * 5 * HEAD_DIM * 2;
                            for local in 0..5 * HEAD_DIM * 2 {
                                buf[base + local] = (layer * 31 + h * 7 + head * 13 + local) as u8;
                            }
                        }
                    }
                }
            }
        }
        let snap = save(&SCHEDULE, &source, 3).expect("position matches");
        assert_eq!(snap.at, 3);
        assert_eq!(snap.bytes.len() as u64, bytes(&SCHEDULE, 3));
        assert_eq!(save(&SCHEDULE, &source, 2), Err(Error::LfmSnapshotPosition));
        let mut big = HostCache::new(&SCHEDULE, 5, 4);
        big.last = Some(1);
        assert_eq!(save(&SCHEDULE, &big, 3), Err(Error::LfmSnapshotPosition));
        let short = HostCache::new(&SCHEDULE, 2, 3);
        assert_eq!(save(&SCHEDULE, &short, 3), Err(Error::LfmSnapshotPosition));

        // restore into a wider cache: each head's rows land at its own capacity stride
        let mut target = HostCache::new(&SCHEDULE, 7, 0);
        target.last = Some(99);
        restore(&mut target, &snap).expect("fresh cache fits");
        assert_eq!(target.len, 3);
        assert_eq!(target.last, None);

        let mut off = 0usize;
        let mut layer = 0usize;
        for (kind, block) in SCHEDULE.iter().zip(&target.blocks) {
            layer += 1;
            match (kind, block) {
                (LayerType::Conv, HostBlock::Conv(conv)) => {
                    for (i, &b) in conv.iter().enumerate() {
                        assert_eq!(b, (layer * 17 + i) as u8);
                    }
                    off += CONV_BYTES;
                }
                (_, HostBlock::Attention { keys, values }) => {
                    let n = 3 * HEAD_DIM * 2;
                    for (h, buf) in [keys, values].into_iter().enumerate() {
                        for head in 0..KV_HEADS {
                            let base = head * 7 * HEAD_DIM * 2;
                            for local in 0..n {
                                assert_eq!(
                                    buf[base + local],
                                    (layer * 31 + h * 7 + head * 13 + local) as u8
                                );
                            }
                        }
                        assert!(buf.iter().enumerate().all(|(i, &b)| {
                            let local = i % (7 * HEAD_DIM * 2);
                            local < n || b == 0
                        }));
                        off += KV_HEADS * n;
                    }
                }
                _ => panic!("schedule/block mismatch"),
            }
        }
        assert_eq!(off, snap.bytes.len());

        // refusals: non-fresh cache, snap past capacity, wrong byte size, wrong block kind
        let fresh_before = target.clone();
        assert_eq!(restore(&mut target, &snap), Err(Error::LfmSnapshotPosition));
        let mut tiny = HostCache::new(&SCHEDULE, 2, 0);
        assert_eq!(restore(&mut tiny, &snap), Err(Error::LfmSnapshotPosition));
        let mut fresh = HostCache::new(&SCHEDULE, 7, 0);
        let mut bad = snap.clone();
        bad.bytes.pop();
        assert_eq!(restore(&mut fresh, &bad), Err(Error::LfmSnapshotSize));
        assert_eq!(fresh, HostCache::new(&SCHEDULE, 7, 0));
        assert_eq!(target, fresh_before);
        let mut wrong_kind = HostCache::new(&SCHEDULE, 7, 0);
        wrong_kind.blocks[0] = HostBlock::Conv(vec![0; CONV_BYTES - 1]);
        assert_eq!(restore(&mut wrong_kind, &snap), Err(Error::LfmSnapshotSize));
    }
}
