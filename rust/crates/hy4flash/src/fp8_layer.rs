//! Hy4-flash's DecoderLayer on CUDA: host declarations, segment tiling checks
//! and boundary kinds.
//!
//! Port of the host pure half of
//! `zig/src/families/hy4_flash/fp8/layer.zig` (595 lines). `Kernels`,
//! `Scratch`, `Layer`'s device weights/forward passes and the Engram/Indexer
//! hooks stay CUDA gaps; [`check_segs`] and the `CALL`/`NEXT_BOUNDARY` host
//! shapes are complete. Because `cuda_cache.LayerView` belongs to group A,
//! [`CacheView`] is the port's host trait for it.

use crate::fp8_config::{Attention, Config as Fp8Config, max_layers as MAX_LAYERS};

/// Upstream: `layer.zig:487  pub const max_segs`.
pub const MAX_SEGS: usize = 32;

/// The layer's host-reachable refusals (upstream's error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    ScratchShape,
    CacheShape,
    BadLayer,
    MissingAllReduce,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::ScratchShape => "ScratchShape",
            Error::CacheShape => "CacheShape",
            Error::BadLayer => "BadLayer",
            Error::MissingAllReduce => "MissingAllReduce",
        })
    }
}

impl std::error::Error for Error {}

/// Upstream: `layer.zig:70  pub const AllReduce` (host callback shape).
pub struct AllReduce<C> {
    pub ctx: C,
    pub rank: u32,
}

/// Upstream: `layer.zig:79  pub const EngramCall`'s host fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EngramCall {
    pub layer_idx: usize,
    pub slot: usize,
    pub streams_in: u64,
    pub streams_out: u64,
    pub rows: usize,
    pub first: usize,
    pub pos: u64,
}

/// Upstream: `layer.zig:97  pub const Recall`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Recall {
    pub list_from: usize,
    pub idx: u64,
    pub nidx: usize,
}

/// Upstream: `layer.zig:104  pub const IndexerCall`'s host fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndexerCall {
    pub layer_idx: usize,
    pub seg: usize,
    pub attn_in: u64,
    pub q_resid: u64,
    pub rows: usize,
    pub first: usize,
    pub pos: u64,
    pub index_keys: u64,
    pub capacity: usize,
    pub idx_out: u64,
    pub recall_limit: usize,
    pub page_table: u64,
    pub pt_stride: usize,
    pub row0: usize,
    pub preprojected: bool,
}

/// Upstream: `layer.zig:493  pub const NextBoundary` (the CUDA `Mix` handle
/// is carried as its opaque device address).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NextBoundary {
    #[default]
    PostOnly,
    Attn {
        mix: u64,
        norm: u64,
    },
    Head {
        mix: u64,
        norm: u64,
        out: u64,
    },
}

/// The host view of one sequence's cache (`cuda_cache.LayerView` subset the
/// segment check reads).
pub trait CacheView {
    /// The layer kind this cache was allocated for.
    fn kind(&self) -> Attention;
    /// Validates a row's extent at `first` (`LayerView.check`).
    ///
    /// # Errors
    /// The cache's own refusal (mapped to [`Error::CacheShape`]).
    fn check(&self, first: usize, rows: usize) -> Result<(), Error>;
}

/// Upstream: `layer.zig:490  pub const Seg`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Seg<C: CacheView> {
    pub row0: usize,
    pub rows: usize,
    pub first: usize,
    pub cache: C,
}

/// The step's segments (one from `first` and `cache` when `segs` is empty),
/// checked to tile `call_rows`.
///
/// Upstream: `layer.zig:526  pub fn checkSegs`.
///
/// # Errors
/// [`Error::ScratchShape`] for more than [`MAX_SEGS`] segments, a gap/overlap
/// in `row0`, or a total not `call_rows`; [`Error::CacheShape`] for a cache
/// built for another layer kind or whose own check refuses.
pub fn check_segs<C: CacheView>(
    c: &Fp8Config,
    layer_idx: usize,
    call_rows: usize,
    one: &Seg<C>,
    segs: &[Seg<C>],
) -> Result<usize, Error> {
    if layer_idx >= MAX_LAYERS {
        return Err(Error::BadLayer);
    }
    let list: &[Seg<C>] = if segs.is_empty() { std::slice::from_ref(one) } else { segs };
    if list.len() > MAX_SEGS {
        return Err(Error::ScratchShape);
    }
    let mut covered = 0usize;
    for g in list {
        if g.row0 != covered {
            return Err(Error::ScratchShape);
        }
        if g.cache.kind() != c.kind[layer_idx] {
            return Err(Error::CacheShape);
        }
        g.cache.check(g.first, g.rows)?;
        covered += g.rows;
    }
    if covered != call_rows {
        return Err(Error::ScratchShape);
    }
    Ok(list.len())
}

/// The shared/scalar validation at the head of `Layer.forwardPreAttn`
/// (`layer.zig:328-330`): world and hidden shape, row count, and the
/// all-reduce presence for `world > 1`.
///
/// # Errors
/// [`Error::ScratchShape`] or [`Error::MissingAllReduce`].
#[allow(clippy::too_many_arguments)]
pub fn check_forward_shape(
    at_world: usize,
    at_rank: usize,
    scratch_world: usize,
    c_hidden: usize,
    scratch_hidden: usize,
    rows: usize,
    scratch_max_rows: usize,
    has_all_reduce: bool,
) -> Result<(), Error> {
    if at_rank >= at_world || at_world != scratch_world || c_hidden != scratch_hidden || rows > scratch_max_rows {
        return Err(Error::ScratchShape);
    }
    if at_world > 1 && !has_all_reduce {
        return Err(Error::MissingAllReduce);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct FakeCache {
        kind: Attention,
        capacity: usize,
    }

    impl CacheView for FakeCache {
        fn kind(&self) -> Attention {
            self.kind
        }

        fn check(&self, first: usize, rows: usize) -> Result<(), Error> {
            if first + rows > self.capacity {
                return Err(Error::CacheShape);
            }
            Ok(())
        }
    }

    /// Adapted from `layer.zig:593` "cuda_layer declarations compile on a host
    /// without kernels": pins the host declarations and the segment/cache
    /// refusals `checkSegs` raises (device kernels stay a gap).
    #[test]
    fn cuda_layer_host_declarations_and_check_segs() {
        let mut c = Fp8Config::default();
        c.kind[0] = Attention::Indexed;
        let cache = FakeCache {
            kind: Attention::Indexed,
            capacity: 32,
        };
        let one = Seg {
            row0: 0,
            rows: 4,
            first: 8,
            cache,
        };
        assert_eq!(check_segs(&c, 0, 4, &one, &[]), Ok(1));
        let a = Seg {
            row0: 0,
            rows: 2,
            first: 0,
            cache,
        };
        let b = Seg {
            row0: 2,
            rows: 3,
            first: 10,
            cache,
        };
        assert_eq!(check_segs(&c, 0, 5, &one, &[a, b]), Ok(2));
        // gap
        let gap = Seg { row0: 3, ..b };
        assert_eq!(check_segs(&c, 0, 5, &one, &[a, gap]), Err(Error::ScratchShape));
        // total mismatch
        assert_eq!(check_segs(&c, 0, 6, &one, &[a, b]), Err(Error::ScratchShape));
        // wrong cache kind (layer 0 is indexed, sliding cache)
        let sliding_cache = FakeCache {
            kind: Attention::Sliding,
            capacity: 32,
        };
        let wrong = Seg {
            cache: sliding_cache,
            ..a
        };
        assert_eq!(check_segs(&c, 0, 2, &one, &[wrong]), Err(Error::CacheShape));
        // cache's own extent refusal
        let past = Seg { first: 31, ..a };
        assert_eq!(check_segs(&c, 0, 2, &one, &[past]), Err(Error::CacheShape));
        // too many segments
        let many = vec![
            Seg {
                row0: 0,
                rows: 0,
                first: 0,
                cache
            };
            MAX_SEGS + 1
        ];
        assert_eq!(check_segs(&c, 0, 0, &one, &many), Err(Error::ScratchShape));
        assert_eq!(check_segs(&c, MAX_LAYERS, 0, &one, &[]), Err(Error::BadLayer));
        // layer entry shape check
        assert_eq!(check_forward_shape(2, 1, 2, 3072, 3072, 4, 8, true), Ok(()));
        assert_eq!(
            check_forward_shape(2, 1, 2, 3072, 3072, 4, 8, false),
            Err(Error::MissingAllReduce)
        );
        assert_eq!(
            check_forward_shape(2, 1, 4, 3072, 3072, 4, 8, true),
            Err(Error::ScratchShape)
        );
        assert_eq!(MAX_SEGS, 32);
        assert_eq!(NextBoundary::default(), NextBoundary::PostOnly);
    }
}
