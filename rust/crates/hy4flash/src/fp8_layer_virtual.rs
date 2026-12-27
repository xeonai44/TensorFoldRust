//! Single-GPU virtual-rank (`world` 1, 2, 4) DecoderLayer runner: host
//! rank-set and scratch checks.
//!
//! Port of the host pure half of
//! `zig/src/families/hy4_flash/fp8/layer_virtual.zig` (88 lines). The
//! `forwardVirtual` kernel sequence and `WorldLayer`'s device weight loading
//! stay CUDA gaps; the refusal checks it performs before launching are
//! complete here.

use crate::fp8_config::Config as Fp8Config;
use crate::fp8_partition::max_world as MAX_WORLD;

/// The virtual-rank refusals (upstream's error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnsupportedWorld,
    ScratchShape,
    BadRankSet,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::UnsupportedWorld => "UnsupportedWorld",
            Error::ScratchShape => "ScratchShape",
            Error::BadRankSet => "BadRankSet",
        })
    }
}

impl std::error::Error for Error {}

/// One virtual rank's host identity (`cl.Layer`'s fields read by
/// `forwardVirtual`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RankInfo {
    pub layer_idx: usize,
    pub rank: usize,
    pub world: usize,
}

/// The checks `forwardVirtual` runs before any launch
/// (`layer_virtual.zig:17-23`).
///
/// # Errors
/// [`Error::UnsupportedWorld`] for a world outside 1/2/4 or one disagreeing
/// with the scratch world; [`Error::ScratchShape`] for a hidden mismatch or
/// rows past `max_rows`; [`Error::BadRankSet`] when the ranks do not name the
/// same layer in rank order.
pub fn check_virtual(
    c: &Fp8Config,
    ranks: &[RankInfo],
    scratch_world: usize,
    scratch_hidden: usize,
    scratch_max_rows: usize,
    rows: usize,
) -> Result<(), Error> {
    let world = ranks.len();
    if (world != 1 && world != 2 && world != 4) || world != scratch_world || world > MAX_WORLD {
        return Err(Error::UnsupportedWorld);
    }
    if c.hidden != scratch_hidden || rows > scratch_max_rows {
        return Err(Error::ScratchShape);
    }
    let head = ranks[0];
    for (i, rk) in ranks.iter().enumerate() {
        if rk.layer_idx != head.layer_idx || rk.rank != i || rk.world != world {
            return Err(Error::BadRankSet);
        }
    }
    Ok(())
}

/// Host shape description of `WorldLayer` (`layer_virtual.zig:60`): the world
/// and `world` rank slices; the `cl.Layer` device weights are the gap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorldLayerShape {
    pub world: usize,
    pub layer_idx: usize,
}

impl WorldLayerShape {
    /// The world check of `WorldLayer.load` (`layer_virtual.zig:64`).
    ///
    /// # Errors
    /// [`Error::UnsupportedWorld`].
    pub fn new(world: usize, layer_idx: usize) -> Result<WorldLayerShape, Error> {
        if world != 1 && world != 2 && world != 4 {
            return Err(Error::UnsupportedWorld);
        }
        Ok(WorldLayerShape { world, layer_idx })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: pins the virtual-rank world/rank/scratch refusal checks of
    /// `layer_virtual.zig` (it has no upstream test block; the device forward
    /// sequence is the documented gap).
    #[test]
    fn port_added_virtual_rank_checks() {
        let c = Fp8Config::default();
        let ranks = [
            RankInfo {
                layer_idx: 3,
                rank: 0,
                world: 2,
            },
            RankInfo {
                layer_idx: 3,
                rank: 1,
                world: 2,
            },
        ];
        assert_eq!(check_virtual(&c, &ranks, 2, 3072, 8, 4), Ok(()));
        assert_eq!(check_virtual(&c, &ranks, 4, 3072, 8, 4), Err(Error::UnsupportedWorld));
        assert_eq!(
            check_virtual(&c, &ranks, 2, 2048, 8, 4),
            Err(Error::ScratchShape)
        );
        assert_eq!(
            check_virtual(&c, &ranks, 2, 3072, 2, 4),
            Err(Error::ScratchShape)
        );
        let mut bad = ranks;
        bad[1].rank = 0;
        assert_eq!(check_virtual(&c, &bad, 2, 3072, 8, 4), Err(Error::BadRankSet));
        let mut bad = ranks;
        bad[1].layer_idx = 4;
        assert_eq!(check_virtual(&c, &bad, 2, 3072, 8, 4), Err(Error::BadRankSet));
        let three = [
            RankInfo {
                layer_idx: 3,
                rank: 0,
                world: 3
            };
            3
        ];
        assert_eq!(
            check_virtual(&c, &three, 3, 3072, 8, 0),
            Err(Error::UnsupportedWorld)
        );
        assert_eq!(WorldLayerShape::new(4, 0).map(|w| w.world), Ok(4));
        assert_eq!(WorldLayerShape::new(3, 0), Err(Error::UnsupportedWorld));
    }
}
