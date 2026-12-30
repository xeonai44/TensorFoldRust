//! Shares on fewer ranks (full GLM-5.3 at TP=1): a process runs each share it
//! holds as an in-process rank, same bits.
//!
//! Port of the host share-split helper of
//! `zig/src/families/glm/cuda_engine_shares.zig` (186 lines): `MAX_HELD`,
//! `Held`, `held` and its inline walk. The device/loader `Local`, `load`,
//! `deinit`, `states`, `draw` and the engine `refused` checks stay gaps.

use crate::config::Config;

/// The most shares one process holds (full GLM-5.3's three at TP=1).
///
/// Upstream: `cuda_engine_shares.zig:14  pub const max_held`.
pub const MAX_HELD: usize = 3;

/// Why the share split refused (`error.SharesNotOnRanks`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    SharesNotOnRanks,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SharesNotOnRanks")
    }
}

impl std::error::Error for Error {}

/// Shares `[first, first + count)` of `total` that rank `rank` of `world`
/// holds.
///
/// Upstream: `cuda_engine_shares.zig:19  pub const Held`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Held {
    pub first: usize,
    pub count: usize,
    pub total: usize,
}

/// `Config.shares` cut evenly over the ranks; 0 shares: one a rank
/// (GLM-5.3-Flash, its sums at each world's own cut).
///
/// Upstream: `cuda_engine_shares.zig:24  pub fn held`.
///
/// # Errors
/// [`Error::SharesNotOnRanks`] when `world` is zero, `total` does not divide
/// evenly or a rank would hold more than [`MAX_HELD`] shares.
pub fn held(c: &Config, rank: usize, world: usize) -> Result<Held, Error> {
    let total: usize = if c.shares == 0 {
        world
    } else {
        c.shares as usize
    };
    if world == 0 || total % world != 0 || total / world > MAX_HELD {
        return Err(Error::SharesNotOnRanks);
    }
    let n = total / world;
    Ok(Held {
        first: rank * n,
        count: n,
        total,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda_engine_shares.zig:180` test "full GLM-5.3's three shares:
    /// all on one rank, one each on three; two ranks and GLM-5.3-Flash's own
    /// cut".
    #[test]
    fn full_glm53_three_shares_and_glm53_flash_own_cut() {
        let dsa = Config {
            shares: 3,
            ..Config::default()
        };
        assert_eq!(
            Ok(Held {
                first: 0,
                count: 3,
                total: 3
            }),
            held(&dsa, 0, 1)
        );
        assert_eq!(
            Ok(Held {
                first: 2,
                count: 1,
                total: 3
            }),
            held(&dsa, 2, 3)
        );
        assert_eq!(Err(Error::SharesNotOnRanks), held(&dsa, 0, 2));
        assert_eq!(
            Ok(Held {
                first: 1,
                count: 1,
                total: 2
            }),
            held(&Config::default(), 1, 2)
        );
    }

    /// Port-added: zero world and over-max shares refuse.
    #[test]
    fn held_refuses_zero_world_and_too_many_shares_per_rank() {
        let c = Config {
            shares: 4,
            ..Config::default()
        };
        assert_eq!(Err(Error::SharesNotOnRanks), held(&c, 0, 0));
        assert_eq!(Err(Error::SharesNotOnRanks), held(&c, 0, 1));
        assert_eq!(
            Ok(Held {
                first: 2,
                count: 2,
                total: 4
            }),
            held(&c, 1, 2)
        );
    }
}
