//! A GLM rank's place from its resolved launch (native/cuda_launch.zig), its weight share and NCCL's rendezvous.
//!
//! Port of `zig/src/families/glm/cuda_native_place.zig` (39 lines):
//! `Place` (:7, reused from the already-ported `cuda_start::Place`),
//! `place` (:10), `checked` (:16), `weightShare` (:23) and the inline walk
//! (:33). The weight share uses the ported `cuda_shard::Share`,
//! `config_dsa`, `cuda_thin_bytes` and `cuda_ranks::environment`.

use crate::config_dsa;
use crate::cuda_ranks;
use crate::cuda_shard::Share;
use crate::cuda_thin_bytes;

pub use crate::cuda_start::Place;

/// Why a rank's place is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    NoRank,
    TooManyRanks,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::NoRank => "NoRank",
            Error::TooManyRanks => "TooManyRanks",
        })
    }
}

impl std::error::Error for Error {}

/// The launch fields `place` reads (upstream's `anytype` `o` with `rank`,
/// `tp` and `launch_from`; `cuda_native.zig:44-61`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Launch<'a> {
    pub rank: u32,
    pub tp: u32,
    pub launch_from: &'a str,
}

/// This rank's place: `o.rank` of `o.tp`, as the launch resolved them (an empty `launch_from`: none was given).
///
/// Upstream: `cuda_native_place.zig:10  pub fn place`.
///
/// # Errors
/// [`Error::NoRank`] or [`Error::TooManyRanks`].
pub fn place(o: &Launch<'_>) -> Result<Place, Error> {
    if o.launch_from.is_empty() {
        return Err(Error::NoRank);
    }
    checked(Place {
        rank: o.rank as usize,
        world: o.tp as usize,
    })
}

/// A place the family serves: a rank inside its world, and at most `ranks.max_world` ranks.
///
/// Upstream: `cuda_native_place.zig:16  pub fn checked`.
///
/// # Errors
/// [`Error::NoRank`] for an empty world or a rank outside it,
/// [`Error::TooManyRanks`] past [`cuda_ranks::MAX_WORLD`].
pub fn checked(p: Place) -> Result<Place, Error> {
    if p.world < 1 || p.rank >= p.world {
        return Err(Error::NoRank);
    }
    if p.world > cuda_ranks::MAX_WORLD {
        return Err(Error::TooManyRanks);
    }
    Ok(p)
}

/// Bytes this rank's weights take at most: the checkpoint (TF_GLM_LAYERS: the tensors read) times its largest share.
///
/// Upstream: `cuda_native_place.zig:23  pub fn weightShare`.
#[must_use]
pub fn weight_share(dir: &str, total: u64, drafts: bool, rank: u32, world: u32) -> u64 {
    let p = match checked(Place {
        rank: rank as usize,
        world: world as usize,
    }) {
        Ok(p) => p,
        Err(_) => return total,
    };
    let Ok(bytes) = std::fs::read(std::path::Path::new(dir).join("config.json")) else {
        return total;
    };
    if bytes.len() > (1 << 24) {
        return total;
    }
    let Ok(text) = String::from_utf8(bytes) else {
        return total;
    };
    let Ok(c) = config_dsa::of(&text) else {
        return total;
    };
    let Ok(share) = Share::of(&c, p.rank, p.world) else {
        return total;
    };
    let f = share.part(&c);
    if f[1] == 0 {
        return total;
    }
    let setting = cuda_ranks::environment("TF_GLM_LAYERS");
    let whole = cuda_thin_bytes::count(
        dir,
        total,
        setting.as_deref(),
        c.layers,
        drafts && c.mtp > 0,
    );
    ((u128::from(whole) * u128::from(f[0])) / u128::from(f[1])) as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `cuda_native_place.zig:33`'s walk.
    #[test]
    fn a_place_inside_its_world_of_at_most_16_ranks_serves_a_larger_world_is_refused_by_name() {
        assert_eq!(
            checked(Place {
                rank: 15,
                world: 16
            }),
            Ok(Place {
                rank: 15,
                world: 16
            })
        );
        assert_eq!(
            checked(Place { rank: 0, world: 17 }),
            Err(Error::TooManyRanks)
        );
        assert_eq!(checked(Place { rank: 2, world: 2 }), Err(Error::NoRank));
        assert_eq!(
            place(&Launch {
                rank: 1,
                tp: 3,
                launch_from: "--tp"
            }),
            Ok(Place { rank: 1, world: 3 })
        );
        assert_eq!(
            place(&Launch {
                rank: 0,
                tp: 1,
                launch_from: ""
            }),
            Err(Error::NoRank)
        );
    }

    /// Port-added: `weight_share` keeps `total` whenever the place, config
    /// read/parse or share is refused.
    #[test]
    fn weight_share_falls_back_to_total_when_the_place_or_config_is_refused() {
        let dir = std::env::temp_dir().join(format!("tf-glm-native-place-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let text = dir.to_str().unwrap().to_string();
        let result = std::panic::catch_unwind(|| {
            assert_eq!(weight_share(&text, 1234, false, 2, 2), 1234);
            assert_eq!(weight_share(&text, 1234, false, 0, 17), 1234);
            assert_eq!(weight_share(&text, 1234, false, 0, 1), 1234);
            std::fs::write(dir.join("config.json"), b"{}").unwrap();
            assert_eq!(weight_share(&text, 1234, true, 0, 1), 1234);
        });
        let _ = std::fs::remove_dir_all(&dir);
        result.unwrap();
    }
}
