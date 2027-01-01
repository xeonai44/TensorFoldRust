//! The fabric over the released two-rank Group and its existing liveness
//! channel, host side: the settings agreement check and the host admission
//! preconditions of `Existing.init`.
//!
//! Port of the host slice of `zig/src/fabric/tp/existing.zig` (64 lines). The
//! CUDA group gather, `Nccl.borrow`, abort/failure hooks and transport owners
//! stay device gaps.

use super::config::{Backend, Config};

/// Why the pair settings or gathered records do not agree (upstream's error
/// names `Invalid` and `Mismatch`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExistingError {
    Invalid,
    Mismatch,
}

impl std::fmt::Display for ExistingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            ExistingError::Invalid => "Invalid",
            ExistingError::Mismatch => "Mismatch",
        })
    }
}

impl std::error::Error for ExistingError {}

/// Host preconditions of `Existing.init` (`existing.zig:14`-`:16`): resolve
/// the config, then require NCCL, world 2, the local group's rank, and a
/// two-rank group. The device borrow `Nccl.borrow` is not ported.
pub fn admit_config(
    requested: &Config,
    group_rank: u32,
    group_world: u32,
) -> Result<Config, ExistingError> {
    let cfg = requested.clone().resolved();
    if cfg.backend != Backend::Nccl || cfg.world != 2 || cfg.rank != group_rank || group_world != 2
    {
        return Err(ExistingError::Invalid);
    }
    Ok(cfg)
}

/// Two gathered 64-byte records (checkpoint bytes then `Config.digest()`)
/// must be equal and there must be exactly two ranks.
///
/// Upstream: `existing.zig:48  pub fn check`.
pub fn check(records: &[[u8; 64]]) -> Result<(), ExistingError> {
    if records.len() != 2 {
        return Err(ExistingError::Invalid);
    }
    if records[0] != records[1] {
        return Err(ExistingError::Mismatch);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tp::config::GraphSettings;

    /// Upstream: `existing.zig:53  test "existing two-rank transport refuses
    /// asymmetric effective caches and checkpoint bytes"`.
    #[test]
    fn existing_two_rank_transport_refuses_asymmetric_effective_caches_and_checkpoint_bytes() {
        let mut records = [[0u8; 64]; 2];
        let on = Config {
            graph_cache: Some(GraphSettings {
                max: 8,
                hold: false,
            }),
            ..Config::default()
        };
        let off = Config {
            graph_cache: Some(GraphSettings {
                max: 8,
                hold: false,
            }),
            graph_cache_env: Some("off".to_string()),
            ..Config::default()
        };
        records[0][32..].copy_from_slice(&on.digest());
        records[1][32..].copy_from_slice(&off.digest());
        assert_eq!(check(&records), Err(ExistingError::Mismatch));
        records[1] = records[0];
        assert_eq!(check(&records), Ok(()));
        records[1][0] = 1;
        assert_eq!(check(&records), Err(ExistingError::Mismatch));
    }

    /// Port-added: wrong record counts, checkpoint byte differences and the
    /// host preconditions of `Existing.init`.
    #[test]
    fn record_count_checkpoint_bytes_and_init_preconditions_are_checked() {
        let ok = [[7u8; 64]; 2];
        assert_eq!(check(&ok), Ok(()));
        assert_eq!(check(&[]), Err(ExistingError::Invalid));
        assert_eq!(check(&ok[..1]), Err(ExistingError::Invalid));
        let three = [[7u8; 64]; 3];
        assert_eq!(check(&three), Err(ExistingError::Invalid));
        let mut differ = ok;
        differ[1][63] = 8;
        assert_eq!(check(&differ), Err(ExistingError::Mismatch));

        let cfg = Config {
            world: 2,
            rank: 1,
            graph_cache_env: Some("off".to_string()),
            ..Config::default()
        };
        let admitted = admit_config(&cfg, 1, 2).expect("two-rank nccl");
        assert_eq!(admitted.rank, 1);
        assert_eq!(admitted.world, 2);
        assert_eq!(
            admit_config(&cfg, 0, 2).unwrap_err(),
            ExistingError::Invalid
        );
        assert_eq!(
            admit_config(&cfg, 1, 3).unwrap_err(),
            ExistingError::Invalid
        );
        let wrong_world = Config {
            world: 3,
            ..cfg.clone()
        };
        assert_eq!(
            admit_config(&wrong_world, 1, 2).unwrap_err(),
            ExistingError::Invalid
        );
        let wrong_backend = Config {
            backend: Backend::Mailbox,
            ..cfg.clone()
        };
        assert_eq!(
            admit_config(&wrong_backend, 1, 2).unwrap_err(),
            ExistingError::Invalid
        );
        let roce = Config {
            backend: Backend::Roce,
            ..cfg
        };
        assert_eq!(
            admit_config(&roce, 1, 2).unwrap_err(),
            ExistingError::Invalid
        );
    }
}
