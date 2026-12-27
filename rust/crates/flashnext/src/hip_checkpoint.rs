//! The checkpoint as core/quant reads it for the HIP loader: tensors by
//! name, code widths from the config.
//!
//! Port of `zig/src/families/flashnext/hip/checkpoint_tables.zig` (48 lines)
//! and its test.

use tensorfold_core::checkpoint::{Checkpoint, CheckpointError};
use tensorfold_core::quant::mlx_widths::Width;
use tensorfold_safetensors::Tensor;

use crate::config::{self, Config};

/// Why a width lookup refused.
#[derive(Debug, PartialEq)]
pub enum Error {
    UnsupportedQuantization,
    Config(config::Error),
}

impl From<config::Error> for Error {
    fn from(e: config::Error) -> Self {
        Error::Config(e)
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::UnsupportedQuantization => f.write_str("UnsupportedQuantization"),
            Error::Config(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for Error {}

/// The minimal checkpoint surface the width table needs.
pub trait TablesSource {
    fn has(&self, key: &str) -> bool;
}

impl TablesSource for Checkpoint {
    fn has(&self, key: &str) -> bool {
        Checkpoint::has(self, key)
    }
}

/// A checkpoint's tensors paired with the config's declared widths.
///
/// Upstream: `checkpoint_tables.zig:7  pub fn Tables`.
#[derive(Clone, Copy)]
pub struct Tables<'a, S: TablesSource> {
    pub ck: &'a S,
    pub cfg: &'a Config,
}

impl<S: TablesSource> Tables<'_, S> {
    /// Upstream: `checkpoint_tables.zig:16  pub fn has`.
    #[must_use]
    pub fn has(&self, key: &str) -> bool {
        self.ck.has(key)
    }

    /// The width core/quant reads `key`'s words and group tables with.
    ///
    /// Upstream: `checkpoint_tables.zig:21  pub fn width`.
    pub fn width(&self, key: &str) -> Result<Width, Error> {
        let spec = self
            .cfg
            .quantization(key)?
            .ok_or(Error::UnsupportedQuantization)?;
        Ok(Width {
            bits: spec.bits,
            group: spec.group as u16,
        })
    }
}

impl<'a> Tables<'a, Checkpoint> {
    /// Upstream: `checkpoint_tables.zig:12  pub fn get`.
    pub fn get(&self, key: &str) -> Result<Tensor<'_>, CheckpointError> {
        self.ck.get(key)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURE: &[u8] = include_bytes!("../fixtures/config.json");

    struct Fake;

    impl TablesSource for Fake {
        fn has(&self, _key: &str) -> bool {
            false
        }
    }

    /// Mirrors `checkpoint_tables.zig:31  test "a projection's width comes from the config's table"`.
    #[test]
    fn projection_width_comes_from_config_table() {
        let c = config::parse(FIXTURE).unwrap();
        let fake = Fake;
        let t = Tables { ck: &fake, cfg: &c };
        let w = t
            .width("language_model.model.layers.0.linear_attn.in_proj_qkv")
            .unwrap();
        assert_eq!(w.bits, 6);
        assert_eq!(w.group, 32);
        assert!(!t.has("x"));
    }
}
