//! FlashNext's load admission: config and index fixtures checked without
//! any device or checkpoint payload.
//!
//! Port of `zig/src/families/flashnext/load_admission.zig` (28 lines) and
//! its test (`load_admission_test.zig`, 126 lines — the fixtures embedded
//! byte-identical under `fixtures/`).

use crate::config::Error as ConfigError;
use crate::index;

/// Upstream: load_admission.zig:6  problem.
pub const PROBLEM: &str = "Flash Next runtime kernels require the supported 6-bit affine, group_size 32 format; use a matching checkpoint";

/// Upstream: load_admission.zig:9  problemFor — the human refusal for the
/// affine refusals, nothing for the rest.
pub fn problem_for(err: &ConfigError) -> Option<&'static str> {
    match err {
        ConfigError::Affine(
            crate::affine::Error::UnsupportedFlashAffineKernel
            | crate::affine::Error::UnsupportedAffineBits
            | crate::affine::Error::UnsupportedAffineGroup,
        ) => Some(PROBLEM),
        // upstream's set names UnsupportedAffineMode here too, through the
        // runtime admission's own refusal
        ConfigError::UnsupportedAffineMode => Some(PROBLEM),
        _ => None,
    }
}

/// Why a load check refused.
#[derive(Debug)]
pub enum Error {
    Config(ConfigError),
    Index(index::IndexError),
    Io,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Config(e) => write!(f, "{e}"),
            Error::Index(e) => write!(f, "{e}"),
            Error::Io => write!(f, "the config or index would not read"),
        }
    }
}

impl std::error::Error for Error {}

/// Upstream: load_admission.zig:15  check.
pub fn check(directory: &str) -> Result<(), Error> {
    let c = crate::config::Config::read(directory).map_err(Error::Config)?;
    c.global_affine.check_flash_kernel().map_err(|e| Error::Config(ConfigError::Affine(e)))?;
    let bytes = std::fs::read(format!("{directory}/model.safetensors.index.json")).map_err(|_| Error::Io)?;
    index::admit_runtime(&bytes, &c).map_err(Error::Index)?;
    Ok(())
}
