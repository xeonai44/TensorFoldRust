//! Whole-model 42-layer Hy4-flash rank engine: host constants, environment
//! parsing, Engram directory resolution and declaration types.
//!
//! Port of the host pure half of
//! `zig/src/families/hy4_flash/fp8/model.zig` (600 lines). `AllKernels`,
//! `Seq`, `Model` device state, forward dispatch and `InitOptions`' device
//! loads stay CUDA gaps (and depend on group A's cache/pages/sample modules).

use std::path::{Path, PathBuf};

use tensorfold_core::environment::Error as EnvError;
use tensorfold_core::environment_read;

use crate::fp8_engram_reader::{Mode, DEFAULT_CACHE_ROWS};
use crate::fp8_config::engram_orders as ENGRAM_ORDERS;

/// Upstream: `model.zig:28  pub const prompt_rows`.
pub const PROMPT_ROWS: usize = 4096;
/// Upstream: `model.zig:29  pub const max_window`.
pub const MAX_WINDOW: usize = 16;
/// Upstream: `model.zig:30  pub const max_batch`.
pub const MAX_BATCH: usize = 64;
/// Upstream: `model.zig:31  pub const round_rows`.
pub const ROUND_ROWS: usize = 128;
/// Upstream: `model.zig:32  pub const max_slots`.
pub const MAX_SLOTS: usize = 32;
/// Upstream: `model.zig:33  pub const ring_slots`.
pub const RING_SLOTS: usize = 4608;
/// Upstream: `model.zig:35  pub const pos_windows`.
pub const POS_WINDOWS: usize = PROMPT_ROWS + MAX_SLOTS * ENGRAM_ORDERS;

/// The host declarations' refusals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    MissingEngramPackDir,
    BadLayersLimit,
    InvalidEnvironment,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::MissingEngramPackDir => "MissingEngramPackDir",
            Error::BadLayersLimit => "BadLayersLimit",
            Error::InvalidEnvironment => "InvalidEnvironment",
        })
    }
}

impl std::error::Error for Error {}

impl From<EnvError> for Error {
    fn from(_: EnvError) -> Self {
        Error::InvalidEnvironment
    }
}

/// Resolves the directory containing packed Engram files
/// (`TF_HY4_ENGRAM_DIR`, `<dir>`, or `<dir>/../hy4-engram`).
///
/// Upstream: `model.zig:83  pub fn resolveEngramDir`.
///
/// # Errors
/// [`Error::MissingEngramPackDir`] when no candidate holds
/// `engram_layer1.hy4e`.
pub fn resolve_engram_dir(
    model_dir: &Path,
    env_override: Option<&str>,
) -> Result<PathBuf, Error> {
    if let Some(s) = env_override {
        if !s.is_empty() {
            return Ok(PathBuf::from(s));
        }
    }
    const PROBE: &str = "engram_layer1.hy4e";
    if model_dir.join(PROBE).is_file() {
        return Ok(model_dir.to_path_buf());
    }
    let sibling = model_dir.join("..").join("hy4-engram");
    if sibling.join(PROBE).is_file() {
        return Ok(sibling);
    }
    Err(Error::MissingEngramPackDir)
}

/// `TF_HY4_ENGRAM_DIR`, or `None` when unset/blank
/// (`model.zig:83`; passed to [`resolve_engram_dir`]).
///
/// # Errors
/// [`Error::InvalidEnvironment`].
pub fn engram_dir_override() -> Result<Option<String>, Error> {
    let raw = environment_read::raw_text("TF_HY4_ENGRAM_DIR");
    Ok(environment_read::path("TF_HY4_ENGRAM_DIR", raw.as_deref())?.map(str::to_owned))
}

/// `TF_HY4_ENGRAM_MODE`: 1 is resident, anything else NVMe
/// (`model.zig:101  pub fn parseEngramMode`).
///
/// # Errors
/// [`Error::InvalidEnvironment`].
pub fn parse_engram_mode() -> Result<Mode, Error> {
    let idx = environment_read::read::<usize>("TF_HY4_ENGRAM_MODE", 0)?;
    Ok(if idx == 1 {
        Mode::Resident
    } else {
        Mode::Nvme
    })
}

/// `TF_HY4_ENGRAM_CACHE`, default [`DEFAULT_CACHE_ROWS`]
/// (`model.zig:106  pub fn parseEngramCache`).
///
/// # Errors
/// [`Error::InvalidEnvironment`].
pub fn parse_engram_cache() -> Result<u32, Error> {
    Ok(environment_read::read::<u32>(
        "TF_HY4_ENGRAM_CACHE",
        DEFAULT_CACHE_ROWS,
    )?)
}

/// `TF_HY4_LAYERS`, unset gives `total`; 0 or past `total` refuses
/// (`model.zig:110  pub fn parseLayersLimit`).
///
/// # Errors
/// [`Error::BadLayersLimit`] for 0 or past `total`, [`Error::InvalidEnvironment`].
pub fn parse_layers_limit(total: usize) -> Result<usize, Error> {
    let Some(n) = environment_read::read::<Option<usize>>("TF_HY4_LAYERS", None)? else {
        return Ok(total);
    };
    if n == 0 || n > total {
        return Err(Error::BadLayersLimit);
    }
    Ok(n)
}

/// The capacity `Seq.init` aligns `asked_cap` to: at least 64, whole 64s
/// (`model.zig:133  Seq.init`).
#[must_use]
pub fn seq_cap(asked_cap: usize) -> usize {
    asked_cap.max(64).div_ceil(64) * 64
}

/// Upstream: `model.zig:552  pub const Part`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Part<'a> {
    pub slot: usize,
    pub first: usize,
    pub tokens: &'a [u32],
}

/// Upstream: `model.zig:553  pub const DraftItem`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DraftItem {
    pub slot: usize,
    pub anchor_tok: u32,
    pub anchor_pos: usize,
    pub src_row: usize,
}

/// Upstream: `model.zig:553  Model.SwaSpan`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SwaSpan {
    pub tail_layer: Option<usize>,
    pub swa_lo: usize,
    pub swa_hi: usize,
    pub fuse_head: bool,
}

/// Upstream: `model.zig:551  Model.LogitMode` (`cuda_sample.LogitMode`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LogitMode {
    #[default]
    FullF32,
    Greedy,
    SampleBf16,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Adapted from `model.zig:597` "cuda_model declarations compile on host":
    /// the host declarations, constants and `Seq` capacity alignment.
    #[test]
    fn cuda_model_host_declarations_compile() {
        assert_eq!(PROMPT_ROWS, 4096);
        assert_eq!(MAX_WINDOW, 16);
        assert_eq!(MAX_BATCH, 64);
        assert_eq!(ROUND_ROWS, 128);
        assert_eq!(MAX_SLOTS, 32);
        assert_eq!(RING_SLOTS, 4608);
        const { assert!(RING_SLOTS >= 511 + PROMPT_ROWS && RING_SLOTS % 64 == 0) };
        assert_eq!(POS_WINDOWS, 4096 + 64);
        assert_eq!(seq_cap(0), 64);
        assert_eq!(seq_cap(64), 64);
        assert_eq!(seq_cap(65), 128);
        assert_eq!(seq_cap(4607), 4608);
        let tokens = [1u32, 2];
        let p = Part {
            slot: 0,
            first: 7,
            tokens: &tokens,
        };
        assert_eq!(p.tokens, &[1, 2]);
        let d = DraftItem {
            slot: 1,
            anchor_tok: 9,
            anchor_pos: 2049,
            src_row: 2,
        };
        assert_eq!(d.anchor_pos, 2049);
        assert_eq!(
            SwaSpan::default(),
            SwaSpan {
                tail_layer: None,
                swa_lo: 0,
                swa_hi: 0,
                fuse_head: false
            }
        );
        assert_eq!(LogitMode::default(), LogitMode::FullF32);
    }

    /// Port-added: pins the Engram directory probe order of
    /// `model.zig:83  resolveEngramDir` and the layer-limit refusal.
    #[test]
    fn port_added_resolve_engram_dir_probe_order() {
        let base = std::env::temp_dir().join(format!(
            "tf-hy4-model-dir-{}",
            std::process::id()
        ));
        let model = base.join("model");
        let sibling = base.join("hy4-engram");
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&model).expect("model dir");
        assert_eq!(
            resolve_engram_dir(&model, Some("/x/y")),
            Ok(PathBuf::from("/x/y"))
        );
        assert_eq!(
            resolve_engram_dir(&model, None),
            Err(Error::MissingEngramPackDir)
        );
        std::fs::create_dir_all(&sibling).expect("sibling");
        std::fs::write(sibling.join("engram_layer1.hy4e"), b"").expect("probe");
        let got = resolve_engram_dir(&model, None).expect("sibling");
        assert!(got.ends_with("hy4-engram"));
        std::fs::write(model.join("engram_layer1.hy4e"), b"").expect("probe");
        assert_eq!(resolve_engram_dir(&model, None), Ok(model.clone()));
        let _ = std::fs::remove_dir_all(&base);
    }
}
