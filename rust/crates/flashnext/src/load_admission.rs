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
    Shape(crate::shape::UnsupportedFlashShape),
    Widths(crate::engine_widths::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Config(e) => write!(f, "{e}"),
            Error::Index(e) => write!(f, "{e}"),
            Error::Io => write!(f, "the config or index would not read"),
            Error::Shape(e) => write!(f, "{e}"),
            Error::Widths(e) => write!(f, "{e}"),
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

/// What metadata-only admission learned (upstream load_admission.zig:49).
#[derive(Clone, Debug)]
pub struct Admitted {
    pub shape: crate::shape::Shape,
    pub has_mtp: bool,
    pub bare_text: bool,
    pub widths: crate::engine_widths::Set,
}

/// FSR-related serving options whose bare-text behavior is checked before
/// packs or devices are created (upstream window_config.zig's three fields).
#[derive(Clone, Copy, Debug, Default)]
pub struct FsrOptions<'a> {
    pub ple_on_ssd: bool,
    pub ssd_experts: Option<u64>,
    pub fsr_trace: Option<&'a str>,
}

/// A bare-text checkpoint cannot serve the FSR catalog's prefixed tensors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FsrError {
    BareTextPleOnSsdUnsupported,
    BareTextSsdExpertsUnsupported,
    BareTextFsrTraceUnsupported,
}

impl std::fmt::Display for FsrError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::BareTextPleOnSsdUnsupported => "--ple-on-ssd is not supported for the bare text tensor layout; serve without --ple-on-ssd",
            Self::BareTextSsdExpertsUnsupported => "--ssd-experts is not supported for the bare text tensor layout; serve without --ssd-experts",
            Self::BareTextFsrTraceUnsupported => "--fsr-route-trace is not supported for the bare text tensor layout; serve without --fsr-route-trace",
        })
    }
}
impl std::error::Error for FsrError {}

/// Config, shape and index admission from metadata alone. This does not
/// replace [`check`]'s runtime affine gate; it reads no weight shard.
pub fn inspect(directory: &str) -> Result<Admitted, Error> {
    let config = crate::config::Config::read(directory).map_err(Error::Config)?;
    let shape = crate::shape::match_config(&config).map_err(Error::Shape)?;
    let bytes = std::fs::read(format!("{directory}/model.safetensors.index.json")).map_err(|_| Error::Io)?;
    let inventory = index::admit(&bytes, &config).map_err(Error::Index)?;
    let parsed: serde_json::Value = serde_json::from_slice(&bytes).map_err(|_| Error::Io)?;
    let map = parsed.get("weight_map").and_then(serde_json::Value::as_object).ok_or(Error::Io)?;
    let text_root = index::text_root(map).map_err(Error::Config)?;
    let spelling = index::ngram_spelling(map);
    let ngram_count = index::ngram_table_count(&config, inventory.ngram_layout).map_err(Error::Config)?;
    let widths = crate::engine_widths::read_for(
        &config,
        text_root,
        spelling,
        ngram_count,
        &[],
        false,
        inventory.has_mtp,
    )
    .map_err(Error::Widths)?;
    Ok(Admitted {
        shape,
        has_mtp: inventory.has_mtp,
        bare_text: inventory.bare_text,
        widths,
    })
}

/// Reject FSR options for bare text before packs or device creation
/// (upstream load_admission.zig:77  checkFsr).
pub fn check_fsr(admitted: &Admitted, options: &FsrOptions<'_>) -> Result<(), FsrError> {
    if !admitted.bare_text {
        return Ok(());
    }
    if options.ple_on_ssd {
        return Err(FsrError::BareTextPleOnSsdUnsupported);
    }
    if options.ssd_experts.is_some() {
        return Err(FsrError::BareTextSsdExpertsUnsupported);
    }
    if options.fsr_trace.is_some() {
        return Err(FsrError::BareTextFsrTraceUnsupported);
    }
    Ok(())
}
