//! FlashNext's load admission: config, shape, widths and index fixtures
//! checked without any device or checkpoint payload.
//!
//! Port of `zig/src/families/flashnext/load_admission.zig` (109 lines) and
//! its test (`load_admission_test.zig` — the fixtures embedded byte-identical
//! under `fixtures/`).

use crate::config::Error as ConfigError;
use crate::index;

/// Upstream: load_admission.zig:9  problem.
pub const PROBLEM: &str = "Flash Next runtime kernels read MLX affine 2- to 8-bit weights in groups of 32, 64 or 128 (n-gram tables in groups that divide a row); the log names the first other one";
/// Upstream: load_admission.zig:11  stored_problem.
pub const STORED_PROBLEM: &str = "the checkpoint's stored weights contradict the widths its config declares, or a layout one kernel reads at one width differs; the log names the first one";
/// Upstream: load_admission.zig:12  speed_up_problem.
pub const SPEED_UP_PROBLEM: &str = "speed-up mode (two Macs) splits the 6-bit group-32 kernels only; serve this checkpoint on one Mac";
/// Upstream: load_admission.zig:13  scale_problem.
pub const SCALE_PROBLEM: &str = "an n-gram table scale must be one finite, nonzero value; the log names it";
/// Upstream: load_admission.zig:14  shape_problem.
pub const SHAPE_PROBLEM: &str = "Flash Next Metal supports the 125B and Qwen4-35B-A3B checkpoint shapes only; the log names the first mismatched field";
/// Upstream: load_admission.zig:15  runtime_shape_problem.
pub const RUNTIME_SHAPE_PROBLEM: &str = "Qwen4-35B-A3B geometry is recognized and budgeted, but Metal execution is not enabled yet";

const FSR_NEEDS_SINGLE_DEVICE: &str =
    "FSR SSD residency requires one Metal device; --speed-up and TF_FLASHNEXT_TP are unsupported";
const EXPERT_POOL_PROBLEM: &str =
    "--ssd-experts must hold a complete layer union; raise its GiB budget";
const CACHE_BYPASS_PROBLEM: &str =
    "FSR requires F_NOCACHE; the checkpoint could not enable page-cache-bypassing reads";

/// Upstream `problemFor` maps a closed error set to the human refusal; Zig's
/// `anyerror` has no Rust twin, so each refusal type implements [`Problem`].
pub trait Problem {
    /// The user-facing refusal for this error, or `None` when upstream leaves
    /// it unmapped.
    fn problem(&self) -> Option<&'static str>;
}

/// Upstream: load_admission.zig:18  problemFor — the human refusal for the
/// errors that have one.
pub fn problem_for<E: Problem + ?Sized>(err: &E) -> Option<&'static str> {
    err.problem()
}

impl Problem for ConfigError {
    fn problem(&self) -> Option<&'static str> {
        match self {
            ConfigError::Affine(e) => e.problem(),
            ConfigError::UnsupportedAffineMode | ConfigError::UnsupportedQuantization => {
                Some(PROBLEM)
            }
            ConfigError::MissingFlashTensor
            | ConfigError::IncompleteFlashAffine
            | ConfigError::MissingFlashField => None,
            _ => None,
        }
    }
}

impl Problem for crate::affine::Error {
    fn problem(&self) -> Option<&'static str> {
        match self {
            Self::UnsupportedFlashAffineKernel
            | Self::UnsupportedAffineBits
            | Self::UnsupportedAffineGroup => Some(PROBLEM),
            Self::InvalidAffineWidth => Some(STORED_PROBLEM),
        }
    }
}

impl Problem for crate::affine::MetadataError {
    fn problem(&self) -> Option<&'static str> {
        match self {
            Self::InvalidAffineRank
            | Self::InvalidAffineStorage
            | Self::InvalidAffineWidth
            | Self::InvalidAffineByteCount
            | Self::InvalidAffineShape => Some(STORED_PROBLEM),
            Self::InvalidAffineMetadataPrecision | Self::PackedCodeOutOfBounds => None,
        }
    }
}

impl Problem for crate::widths::Error {
    fn problem(&self) -> Option<&'static str> {
        match self {
            Self::UnsupportedAffineMode => Some(PROBLEM),
            Self::ConflictingAffineAlias => None,
        }
    }
}

impl Problem for crate::widths::ShapedError {
    fn problem(&self) -> Option<&'static str> {
        match self {
            Self::UnsupportedQuantization => Some(PROBLEM),
            Self::UnquantizedAffineTensor => Some(STORED_PROBLEM),
            Self::Spec(e) => e.problem(),
            Self::Metadata(e) => e.problem(),
        }
    }
}

impl Problem for crate::engine_widths::Error {
    fn problem(&self) -> Option<&'static str> {
        match self {
            Self::UnquantizedAffineTensor | Self::ExpertGateUpWidths | Self::NgramTableWidths => {
                Some(STORED_PROBLEM)
            }
            Self::Config(e) => e.problem(),
            Self::Widths(e) => e.problem(),
            Self::Warm(_) | Self::Attach(_) => None,
        }
    }
}

impl Problem for crate::index::IndexError {
    fn problem(&self) -> Option<&'static str> {
        match self {
            Self::Config(e) => e.problem(),
            Self::InvalidFlashIndex | Self::UnsafeFlashShard => None,
        }
    }
}

impl Problem for crate::shape::UnsupportedFlashShape {
    fn problem(&self) -> Option<&'static str> {
        Some(SHAPE_PROBLEM)
    }
}

impl Problem for crate::window_config::WindowError {
    fn problem(&self) -> Option<&'static str> {
        match self {
            Self::FsrNeedsSingleMetalDevice => Some(FSR_NEEDS_SINGLE_DEVICE),
            _ => None,
        }
    }
}

impl Problem for crate::fsr_layout::Error {
    fn problem(&self) -> Option<&'static str> {
        match self {
            Self::ExpertPoolTooSmall => Some(EXPERT_POOL_PROBLEM),
            Self::Memory(e) => e.problem(),
            _ => None,
        }
    }
}

impl Problem for crate::load_memory::Error {
    fn problem(&self) -> Option<&'static str> {
        match self {
            Self::FlashNextMemoryShortfall => Some(crate::load_memory::OPTIONS),
            _ => None,
        }
    }
}

impl Problem for crate::load_weights::Error {
    fn problem(&self) -> Option<&'static str> {
        match self {
            Self::UnsupportedQuantization => Some(PROBLEM),
            Self::Config(e) => e.problem(),
            _ => None,
        }
    }
}

impl Problem for crate::pack::Error {
    fn problem(&self) -> Option<&'static str> {
        match self {
            Self::NgramTableScale => Some(SCALE_PROBLEM),
            _ => None,
        }
    }
}

impl Problem for crate::ple_scale::ScaleError {
    fn problem(&self) -> Option<&'static str> {
        match self {
            Self::NgramTableScale => Some(SCALE_PROBLEM),
        }
    }
}

impl Problem for crate::pack_lane::PackError {
    fn problem(&self) -> Option<&'static str> {
        match self {
            Self::LaneRowsNotFours => Some(STORED_PROBLEM),
        }
    }
}

impl Problem for crate::pack_lane::RunError {
    fn problem(&self) -> Option<&'static str> {
        match self {
            Self::TooManyLaneMembers => Some(STORED_PROBLEM),
            _ => None,
        }
    }
}

impl Problem for crate::pack_widen::Error {
    fn problem(&self) -> Option<&'static str> {
        match self {
            Self::UnsupportedQuantization => Some(PROBLEM),
            _ => None,
        }
    }
}

/// Load-path refusals with no surviving Rust error enum of their own
/// (upstream `load_admission.problemFor` arms `:19`-`:32`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostRefusal {
    SpeedUpNeeds6Bit32,
    UnsupportedFlashShapeRuntime,
    BareTextPleOnSsdUnsupported,
    BareTextSsdExpertsUnsupported,
    BareTextFsrTraceUnsupported,
    FsrNeedsSingleMetalDevice,
    ExpertPoolTooSmall,
    ActiveUnionExceedsPool,
    CacheBypassFailed,
}

impl Problem for HostRefusal {
    fn problem(&self) -> Option<&'static str> {
        Some(match self {
            Self::SpeedUpNeeds6Bit32 => SPEED_UP_PROBLEM,
            Self::UnsupportedFlashShapeRuntime => RUNTIME_SHAPE_PROBLEM,
            Self::BareTextPleOnSsdUnsupported => FsrError::BareTextPleOnSsdUnsupported.message(),
            Self::BareTextSsdExpertsUnsupported => FsrError::BareTextSsdExpertsUnsupported.message(),
            Self::BareTextFsrTraceUnsupported => FsrError::BareTextFsrTraceUnsupported.message(),
            Self::FsrNeedsSingleMetalDevice => FSR_NEEDS_SINGLE_DEVICE,
            Self::ExpertPoolTooSmall | Self::ActiveUnionExceedsPool => EXPERT_POOL_PROBLEM,
            Self::CacheBypassFailed => CACHE_BYPASS_PROBLEM,
        })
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
    WidthsTable(crate::widths::Error),
    Tfq3(crate::tfq3_files::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Config(e) => write!(f, "{e}"),
            Error::Index(e) => write!(f, "{e}"),
            Error::Io => write!(f, "the config or index would not read"),
            Error::Shape(e) => write!(f, "{e}"),
            Error::Widths(e) => write!(f, "{e}"),
            Error::WidthsTable(e) => write!(f, "{e}"),
            Error::Tfq3(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for Error {}

impl Problem for Error {
    fn problem(&self) -> Option<&'static str> {
        match self {
            Error::Config(e) => e.problem(),
            Error::Index(e) => e.problem(),
            Error::Shape(e) => e.problem(),
            Error::Widths(e) => e.problem(),
            Error::WidthsTable(e) => e.problem(),
            Error::Io | Error::Tfq3(_) => None,
        }
    }
}

/// What metadata-only admission learned (upstream load_admission.zig:49).
#[derive(Clone, Debug)]
pub struct Admitted {
    pub shape: crate::shape::Shape,
    pub has_mtp: bool,
    pub bare_text: bool,
    pub widths: crate::engine_widths::Set,
}

fn log_refusal(refusal: &index::Refusal) {
    if let Some(w) = refusal.width {
        eprintln!(
            "Flash Next load: {}: {}-bit group {} has no Flash Next device kernel",
            refusal.name(),
            w.bits,
            w.group
        );
    } else if !refusal.name().is_empty() {
        eprintln!(
            "Flash Next load: {}: stored affine but declared unquantized",
            refusal.name()
        );
    }
}

/// Upstream: load_admission.zig:35  check.
pub fn check(directory: &str) -> Result<(), Error> {
    check_admitted(directory).map(|_| ())
}

/// Upstream: load_admission.zig:39  checkAdmitted.
pub fn check_admitted(directory: &str) -> Result<Admitted, Error> {
    let mut refusal = index::Refusal::default();
    let admitted = inspect_with(directory, &mut refusal);
    if admitted.is_err() {
        log_refusal(&refusal);
    }
    admitted
}

/// Upstream: load_admission.zig:71  checkWith — admits both supported
/// Flash Next checkpoint geometries (125B and Qwen4-35B-A3B).
pub fn check_with(directory: &str, refusal: &mut index::Refusal) -> Result<(), Error> {
    check_with_admitted(directory, refusal).map(|_| ())
}

/// Upstream: load_admission.zig:76  checkWithAdmitted.
pub fn check_with_admitted(
    directory: &str,
    refusal: &mut index::Refusal,
) -> Result<Admitted, Error> {
    inspect_with(directory, refusal)
}

/// Upstream: load_admission.zig:49  inspect — config, shape and index
/// admission from metadata alone; reads no weight shard and opens no pack
/// directory.
pub fn inspect(directory: &str) -> Result<Admitted, Error> {
    let mut refusal = index::Refusal::default();
    inspect_with(directory, &mut refusal)
}

/// [`inspect`] with the caller's refusal record (upstream's `inspect` takes
/// `*index.Refusal`; `inspect` itself keeps the port's original signature).
pub fn inspect_with(
    directory: &str,
    refusal: &mut index::Refusal,
) -> Result<Admitted, Error> {
    let config = crate::config::Config::read(directory).map_err(Error::Config)?;
    let shape = match crate::shape::match_config(&config) {
        Ok(shape) => shape,
        Err(err) => {
            let near = crate::shape::nearest(&config);
            if let Some(field) = crate::shape::first_mismatch(&config, near) {
                eprintln!(
                    "Flash Next config.json: unsupported shape against {} ({field})",
                    near.name
                );
            }
            return Err(Error::Shape(err));
        }
    };
    let widths_table = crate::widths::Widths::init(&config).map_err(Error::WidthsTable)?;
    // refused before the index
    if widths_table.uniform() && !crate::widths::launched(widths_table.q.global) {
        return Err(Error::Config(ConfigError::Affine(
            crate::affine::Error::UnsupportedFlashAffineKernel,
        )));
    }
    let bytes = std::fs::read(format!("{directory}/model.safetensors.index.json"))
        .map_err(|_| Error::Io)?;
    let tfq3 = crate::tfq3_files::scan(std::path::Path::new(directory), config.layers)
        .map_err(Error::Tfq3)?;
    let inventory = index::admit_runtime_tfq3(
        &bytes,
        &config,
        &widths_table,
        refusal,
        Some(&tfq3),
    )
    .map_err(Error::Index)?;
    // The metadata-only width set stays on Admitted for the engine's existing
    // readers; admission above used the per-module table.
    let parsed: serde_json::Value = serde_json::from_slice(&bytes).map_err(|_| Error::Io)?;
    let map = parsed
        .get("weight_map")
        .and_then(serde_json::Value::as_object)
        .ok_or(Error::Io)?;
    let text_root = index::text_root(map).map_err(Error::Config)?;
    let spelling = index::ngram_spelling(map);
    let ngram_count =
        index::ngram_table_count(&config, inventory.ngram_layout).map_err(Error::Config)?;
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

impl FsrError {
    const fn message(self) -> &'static str {
        match self {
            Self::BareTextPleOnSsdUnsupported => "--ple-on-ssd is not supported for the bare text tensor layout; serve without --ple-on-ssd",
            Self::BareTextSsdExpertsUnsupported => "--ssd-experts is not supported for the bare text tensor layout; serve without --ssd-experts",
            Self::BareTextFsrTraceUnsupported => "--fsr-route-trace is not supported for the bare text tensor layout; serve without --fsr-route-trace",
        }
    }
}

impl std::fmt::Display for FsrError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.message())
    }
}
impl std::error::Error for FsrError {}

impl Problem for FsrError {
    fn problem(&self) -> Option<&'static str> {
        Some(self.message())
    }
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

/// Upstream's `checkFsr(admitted, window_config.Settings)`.
pub fn check_fsr_settings(
    admitted: &Admitted,
    settings: &crate::window_config::Settings,
) -> Result<(), FsrError> {
    if !admitted.bare_text {
        return Ok(());
    }
    if settings.ple_on_ssd {
        return Err(FsrError::BareTextPleOnSsdUnsupported);
    }
    if settings.ssd_experts.is_some() {
        return Err(FsrError::BareTextSsdExpertsUnsupported);
    }
    if settings.fsr_trace.is_some() {
        return Err(FsrError::BareTextFsrTraceUnsupported);
    }
    Ok(())
}

/// Pre-load option refusals for an admitted checkpoint shape before opening
/// any weight shard or device (upstream load_admission.zig:94 `openRefusal`).
#[must_use]
pub fn open_refusal(
    admitted: &Admitted,
    has_vision: bool,
    paired: bool,
    has_learn: bool,
    mtp_drafts: Option<u32>,
    mtp_confidence: Option<f64>,
) -> Option<&'static str> {
    if admitted.shape.id == crate::shape::Id::Qwen4_35b {
        if has_vision {
            return Some("--vision is not supported for Qwen4-35B-A3B on Metal yet; serve plain text without --vision");
        }
        if paired {
            return Some("--speed-up (two Macs) is not supported for Qwen4-35B-A3B on Metal; serve on one Mac");
        }
        if has_learn {
            return Some("--learn is not supported for Qwen4-35B-A3B on Metal yet; serve without --learn or --learn-conversations");
        }
    }
    if !admitted.has_mtp
        && (mtp_drafts.unwrap_or(0) > 0 || mtp_confidence.is_some())
    {
        return Some("this Flash Next checkpoint has no MTP draft head; serve without --mtp-drafts or --mtp-confidence");
    }
    None
}

/// Upstream `engine_load.zig:520` — speed-up mode splits only the 6/32
/// uniform format; a mixed-width checkpoint refuses before the pair opens.
pub fn check_speed_up(uniform: bool, tp_path: bool) -> Result<(), HostRefusal> {
    if tp_path && !uniform {
        return Err(HostRefusal::SpeedUpNeeds6Bit32);
    }
    Ok(())
}
