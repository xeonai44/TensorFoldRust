//! Inkling 2 Mini's complete one-rank, text-only CUDA engine and
//! checkpoint/snapshot admission.
//!
//! Port of `zig/src/families/inkling2/cuda_native.zig` (433 lines). The host
//! registration constants, options, open/context admission checks and
//! refusal wording are ported; the CUDA engine (`open`, `openDrafter`,
//! `Owned`, `Loaded`, snapshot hooks and the device memory tests) stays a
//! documented GPU/runtime gap.

use crate::config;
use crate::r#loop as loop_mod;

/// Upstream `cuda_native.zig:14  pub const model_type`.
pub const MODEL_TYPE: &str = "inkling2_loop";
/// Upstream `cuda_native.zig:15  pub const formats`.
pub const FORMATS: [&str; 3] = ["modelopt-mixed", "tfq3", "tfq5"];
/// Upstream `cuda_native.zig:17  pub const default_context`.
pub const DEFAULT_CONTEXT: i64 = 1_048_576;
/// Upstream `cuda_native.zig:18  pub const max_segments`.
pub const MAX_SEGMENTS: u32 = 1;
/// The prompt and window row counts (`loop_engine.zig:15-16`).
pub const PROMPT_ROWS: u32 = 2048;
pub const WINDOW_ROWS: u32 = 16;
/// The stream cap (`loop_engine.zig:132  pub const max_slots`).
pub const MAX_SLOTS: u32 = 16;
/// Upstream `cuda_native.zig:21-22`.
pub const EXPLAINS_OPEN: bool = true;
pub const TAKES_DRAFTER: bool = true;

/// Upstream `cuda_native.zig:24  pub const VisionOptions`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VisionOptions {
    pub image_tokens: u32,
    pub max_images: u32,
}

/// The one precision option upstream `Options.precision` names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    Full,
}

/// One open request's host flags
/// (upstream `cuda_native.zig:26  pub const Options`). Upstream's `room`
/// callback is device-runtime state and stays a documented gap.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Options {
    pub context: usize,
    pub drafts: bool,
    pub segments: usize,
    pub slide: bool,
    pub vision: Option<VisionOptions>,
    pub precision: Option<Precision>,
    pub drafter: Option<String>,
    pub tp: usize,
    pub rank: usize,
    pub master: Option<String>,
    pub master_port: u16,
}

impl Default for Options {
    fn default() -> Self {
        Options::new(0, false)
    }
}

impl Options {
    /// The flags' defaults (`segments = 1`, `tp = 1`, `rank = 0`,
    /// `master_port = 29551`; upstream `cuda_native.zig:29-38`).
    #[must_use]
    pub fn new(context: usize, drafts: bool) -> Options {
        Options {
            context,
            drafts,
            segments: 1,
            slide: false,
            vision: None,
            precision: None,
            drafter: None,
            tp: 1,
            rank: 0,
            master: None,
            master_port: 29551,
        }
    }
}

/// The refusals `explain` names (upstream `cuda_native.zig:196-206`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Inkling2LoopOneRankOnly,
    Inkling2LoopTextOnly,
    UnsupportedQuant,
    UnsupportedInkling2Taps,
    Inkling2CapturedKernels,
    Inkling2TooManyStreams,
    StructuresUnsupported,
    ChainsOnly,
    BadLoopCache,
    BuiltWithoutKernels,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::Inkling2LoopOneRankOnly => "Inkling2LoopOneRankOnly",
            Error::Inkling2LoopTextOnly => "Inkling2LoopTextOnly",
            Error::UnsupportedQuant => "UnsupportedQuant",
            Error::UnsupportedInkling2Taps => "UnsupportedInkling2Taps",
            Error::Inkling2CapturedKernels => "Inkling2CapturedKernels",
            Error::Inkling2TooManyStreams => "Inkling2TooManyStreams",
            Error::StructuresUnsupported => "StructuresUnsupported",
            Error::ChainsOnly => "ChainsOnly",
            Error::BadLoopCache => "BadLoopCache",
            Error::BuiltWithoutKernels => "BuiltWithoutKernels",
        })
    }
}

impl std::error::Error for Error {}

impl From<loop_mod::Error> for Error {
    fn from(e: loop_mod::Error) -> Self {
        match e {
            loop_mod::Error::UnsupportedQuant => Error::UnsupportedQuant,
            loop_mod::Error::Inkling2LoopOneRankOnly => Error::Inkling2LoopOneRankOnly,
            loop_mod::Error::Inkling2LoopTextOnly => Error::Inkling2LoopTextOnly,
            _ => Error::BuiltWithoutKernels,
        }
    }
}

/// The refusal wording callers see
/// (upstream `cuda_native.zig:196  pub fn explain`).
#[must_use]
pub fn explain(err: Error) -> Option<&'static str> {
    match err {
        Error::Inkling2LoopOneRankOnly => Some("Inkling 2 Mini runs at one CUDA rank with one segment; TP and multi-segment modes are refused"),
        Error::Inkling2LoopTextOnly => Some("Inkling 2 Mini is text-only on CUDA: images and --vision are refused"),
        Error::UnsupportedQuant => Some("Inkling 2 Mini EXL3 checkpoints are served on Metal only; CUDA runs ModelOpt NVFP4/MXFP8 and TFQ3/TFQ5 checkpoints"),
        Error::UnsupportedInkling2Taps => Some("the DSpark checkpoint needs Mini's four visit taps in checkpoint order"),
        Error::Inkling2CapturedKernels => Some("Inkling 2 Mini runs the engine's own kernels: unset TENSORFOLD_CUDA_KERNELS"),
        Error::Inkling2TooManyStreams => Some("Inkling 2 Mini on CUDA holds at most 16 streams: lower --parallel"),
        Error::StructuresUnsupported | Error::ChainsOnly => Some("Inkling 2 Mini serves only unconstrained, non-branching text drafts"),
        Error::BadLoopCache | Error::BuiltWithoutKernels => None,
    }
}

/// The host refusals at the top of `open`
/// (upstream `cuda_native.zig:91-93`).
///
/// # Errors
/// [`Error::Inkling2CapturedKernels`], [`Error::Inkling2LoopOneRankOnly`] or
/// [`Error::Inkling2LoopTextOnly`].
pub fn check_open(kernels: Option<&str>, o: &Options) -> Result<(), Error> {
    if kernels.is_some() {
        return Err(Error::Inkling2CapturedKernels);
    }
    if o.segments != 1 || o.tp != 1 || o.rank != 0 {
        return Err(Error::Inkling2LoopOneRankOnly);
    }
    if o.vision.is_some() {
        return Err(Error::Inkling2LoopTextOnly);
    }
    Ok(())
}

/// `open`'s context admission against a parsed config's `max_context`
/// (upstream `cuda_native.zig:104`).
///
/// # Errors
/// [`Error::BadLoopCache`].
pub fn check_context(context: usize, max_context: u32) -> Result<(), Error> {
    let c = u32::try_from(context).map_err(|_| Error::BadLoopCache)?;
    if c == 0 || c > max_context {
        return Err(Error::BadLoopCache);
    }
    Ok(())
}

/// The parsed config's host admission inside `open`
/// (upstream `cuda_native.zig:103`), keeping the loop module's refusals.
///
/// # Errors
/// [`Error::UnsupportedQuant`] or other loop load refusals.
pub fn check_admission(c: &config::Config) -> Result<(), Error> {
    loop_mod::validate_load(c, 1, false).map_err(Error::from)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda_native.zig:209  test "Mini native registration and refusal wording are explicit"`.
    #[test]
    fn mini_native_registration_and_refusal_wording_are_explicit() {
        assert_eq!("inkling2_loop", MODEL_TYPE);
        const {
            assert!(MAX_SEGMENTS == 1 && PROMPT_ROWS == 2048 && WINDOW_ROWS == 16);
            // the stream cap explain() names
            assert!(MAX_SLOTS == 16);
        }
        for err in [
            Error::Inkling2LoopOneRankOnly,
            Error::Inkling2LoopTextOnly,
            Error::Inkling2CapturedKernels,
            Error::Inkling2TooManyStreams,
        ] {
            assert!(explain(err).is_some());
        }
        assert_eq!(None, explain(Error::BadLoopCache));
    }

    /// Mirrors `cuda_native.zig:410  test "Mini CUDA admission refuses EXL3 Mini v1 and v2 checkpoints while keeping ModelOpt NVFP4"`.
    #[test]
    fn mini_cuda_admission_refuses_exl3_mini_v1_and_v2_checkpoints_while_keeping_modelopt_nvfp4() {
        let mini_json = include_bytes!("../tests/fixtures/mini_config.json");
        let mut why_ok = config::Why::default();
        let ok = config::parse(mini_json, &mut why_ok).unwrap();
        loop_mod::validate_load(&ok, 1, false).unwrap();
        assert!(explain(Error::UnsupportedQuant).is_some());
        let from = "  \"quantization_config\": {\n    \"quant_method\": \"modelopt\",\n    \"quant_algo\": \"NVFP4\"\n  }";
        let text = std::str::from_utf8(mini_json).unwrap();
        for fmt in ["inkling2-mini-exl3-v1", "inkling2-mini-exl3-v2"] {
            let to = format!(
                "  \"quantization_config\": {{\n    \"quant_method\": \"exl3\",\n    \"format\": \"{fmt}\"\n  }}"
            );
            let edited = text.replace(from, &to);
            let mut why_exl3 = config::Why::default();
            let exl3 = config::parse(edited.as_bytes(), &mut why_exl3).unwrap();
            assert_eq!(config::Quant::Exl3MiniV1, exl3.quant);
            assert_eq!(
                Err(Error::UnsupportedQuant),
                check_admission(&exl3)
            );
        }
    }

    /// Port-added: open and context host checks fire in upstream's order.
    #[test]
    fn open_and_context_checks_refuse_before_device_work() {
        let ok = Options::new(1024, true);
        check_open(None, &ok).unwrap();
        assert_eq!(
            Err(Error::Inkling2CapturedKernels),
            check_open(Some("kernels.bin"), &ok)
        );
        let mut o = ok.clone();
        o.segments = 2;
        assert_eq!(Err(Error::Inkling2LoopOneRankOnly), check_open(None, &o));
        let mut o = ok.clone();
        o.tp = 2;
        assert_eq!(Err(Error::Inkling2LoopOneRankOnly), check_open(None, &o));
        let mut o = ok.clone();
        o.rank = 1;
        assert_eq!(Err(Error::Inkling2LoopOneRankOnly), check_open(None, &o));
        let mut o = ok.clone();
        o.vision = Some(VisionOptions::default());
        assert_eq!(Err(Error::Inkling2LoopTextOnly), check_open(None, &o));
        check_context(1024, 1_048_576).unwrap();
        assert_eq!(Err(Error::BadLoopCache), check_context(0, 1_048_576));
        assert_eq!(
            Err(Error::BadLoopCache),
            check_context(1025, 1024)
        );
    }
}
