//! Startup family declaration and engine open options.
//!
//! Port of `zig/src/core/engine_open.zig` (117 lines) and `zig/src/core/engine_fsr.zig`
//! (14 lines). Fields whose upstream types live in the core crate (`glp.Glp`,
//! `speech_guard.Config`) use this crate's opaque [`Feature`] seam to keep the
//! engine contract dependency-free; the default silence config has every
//! threshold unset, so `None` is its semantic equivalent.

use crate::engine::Feature;
use crate::vision::VisionOpen;
use std::path::Path;

/// A native family's model type, weight formats and explicit raw-text
/// capability.
///
/// Upstream: `engine_open.zig:10  pub const Family`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Family {
    pub model_type: &'static str,
    pub formats: &'static [&'static str],
    pub raw_text: bool,
    /// Formats it serves only for decisions (a readout head beside the
    /// checkpoint), not for chat.
    pub decision_formats: &'static [&'static str],
}

impl Family {
    /// A family with the upstream defaults: `raw_text` on, no decision formats.
    pub const fn new(model_type: &'static str, formats: &'static [&'static str]) -> Family {
        Family {
            model_type,
            formats,
            raw_text: true,
            decision_formats: &[],
        }
    }
}

impl Default for Family {
    fn default() -> Family {
        Family {
            model_type: "",
            formats: &[],
            raw_text: true,
            decision_formats: &[],
        }
    }
}

/// The math an NVFP4 checkpoint runs: its own (FP4 rows into NVFP4 layers,
/// FP8 into FP8 ones), or bf16 rows throughout.
///
/// Upstream: `engine_open.zig:18  pub const Precision = enum { checkpoint, full };`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    Checkpoint,
    Full,
}

impl Precision {
    pub fn name(self) -> &'static str {
        match self {
            Precision::Checkpoint => "checkpoint",
            Precision::Full => "full",
        }
    }

    /// `std.meta.stringToEnum(Precision, value)`.
    pub fn parse(value: &str) -> Option<Precision> {
        match value {
            "checkpoint" => Some(Precision::Checkpoint),
            "full" => Some(Precision::Full),
            _ => None,
        }
    }
}

/// Where a supported CUDA family's input embedding rows live while serving.
///
/// Upstream: `engine_open.zig:21  pub const EmbeddingResidency = enum { auto, device, host };`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EmbeddingResidency {
    #[default]
    Auto,
    Device,
    Host,
}

impl EmbeddingResidency {
    pub fn name(self) -> &'static str {
        match self {
            EmbeddingResidency::Auto => "auto",
            EmbeddingResidency::Device => "device",
            EmbeddingResidency::Host => "host",
        }
    }

    /// `std.meta.stringToEnum(EmbeddingResidency, value)`.
    pub fn parse(value: &str) -> Option<EmbeddingResidency> {
        match value {
            "auto" => Some(EmbeddingResidency::Auto),
            "device" => Some(EmbeddingResidency::Device),
            "host" => Some(EmbeddingResidency::Host),
            _ => None,
        }
    }
}

/// Which of `--tp` and `--rank` the command line named (a CUDA family's rank
/// aliases fill the rest).
///
/// Upstream: `engine_open.zig:24  pub const Given`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Given {
    pub tp: bool,
    pub rank: bool,
}

/// Where `--spill-gib` sends evicted states.
///
/// Upstream: `rows_store.zig:60  pub const Spill` (reached through
/// `engine_open.zig:71`). The lanes crate's `rows_store::Spill` is the store's
/// own copy; this open-option copy keeps `Open` dependency-free.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Spill {
    /// Every keep written behind.
    #[default]
    Off,
    /// Evictions and close.
    Evicted,
    /// Both: evictions finish.
    Finish,
}

impl Spill {
    pub fn name(self) -> &'static str {
        match self {
            Spill::Off => "off",
            Spill::Evicted => "evicted",
            Spill::Finish => "finish",
        }
    }
}

/// What a server asks of the engine it opens: the checkpoint, and the serve
/// flags an engine reads.
///
/// Upstream: `engine_open.zig:27  pub const Open = struct { ... }`. Defaults
/// mirror the Zig ones: `lanes = 8`, `drafts = true`, `drafter_bits = 4`,
/// `learn_min_free_gib = 4`, `learn_gib = 32`, `learn_daily_gib = 32`,
/// `master_port = 29551`, `tp = 1`, `Executor` flags off.
#[derive(Clone, Debug)]
pub struct Open<'a> {
    pub dir: &'a Path,
    pub model_type: &'a str,
    pub context: Option<i64>,
    pub max_frames: Option<u32>,
    /// `--silence-*`: the core `speech_guard::Config` when any threshold was
    /// given; `None` is its all-unset default.
    pub silence: Option<Feature>,
    /// Allocate an independent backbone state per speech lane; Metal Drama only.
    pub cfg_enabled: bool,
    /// Submit the two independent CFG sequences in one Metal command buffer,
    /// not vectorized GEMM.
    pub cfg_batched: bool,
    pub lanes: u32,
    /// `--parallel` named a number: an engine whose memory fits fewer streams
    /// refuses instead of serving fewer.
    pub lanes_fixed: bool,
    pub drafts: bool,
    /// `--drafter`: a draft model's directory (Qwen3.8-27B's DFlash2; None:
    /// none), and `--drafter-bits`: 4, or 0 for bf16.
    pub drafter: Option<&'a str>,
    /// The supplied `--drafter` name, before resolving its directory.
    pub drafter_name: Option<&'a str>,
    pub drafter_bits: u8,
    /// `--rope-yarn`: YaRN over the checkpoint's trained window; families
    /// without it refuse.
    pub rope_yarn: Option<f64>,
    /// `--record`: each stream's committed rows and tapped features written
    /// under this folder, for drafter training.
    pub record: Option<&'a str>,
    /// `--glp`: the control vector the engine applies to the residual stream
    /// (wrapped core `glp::Glp` payload; None: none).
    pub glp: Option<Feature>,
    pub speed_up: Option<&'a str>,
    pub prompt_cache_gib: Option<f64>,
    pub prompt_cache_over_cap: bool,
    pub ssd_experts_gib: Option<f64>,
    pub ple_on_ssd: bool,
    pub fsr_trace: Option<&'a str>,
    /// `--learn`: where shared prompt states are kept on disk for later
    /// sessions and servers (None: off).
    pub learn: Option<&'a str>,
    /// `--learn-min-free-gib`: filesystem space kept free before any
    /// learned-state write.
    pub learn_min_free_gib: f64,
    /// `--learn-gib`: what learned states may take on disk, every model and
    /// build together.
    pub learn_gib: f64,
    /// `--learn-conversations`: every kept state written behind to disk too,
    /// not only shared cuts (under `learn`).
    pub learn_conversations: bool,
    /// `--learn-daily-gib`: what learned states may write a day under the
    /// root, every model together.
    pub learn_daily_gib: f64,
    pub learn_reclaim_others: bool,
    /// `--spill-max-age`: seconds a conversation state stays on disk, and an
    /// unopened older build's set (0: no limit).
    pub learn_max_age_s: u64,
    /// `--spill-gib`: states evicted from RAM go to the store
    /// `learn_conversations` opens (off: written behind).
    pub spill: Spill,
    /// `--slide`: Sliding Weights learns into the served weights, live (off:
    /// learn requests are refused).
    pub slide: bool,
    pub slide_forget: bool,
    /// `--recall`: the server attaches Recall's record once the engine loads;
    /// an engine that reads none refuses first.
    pub recall: bool,
    /// `--variant`: a named EXLR8 manifest; None keeps the checkpoint default.
    pub variant: Option<&'a str>,
    /// `--kv-cache fp8`: e4m3 attention caches, an fp32 scale a row.
    pub kv8: bool,
    /// `--prompt-precision int8`: prompt matmuls on int8 activations.
    pub prompt_int8: bool,
    /// `--device` and `--segments` (CUDA); None: the backend's environment
    /// fallback, then its default.
    pub device: Option<u32>,
    pub segments: Option<u32>,
    /// `--precision` (CUDA): an NVFP4 checkpoint's math, NVIDIA's own or full
    /// precision; None: the family's default.
    pub precision: Option<Precision>,
    /// `--embedding-residency`: where supported CUDA families keep input
    /// embedding rows.
    pub embedding_residency: Option<EmbeddingResidency>,
    /// `--mtp-drafts` and `--mtp-confidence`; None: the engine's defaults.
    pub mtp_drafts: Option<u32>,
    pub mtp_confidence: Option<f64>,
    /// `--decode-share`: the reply's share of a fill step's wall time beside
    /// live decoders; None: the engine's default.
    pub decode_share: Option<f64>,
    /// Kept prompt entries (`--checkpoint-slots`); None: the engine's plan.
    pub keep: Option<i64>,
    /// Tensor parallelism: `rank` of `tp` (named on the command line when
    /// `given` says so); rank 0 listens on `master`.
    pub tp: u32,
    pub execution_witness: bool,
    pub rank: u32,
    pub given: Given,
    /// The build's release (rank aliases retire by it) and where `tp` came
    /// from, for the start-up line.
    pub release: &'a str,
    pub launch_from: &'a str,
    pub master: &'a str,
    pub master_port: u16,
    /// `--policy`: the engine's policy as `key=value,...`; empty: its defaults.
    pub policy: &'a str,
    /// `--vision`: load the checkpoint's image tower (None: text only; an
    /// engine without one refuses).
    pub vision: Option<VisionOpen>,
    /// `--loops`: passes over a looped model's recurrent block (Dory's; None:
    /// the checkpoint's own count).
    pub loops: Option<u32>,
    /// `--myelin`: live self-evolving Metal 4 kernel synthesis, 0-ULP
    /// verification, and hot-swap runtime.
    pub myelin: bool,
    pub myelin_cache_dir: Option<&'a str>,
    pub myelin_no_cache: bool,
    /// `--myelin-day0`: Day-0 serves a model type no Metal engine claims, if
    /// its config and tensors pass day0_admit.zig.
    pub myelin_day0: bool,
    /// A looped adapter file, its `.json` beside it; only the memory preflight
    /// reads it.
    pub loop_adapter: Option<&'a str>,
}

impl<'a> Open<'a> {
    /// The open options with the Zig field defaults and the given checkpoint
    /// and model type.
    pub fn new(dir: &'a Path, model_type: &'a str) -> Self {
        Open {
            dir,
            model_type,
            context: None,
            max_frames: None,
            silence: None,
            cfg_enabled: false,
            cfg_batched: false,
            lanes: 8,
            lanes_fixed: false,
            drafts: true,
            drafter: None,
            drafter_name: None,
            drafter_bits: 4,
            rope_yarn: None,
            record: None,
            glp: None,
            speed_up: None,
            prompt_cache_gib: None,
            prompt_cache_over_cap: false,
            ssd_experts_gib: None,
            ple_on_ssd: false,
            fsr_trace: None,
            learn: None,
            learn_min_free_gib: 4.0,
            learn_gib: 32.0,
            learn_conversations: false,
            learn_daily_gib: 32.0,
            learn_reclaim_others: false,
            learn_max_age_s: 0,
            spill: Spill::Off,
            slide: false,
            slide_forget: false,
            recall: false,
            variant: None,
            kv8: false,
            prompt_int8: false,
            device: None,
            segments: None,
            precision: None,
            embedding_residency: None,
            mtp_drafts: None,
            mtp_confidence: None,
            decode_share: None,
            keep: None,
            tp: 1,
            execution_witness: false,
            rank: 0,
            given: Given::default(),
            release: "",
            launch_from: "",
            master: "",
            master_port: 29551,
            policy: "",
            vision: None,
            loops: None,
            myelin: false,
            myelin_cache_dir: None,
            myelin_no_cache: false,
            myelin_day0: false,
            loop_adapter: None,
        }
    }

    /// `Open.slideRefusal` (engine_slide.zig): refuse `--slide` on a backend
    /// without a learner.
    ///
    /// The core crate exposes the same refusal through
    /// `tensorfold_core::engine_slide::refusal`.
    pub fn slide_refusal(&self, backend: &str) -> Option<String> {
        if !self.slide {
            return None;
        }
        Some(format!(
            "--slide: {} checkpoints do not learn on {backend} yet",
            self.model_type
        ))
    }

    /// `Open.fsrRefusal` (engine_fsr.zig): Flash Next's SSD residency flags
    /// are refused before a device or checkpoint opens wherever they cannot
    /// run.
    ///
    /// Upstream: `engine_fsr.zig:4  pub fn refusal`.
    pub fn fsr_refusal(&self, backend: &str) -> Option<String> {
        if self.ssd_experts_gib.is_none() && !self.ple_on_ssd && self.fsr_trace.is_none() {
            return None;
        }
        if backend != "metal" || self.model_type != "qwen4_exp" {
            return Some(
                "--ssd-experts, --ple-on-ssd and --fsr-route-trace require Flash Next (qwen4_exp) on Metal"
                    .to_string(),
            );
        }
        if self.speed_up.is_some() {
            return Some(
                "FSR SSD residency requires one Metal device; --speed-up is unsupported".to_string(),
            );
        }
        if let Some(g) = self.ssd_experts_gib {
            if !g.is_finite() || g <= 0.0 || g >= 8589934592.0 {
                return Some(
                    "--ssd-experts requires a positive finite GiB budget below 2^33".to_string(),
                );
            }
        }
        None
    }
}

impl<'a> Default for Open<'a> {
    fn default() -> Open<'a> {
        Open::new(Path::new(""), "")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::Feature;

    #[test]
    fn family_defaults_match_upstream() {
        let f = Family::new("qwen4_exp", &["mlx-q4g32", "modelopt-mixed"]);
        assert_eq!(f.model_type, "qwen4_exp");
        assert!(f.raw_text);
        assert!(f.decision_formats.is_empty());
        let d = Family::default();
        assert!(d.raw_text);
        assert_eq!(d.decision_formats, &[] as &[&str]);
    }

    #[test]
    fn precision_and_embedding_residency_parse_the_cli_names() {
        assert_eq!(Precision::parse("checkpoint"), Some(Precision::Checkpoint));
        assert_eq!(Precision::parse("full"), Some(Precision::Full));
        assert_eq!(Precision::parse("bf16"), None);
        for p in [Precision::Checkpoint, Precision::Full] {
            assert_eq!(Precision::parse(p.name()), Some(p));
        }
        for r in [
            EmbeddingResidency::Auto,
            EmbeddingResidency::Device,
            EmbeddingResidency::Host,
        ] {
            assert_eq!(EmbeddingResidency::parse(r.name()), Some(r));
        }
        assert_eq!(EmbeddingResidency::default(), EmbeddingResidency::Auto);
        assert_eq!(EmbeddingResidency::parse("cpu"), None);
        assert_eq!(
            Given::default(),
            Given {
                tp: false,
                rank: false
            }
        );
    }

    #[test]
    fn open_defaults_match_upstream_fields() {
        let o = Open::new(Path::new("/models/x"), "qwen3_5");
        assert_eq!(o.lanes, 8);
        assert!(!o.lanes_fixed);
        assert!(o.drafts);
        assert_eq!(o.drafter_bits, 4);
        assert_eq!(o.learn_min_free_gib, 4.0);
        assert_eq!(o.learn_gib, 32.0);
        assert_eq!(o.learn_daily_gib, 32.0);
        assert_eq!(o.learn_max_age_s, 0);
        assert_eq!(o.spill, Spill::Off);
        assert_eq!(o.tp, 1);
        assert_eq!(o.rank, 0);
        assert_eq!(o.given, Given::default());
        assert_eq!(o.master_port, 29551);
        assert!(o.silence.is_none() && o.glp.is_none());
        assert!(o.vision.is_none() && o.precision.is_none());
        assert!(o.embedding_residency.is_none());
        assert!(!o.myelin && !o.myelin_day0);
        assert_eq!(o.loop_adapter, None);
        // Feature seam accepts the core config/control vector payloads.
        let mut with = Open::new(Path::new("d"), "fish_omni");
        with.silence = Some(Feature::new(7u8));
        with.glp = Some(Feature::new(8u8));
        assert_eq!(with.silence.as_ref().unwrap().downcast_ref::<u8>(), Some(&7));
    }

    #[test]
    fn slide_refusal_names_model_and_backend() {
        let mut o = Open::new(Path::new("d"), "qwen3_5");
        assert_eq!(o.slide_refusal("metal"), None);
        o.slide = true;
        assert_eq!(
            o.slide_refusal("metal").as_deref(),
            Some("--slide: qwen3_5 checkpoints do not learn on metal yet")
        );
    }

    #[test]
    fn fsr_refusal_matches_upstream_messages() {
        let mut o = Open::new(Path::new("d"), "qwen4_exp");
        assert_eq!(o.fsr_refusal("metal"), None);
        o.ssd_experts_gib = Some(16.0);
        assert_eq!(o.fsr_refusal("metal"), None);
        assert_eq!(o.fsr_refusal("cuda").as_deref(), Some(
            "--ssd-experts, --ple-on-ssd and --fsr-route-trace require Flash Next (qwen4_exp) on Metal"
        ));
        let mut wrong = Open::new(Path::new("d"), "qwen3_5");
        wrong.ple_on_ssd = true;
        assert_eq!(wrong.fsr_refusal("metal").as_deref(), Some(
            "--ssd-experts, --ple-on-ssd and --fsr-route-trace require Flash Next (qwen4_exp) on Metal"
        ));
        let mut speed = Open::new(Path::new("d"), "qwen4_exp");
        speed.fsr_trace = Some("/tmp/route");
        speed.speed_up = Some("fast");
        assert_eq!(speed.fsr_refusal("metal").as_deref(), Some(
            "FSR SSD residency requires one Metal device; --speed-up is unsupported"
        ));
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, 8589934592.0] {
            let mut o = Open::new(Path::new("d"), "qwen4_exp");
            o.ssd_experts_gib = Some(bad);
            assert_eq!(o.fsr_refusal("metal").as_deref(), Some(
                "--ssd-experts requires a positive finite GiB budget below 2^33"
            ));
        }
    }
}
