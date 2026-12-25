//! What the native CUDA server refuses before any device work: flags no CUDA
//! family serves, and `--drafter` per family.
//!
//! Port of `zig/src/native/cuda_refusal.zig` (586 lines): the `backend`,
//! `lfm2`, `unranked`, `place`, `family`, `sm110Product` and `startup` policy.
//! Zig's `@hasDecl(F, ...)` family declarations become [`CudaFamily`]'s
//! [`FamilyDecl`] record; the marker families below carry the declarations the
//! Rust family crates declare in Zig.

use tensorfold_core::environment_flags::Flags;
use tensorfold_core::environment_read;
use tensorfold_engine::open::{Open, Precision, Spill};

/// Upstream: `cuda_refusal.zig:5  pub const deepseek_release_message`.
pub const DEEPSEEK_RELEASE_MESSAGE: &str =
    "DeepSeek-V4.1 is not served by this release's CUDA server; its whole-model gate is #827";
/// Upstream: `cuda_refusal.zig:6  const glm_model_type`.
pub const GLM_MODEL_TYPE: &str = "glm5_next";

const QWEN35_MAX_MTP_DRAFTS: u32 = 63; // cuda_round.most_window (64) - 1
const NEMOTRON_MAX_DRAFTS: u32 = 31; // nemotron cuda_state.max_rows (32) - 1

/// Upstream: `cuda_refusal.zig:9  pub const Targets`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Targets<'a> {
    pub built_sm: Option<u32>,
    pub sms: &'a [u32],
}

/// Which fields a family's `Options` accepts (`@hasField(F.Options, ...)`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OptionsDecl {
    pub variant: bool,
    pub vision: bool,
    pub rank: bool,
    pub kv8: bool,
    pub prompt_int8: bool,
    pub loops: bool,
}

impl OptionsDecl {
    pub const DEFAULT: OptionsDecl = OptionsDecl {
        variant: false,
        vision: false,
        rank: false,
        kv8: false,
        prompt_int8: false,
        loops: false,
    };
}

/// A family's `worlds` declaration: valid `--tp` ids and the refusal's words.
#[derive(Clone, Copy, Debug)]
pub struct Worlds {
    pub ids: &'static [u32],
    pub refusal: &'static str,
}

/// A family's kept-states disk image (`kept_disk` or `kept_view`) and whether
/// it holds one rank's states (`one_rank`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KeptDisk {
    pub one_rank: bool,
}

/// GLM's CUDA disk store (`cuda_glm_disk.serves`): none, Flash or full.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GlmDisk {
    #[default]
    Off,
    Flash,
    Full,
}

impl GlmDisk {
    #[must_use]
    pub const fn serves(self) -> bool {
        !matches!(self, GlmDisk::Off)
    }

    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            GlmDisk::Off => "",
            GlmDisk::Flash => "GLM-5.3-Flash",
            GlmDisk::Full => "full GLM-5.3",
        }
    }
}

/// Which Qwen3.5 CUDA entry a family is (`qwen35Tp`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Qwen35Kind {
    #[default]
    None,
    Dense,
    Moe,
    Loop,
}

/// What `family()` reads from `comptime F`.
#[derive(Clone, Copy)]
pub struct FamilyDecl {
    pub options: OptionsDecl,
    pub kv_host_refusal: Option<fn(&Open<'_>) -> Option<String>>,
    pub worlds: Option<Worlds>,
    pub kept_disk: Option<KeptDisk>,
    pub takes_drafter: bool,
    pub drafter_refusal: Option<&'static str>,
    pub nemotron: bool,
    pub glm_disk: GlmDisk,
    pub qwen35: Qwen35Kind,
    pub keeps_no_prompts: bool,
}

impl FamilyDecl {
    pub const DEFAULT: FamilyDecl = FamilyDecl {
        options: OptionsDecl::DEFAULT,
        kv_host_refusal: None,
        worlds: None,
        kept_disk: None,
        takes_drafter: false,
        drafter_refusal: None,
        nemotron: false,
        glm_disk: GlmDisk::Off,
        qwen35: Qwen35Kind::None,
        keeps_no_prompts: false,
    };
}

/// A CUDA family's declarations (`comptime F` in upstream).
pub trait CudaFamily {
    const DECL: FamilyDecl;
}

/// Upstream's `qwen35Tp` and `no_prompts` words.
pub const NO_PROMPTS: &str =
    "--prompt-cache-gib: this CUDA family keeps no prompt states; serve without it";
pub const QWEN35_PLAN_ONLY: &str =
    "--tp: the dense Qwen3.5 CUDA family plans its tensor-parallel shards but serves no rank yet: serve without --tp";
pub const QWEN35_MOE_NO_RANKS: &str =
    "--tp: qwen3_5_moe has no tensor-parallel plan and no ranks: serve without --tp";
pub const QWEN35_LEARN_RANKS: &str =
    "--learn-conversations: the Qwen3.5 CUDA family keeps no per-rank states yet: serve without --tp or without --learn-conversations";
pub const NO_RANKS: &str =
    "this CUDA family has no tensor-parallel ranks: serve without --tp and --rank";

/// The 27B's Sm110 product gate: `Some(problem)` when refused.
///
/// Upstream: `cuda_refusal.zig:34  pub fn sm110Product` (its `problem` out
/// parameter becomes the returned message).
#[must_use]
pub fn sm110_product(o: &Open<'_>, moss_image: bool, qualified: bool) -> Option<String> {
    let model = if moss_image { "MOSS-Image" } else { o.model_type };
    if model != "qwen3_5" {
        return Some(format!(
            "sm_110 product: {model} is not qualified; serve Qwen3.8-27B"
        ));
    }
    let why = if o.tp != 1 || o.rank != 0 {
        "sm_110 product: --tp and --rank must select one GPU"
    } else if o.vision.is_some() {
        "sm_110 product: --vision is not qualified; serve text without --vision"
    } else if o.precision == Some(Precision::Full) {
        "sm_110 product: --precision full is not qualified; use checkpoint precision"
    } else if o.mtp_drafts.is_some() {
        "sm_110 product: --mtp-drafts is not qualified; use the DFlash2 drafter"
    } else if !o.drafts || o.drafter.is_none() {
        "sm_110 product: use --drafter with a DFlash2 checkpoint and omit --no-drafts"
    } else if o.drafter_bits != 4 {
        "sm_110 product: --drafter-bits must be 4 for the qualified DFlash2 path"
    } else if !qualified {
        "sm_110 product: use the Qwen3.8-27B MLX affine 4-bit/group-64 or NVIDIA ModelOpt NVFP4 checkpoint"
    } else {
        return None;
    };
    Some(why.to_string())
}

/// Flags refused whatever the family; `None` when `o` may open.
///
/// Upstream: `cuda_refusal.zig:60  pub fn backend`.
#[must_use]
pub fn backend(o: &Open<'_>) -> Option<String> {
    let model_type = o.model_type;
    if model_type == "sensenova_loop" {
        if let Some(count) = o.loops {
            if !(1..=4).contains(&count) {
                return Some("--loops: SenseNova Loop accepts a count from 1 to 4".into());
            }
        }
        if o.vision.is_some() {
            return Some(
                "SenseNova Loop supports text only; image input and --vision are not supported".into(),
            );
        }
        if o.slide || o.learn.is_some() || o.learn_conversations || o.record.is_some() {
            return Some("SenseNova Loop does not support learning or training".into());
        }
        if o.tp != 1 || o.rank != 0 {
            return Some(
                "SenseNova Loop does not support pipeline stages or tensor-parallel ranks".into(),
            );
        }
    }
    if model_type == "deepseek_v4" || model_type == "deepseek_v41" {
        return Some(DEEPSEEK_RELEASE_MESSAGE.into());
    }
    let qwen_mtp = model_type == "qwen3_5" || model_type == "qwen3_5_moe";
    if let Some(n) = o.mtp_drafts {
        if qwen_mtp {
            if n > QWEN35_MAX_MTP_DRAFTS {
                return Some(format!(
                    "--mtp-drafts: Qwen CUDA drafts at most {QWEN35_MAX_MTP_DRAFTS}"
                ));
            }
        } else if n > NEMOTRON_MAX_DRAFTS {
            return Some(format!(
                "--mtp-drafts: the CUDA engine drafts at most {NEMOTRON_MAX_DRAFTS}"
            ));
        }
    }
    if let Some(c) = o.mtp_confidence {
        if !(0.0..=1.0).contains(&c) {
            return Some("--mtp-confidence must be from 0 to 1".into());
        }
    }
    if model_type == GLM_MODEL_TYPE || model_type == "glm_moe_dsa" {
        if o.mtp_drafts.is_some() {
            return Some("--mtp-drafts: GLM-5.3-Flash's MTP head drafts at the lanes' depth; serve it without --mtp-drafts (--mtp-confidence stops its chains)".into());
        }
        if o.mtp_confidence.is_some() && o.drafter.is_some() {
            return Some("--mtp-confidence stops the MTP head's chains, and with --drafter DFlash2 drafts instead: serve without one of them".into());
        }
    } else if o.mtp_drafts.is_some() || o.mtp_confidence.is_some() {
        if qwen_mtp && o.mtp_confidence.is_some() {
            return Some("--mtp-confidence is not supported by the Qwen CUDA MTP head".into());
        }
        let nemotron = matches!(
            model_type,
            "nemotron_h" | "nemotron_h_omni" | "nemo_speechlm"
        );
        if !qwen_mtp && !nemotron {
            return Some("--mtp-drafts: this CUDA family's drafts are not tunable; serve it without --mtp-drafts or --mtp-confidence".into());
        }
    }
    if !o.policy.is_empty() {
        return Some("--policy is not supported by this CUDA build".into());
    }
    if o.keep.is_some() && !o.learn_conversations {
        return Some("--checkpoint-slots sets how many prompt states stay in RAM beside the disk store: serve with --spill-gib N (or --learn-conversations), or without it".into());
    }
    if o.rope_yarn.is_some()
        && !matches!(model_type, "qwen3_5" | "qwen3_5_moe" | "sensenova_loop")
    {
        return Some("--rope-yarn: this CUDA family has no YaRN rope; serve it without --rope-yarn".into());
    }
    if o.learn.is_some() && !o.learn_conversations {
        return Some("--learn learns shared prompt prefixes on Macs only; CUDA keeps conversation states on disk with --learn-conversations: serve with it, or without --learn, --learn-dir or --learn-gib".into());
    }
    if o.speed_up.is_some() {
        return Some("--speed-up links two Macs: serve without --speed-up on CUDA".into());
    }
    if o.prompt_cache_over_cap {
        return Some("--prompt-cache-over-cap lifts a Mac's 70% cap: on CUDA the prompt cache takes at most the memory the weights and streams leave, so serve without it".into());
    }
    if matches!(model_type, "fish_omni" | "zonos3" | "qwen4" | "qwen4_text") {
        if let Some(why) = unranked(o) {
            return Some(why.into());
        }
    }
    None
}

/// LFM2 opens outside `family()`: its ranks are refused here, and `--vision`
/// goes on to core's gate in its open.
///
/// Upstream: `cuda_refusal.zig:114  pub fn lfm2`.
#[must_use]
pub fn lfm2(o: &Open<'_>) -> Option<&'static str> {
    unranked(o)
}

/// `--tp` or `--rank` for a family that opens outside `family()` (Fish,
/// Qwen4, LFM2): refused, never ignored.
///
/// Upstream: `cuda_refusal.zig:121  pub fn unranked`.
#[must_use]
pub fn unranked(o: &Open<'_>) -> Option<&'static str> {
    if o.tp != 1 || (o.given.rank && o.rank != 0) {
        Some(NO_RANKS)
    } else {
        None
    }
}

/// A given `--rank` below the world, as main's CLI refused it, and a world in
/// the family's `worlds` when it lists them.
///
/// Upstream: `cuda_refusal.zig:126  pub fn place`.
#[must_use]
pub fn place<F: CudaFamily>(o: &Open<'_>) -> Option<String> {
    if o.given.rank && o.rank >= o.tp {
        return Some(format!(
            "argument --rank: {} is not below --tp {}",
            o.rank, o.tp
        ));
    }
    if let Some(worlds) = F::DECL.worlds {
        if !worlds.ids.contains(&o.tp) {
            return Some(worlds.refusal.into());
        }
    }
    None
}

fn qwen35_tp(kind: Qwen35Kind, o: &Open<'_>) -> Option<&'static str> {
    if o.tp == 1 {
        return None;
    }
    match kind {
        Qwen35Kind::Moe => Some(QWEN35_MOE_NO_RANKS),
        Qwen35Kind::Dense => {
            if o.learn_conversations {
                Some(QWEN35_LEARN_RANKS)
            } else {
                Some(QWEN35_PLAN_ONLY)
            }
        }
        Qwen35Kind::None | Qwen35Kind::Loop => None,
    }
}

/// A family takes `--drafter` only if it says so, and `--learn-conversations`
/// only as Nemotron, GLM or a kept_disk family.
///
/// Upstream: `cuda_refusal.zig:133  pub fn family`.
#[must_use]
pub fn family<F: CudaFamily>(o: &Open<'_>) -> Option<String> {
    let decl = F::DECL;
    if o.variant.is_some() && !decl.options.variant {
        return Some("--variant selects a Qwen4 EXLR8 manifest; this CUDA family has no native variant selector".into());
    }
    if let Some(hook) = decl.kv_host_refusal {
        if let Some(why) = hook(o) {
            return Some(why);
        }
    }
    if let Some(why) = qwen35_tp(decl.qwen35, o) {
        return Some(why.into());
    }
    if o.vision.is_some() && !decl.options.vision {
        return Some("--vision: this CUDA family reads no images; serve it without --vision".into());
    }
    if (o.tp != 1 || (o.given.rank && o.rank != 0)) && !decl.options.rank {
        return Some(NO_RANKS.into());
    }
    // ahead of the drafter's and --learn-conversations' refusals (--spill-gib
    // sets that flag), on a line of its own
    if o.spill == Spill::Evicted && !decl.nemotron && decl.kept_disk.is_none() {
        return Some("--spill-gib keeps evicted states on disk for Nemotron, the Qwen hybrids, Flash Next, Gemma 4, Dory and Spark2.5 only on CUDA: serve this model without it".into());
    }
    if decl.glm_disk.serves() && o.spill != Spill::Off {
        return Some(format!(
            "--spill-gib: {} on CUDA keeps states on disk with --learn-conversations alone; serve it without it",
            decl.glm_disk.name()
        ));
    }
    if decl.glm_disk == GlmDisk::Flash && o.learn_conversations && live_half_enabled() {
        return Some("--learn-conversations and TF_GLM_KV_LIVE_HALF=1: GLM-5.3-Flash's disk image holds both KDA halves and a live-half keep one; serve without one of them".into());
    }
    if o.drafter.is_some() && !decl.takes_drafter {
        if let Some(words) = decl.drafter_refusal {
            return Some(words.into());
        }
        return Some("--drafter loads a separate drafter, and this CUDA family drafts with its own MTP head: serve without --drafter".into());
    }
    if o.learn_conversations
        && !decl.nemotron
        && !decl.glm_disk.serves()
        && decl.kept_disk.is_none()
    {
        return Some("--learn-conversations keeps conversation states on disk for Nemotron, GLM-5.3 (Flash and full), the Qwen hybrids, Flash Next, Gemma 4, Dory and Spark2.5 only on CUDA: serve this model without it".into());
    }
    if o.learn_conversations && o.tp > 1 {
        if let Some(kept) = decl.kept_disk {
            if kept.one_rank {
                return Some("--learn-conversations keeps one rank's states on disk for this CUDA family: serve without --tp or without --learn-conversations".into());
            }
        }
    }
    if o.kv8 && !decl.options.kv8 {
        return Some("--kv-cache fp8: this CUDA family keeps bf16 caches; serve without it".into());
    }
    if o.prompt_int8 && !decl.options.prompt_int8 {
        return Some("--prompt-precision int8: this CUDA family's prompt matmuls take bf16 inputs; serve without it".into());
    }
    if o.loops.is_some() && matches!(decl.qwen35, Qwen35Kind::Dense | Qwen35Kind::Moe) {
        return Some("--loops: this Qwen checkpoint has no recurrent loop".into());
    }
    if o.loops.is_some() && !decl.options.loops {
        return Some("--loops sets a looped model's recurrent passes (Dory's): this CUDA family has none; serve without it".into());
    }
    if o.prompt_cache_gib.unwrap_or(0.0) > 0.0 && decl.keeps_no_prompts {
        return Some(NO_PROMPTS.into());
    }
    None
}

fn live_half_enabled() -> bool {
    std::env::var("TF_GLM_KV_LIVE_HALF").is_ok_and(|v| v == "1")
}

/// The scopes this open's startup check covers, from its flags and model type.
///
/// Upstream: `cuda_refusal.zig:491  fn startupFlags`.
fn startup_flags(o: &Open<'_>) -> Flags {
    Flags {
        cuda: true,
        slide: o.slide,
        device: o.device,
        segments: o.segments,
        flashnext: o.model_type == "qwen4_exp",
        ..Flags::default()
    }
}

/// Validate CUDA settings and residency support before checkpoint or driver
/// work at direct entry points: `Some(problem)` when refused.
///
/// Upstream: `cuda_refusal.zig:526  pub fn startup`.
#[must_use]
pub fn startup<E: environment_read::ReadEnvironment>(o: &Open<'_>, environment: &E) -> Option<String> {
    if let Some(why) = environment_read::refusal(environment, startup_flags(o)) {
        return Some(why);
    }
    o.fsr_refusal("cuda")
}

// -- The built-in family declarations the Rust family crates carry in Zig. --

fn qwen_kv_host_refusal(o: &Open<'_>) -> Option<String> {
    let on = std::env::var("TF_QWEN_KV_HOST").is_ok_and(|v| v == "1");
    if !on {
        return None;
    }
    if o.lanes != 1 {
        return Some("TF_QWEN_KV_HOST supports one stream: set --parallel 1".into());
    }
    if o.spill != Spill::Off {
        return Some("TF_QWEN_KV_HOST cannot use --spill-gib; serve without spill".into());
    }
    if o.learn.is_some() || o.learn_conversations {
        return Some(
            "TF_QWEN_KV_HOST cannot use disk snapshots; serve without --learn or --learn-conversations"
                .into(),
        );
    }
    None
}

/// Nemotron-H (nemotron_h).
pub struct NemotronNative;
impl CudaFamily for NemotronNative {
    const DECL: FamilyDecl = FamilyDecl {
        options: OptionsDecl {
            vision: true,
            rank: true,
            ..OptionsDecl::DEFAULT
        },
        nemotron: true,
        ..FamilyDecl::DEFAULT
    };
}

/// Nemotron 3.5 Super VL (nemotron_h_omni).
pub struct NemotronOmni;
impl CudaFamily for NemotronOmni {
    const DECL: FamilyDecl = NemotronNative::DECL;
}

/// Nemotron 3.5 Transcribe (nemo_speechlm).
pub struct NemotronTranscribe;
impl CudaFamily for NemotronTranscribe {
    const DECL: FamilyDecl = NemotronNative::DECL;
}

/// Dense Qwen3.5 (qwen3_5): the shard plan admits one rank only.
pub struct Qwen35Dense;
impl CudaFamily for Qwen35Dense {
    const DECL: FamilyDecl = FamilyDecl {
        options: OptionsDecl {
            variant: true,
            vision: true,
            rank: true,
            kv8: true,
            prompt_int8: true,
            loops: true,
        },
        kv_host_refusal: Some(qwen_kv_host_refusal),
        kept_disk: Some(KeptDisk { one_rank: false }),
        takes_drafter: true,
        qwen35: Qwen35Kind::Dense,
        ..FamilyDecl::DEFAULT
    };
}

/// Qwen3.6-35B-A3B (qwen3_5_moe).
pub struct Qwen35Moe;
impl CudaFamily for Qwen35Moe {
    const DECL: FamilyDecl = FamilyDecl {
        kept_disk: Some(KeptDisk { one_rank: false }),
        qwen35: Qwen35Kind::Moe,
        ..Qwen35Dense::DECL
    };
}

/// SenseNova Loop (sensenova_loop), on the shared Qwen engine.
pub struct Qwen35Loop;
impl CudaFamily for Qwen35Loop {
    const DECL: FamilyDecl = FamilyDecl {
        kept_disk: None,
        qwen35: Qwen35Kind::Loop,
        ..Qwen35Dense::DECL
    };
}

/// GLM-5.3-Flash (glm5_next).
pub struct GlmFlash;
impl CudaFamily for GlmFlash {
    const DECL: FamilyDecl = FamilyDecl {
        options: OptionsDecl {
            vision: true,
            rank: true,
            kv8: true,
            ..OptionsDecl::DEFAULT
        },
        takes_drafter: true,
        glm_disk: GlmDisk::Flash,
        ..FamilyDecl::DEFAULT
    };
}

/// Full GLM-5.3 (glm_moe_dsa), the same store named apart from Flash.
pub struct GlmDsa;
impl CudaFamily for GlmDsa {
    const DECL: FamilyDecl = FamilyDecl {
        takes_drafter: false,
        glm_disk: GlmDisk::Full,
        ..GlmFlash::DECL
    };
}

/// Flash Next (qwen4_exp): two ranks at most, one rank's kept states.
pub struct FlashNext;
impl CudaFamily for FlashNext {
    const DECL: FamilyDecl = FamilyDecl {
        options: OptionsDecl {
            vision: true,
            rank: true,
            ..OptionsDecl::DEFAULT
        },
        worlds: Some(Worlds {
            ids: &[1, 2],
            refusal: "Flash Next on CUDA runs on one GPU or at --tp 2 (two ranks): serve with --tp 1 or --tp 2",
        }),
        kept_disk: Some(KeptDisk { one_rank: true }),
        ..FamilyDecl::DEFAULT
    };
}

/// Inkling 2 Mini (inkling2_loop): its kept states are one rank's and it
/// admits an external DFlash2 checkpoint.
pub struct Inkling2;
impl CudaFamily for Inkling2 {
    const DECL: FamilyDecl = FamilyDecl {
        options: OptionsDecl {
            vision: true,
            rank: true,
            ..OptionsDecl::DEFAULT
        },
        kept_disk: Some(KeptDisk { one_rank: true }),
        takes_drafter: true,
        ..FamilyDecl::DEFAULT
    };
}

/// LFM2.5-24B-A2B (lfm2_moe): keeps prompts without snapshot slots.
pub struct Lfm2Moe;
impl CudaFamily for Lfm2Moe {
    const DECL: FamilyDecl = FamilyDecl::DEFAULT;
}

/// A `--rank` world marker used by the tests.
#[cfg(test)]
fn open<'a>(model_type: &'a str) -> Open<'a> {
    Open::new(std::path::Path::new("d"), model_type)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Mutex, MutexGuard};
    use tensorfold_core::environment_read::ReadEnvironment;

    /// The tests that set or read TF_GLM_KV_LIVE_HALF serialize on this lock:
    /// the process environment is shared across test threads.
    static ENV_LOCK: Mutex<()> = Mutex::new(());

    fn env_lock() -> MutexGuard<'static, ()> {
        ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }
    use tensorfold_engine::vision::VisionOpen;

    struct Fixture;
    impl ReadEnvironment for Fixture {
        fn get(&self, name: &str) -> Option<String> {
            if name == "TF_FLASHNEXT_GPU_TOPK" {
                Some("yes".into())
            } else {
                None
            }
        }
    }

    /// Upstream: `cuda_refusal.zig` "Nemotron 3.5 Transcribe takes
    /// --mtp-drafts and --mtp-confidence as the other Nemotron checkpoints do".
    #[test]
    fn nemotron_transcribe_takes_mtp_controls_as_the_other_nemotron_checkpoints_do() {
        for model_type in ["nemotron_h", "nemotron_h_omni", "nemo_speechlm"] {
            let mut o = open(model_type);
            o.mtp_drafts = Some(2);
            assert_eq!(backend(&o), None);
            let mut o = open(model_type);
            o.mtp_confidence = Some(0.5);
            assert_eq!(backend(&o), None);
        }
        let fixed = "--mtp-drafts: this CUDA family's drafts are not tunable; serve it without --mtp-drafts or --mtp-confidence";
        let mut o = open("lfm2");
        o.mtp_drafts = Some(2);
        assert_eq!(backend(&o).as_deref(), Some(fixed));
        let mut o = open("lfm2");
        o.mtp_confidence = Some(0.5);
        assert_eq!(backend(&o).as_deref(), Some(fixed));
    }

    /// Upstream: `cuda_refusal.zig` "a family must consume rank options before
    /// tensor parallelism is admitted".
    #[test]
    fn a_family_must_consume_rank_options_before_tensor_parallelism_is_admitted() {
        struct Single;
        impl CudaFamily for Single {
            const DECL: FamilyDecl = FamilyDecl::DEFAULT;
        }
        struct Ranked;
        impl CudaFamily for Ranked {
            const DECL: FamilyDecl = FamilyDecl {
                options: OptionsDecl {
                    rank: true,
                    ..OptionsDecl::DEFAULT
                },
                ..FamilyDecl::DEFAULT
            };
        }
        let mut o = open("m");
        o.tp = 2;
        assert_eq!(family::<Single>(&o).as_deref(), Some(NO_RANKS));
        assert_eq!(family::<Ranked>(&o), None);
        assert_eq!(unranked(&open("qwen4")), None);
        let mut o = open("qwen4");
        o.tp = 2;
        assert_eq!(unranked(&o), Some(NO_RANKS));
        let mut o = open("qwen4");
        o.rank = 1;
        o.given.rank = true;
        assert_eq!(unranked(&o), Some(NO_RANKS));
        let mut o = open("m");
        o.rank = 1;
        o.given.rank = true;
        assert_eq!(family::<Single>(&o).as_deref(), Some(NO_RANKS));
        let mut o = open("qwen4");
        o.rank = 0;
        o.given.tp = true;
        o.given.rank = true;
        assert_eq!(unranked(&o), None);
        let mut o = open("m");
        o.rank = 0;
        o.given.rank = true;
        assert_eq!(family::<Single>(&o), None);
        let mut o = open("lfm2");
        o.tp = 2;
        assert_eq!(lfm2(&o), Some(NO_RANKS));
        for model_type in ["fish_omni", "zonos3", "qwen4", "qwen4_text"] {
            let mut o = open(model_type);
            assert_eq!(backend(&o), None);
            o.tp = 2;
            assert_eq!(backend(&o).as_deref(), Some(NO_RANKS));
        }
    }

    /// Upstream: `cuda_refusal.zig` "the CUDA server serves --tp, and Flash
    /// Next's two ranks pass family admission".
    #[test]
    fn the_cuda_server_serves_tp_and_flash_nexts_two_ranks_pass_family_admission() {
        let mut o = open("qwen4_exp");
        o.tp = 2;
        assert_eq!(family::<FlashNext>(&o), None);
    }

    /// Upstream: `cuda_refusal.zig` "the dense Qwen3.5 family has its shard plan
    /// and serves no rank: --tp is refused by name, one rank opens as before".
    #[test]
    fn the_dense_qwen35_family_has_its_shard_plan_and_serves_no_rank() {
        let mut two = open("qwen3_5");
        two.tp = 2;
        assert_eq!(family::<Qwen35Dense>(&two).as_deref(), Some(QWEN35_PLAN_ONLY));
        assert_ne!(family::<Qwen35Dense>(&two).as_deref(), Some(NO_RANKS));
        assert_eq!(family::<Qwen35Dense>(&open("qwen3_5")), None);
        let mut one = open("qwen3_5");
        one.tp = 1;
        one.rank = 0;
        assert_eq!(family::<Qwen35Dense>(&one), None);
        // the plan's stop comes before each flag's own check
        let mut flags = Vec::new();
        for change in [0, 1, 2, 3, 4, 5] {
            let mut o = open("qwen3_5");
            o.tp = 2;
            match change {
                0 => o.drafter = Some("x"),
                1 => o.kv8 = true,
                2 => o.prompt_int8 = true,
                3 => o.vision = Some(VisionOpen::default()),
                4 => o.slide = true,
                _ => o.spill = Spill::Evicted,
            }
            flags.push(o);
        }
        for o in &flags {
            assert_eq!(family::<Qwen35Dense>(o).as_deref(), Some(QWEN35_PLAN_ONLY));
        }
        for o in &mut flags {
            o.tp = 1;
            assert_eq!(family::<Qwen35Dense>(o), None);
        }
    }

    /// Upstream: `cuda_refusal.zig` "the MoE family shares the dense options'
    /// rank fields and is still refused --tp by name".
    #[test]
    fn the_moe_family_shares_the_dense_options_rank_fields_and_is_still_refused_tp_by_name() {
        let mut two = open("qwen3_5_moe");
        two.tp = 2;
        assert_eq!(family::<Qwen35Moe>(&two).as_deref(), Some(QWEN35_MOE_NO_RANKS));
        two.learn_conversations = true;
        assert_eq!(family::<Qwen35Moe>(&two).as_deref(), Some(QWEN35_MOE_NO_RANKS));
        assert_eq!(family::<Qwen35Moe>(&open("qwen3_5_moe")), None);
    }

    /// Upstream: `cuda_refusal.zig` "--learn-conversations at --tp names the
    /// Qwen3.5 family's states, and without --tp opens as before".
    #[test]
    fn learn_conversations_at_tp_names_the_qwen35_familys_states() {
        let mut learn = open("qwen3_5");
        learn.learn = Some("/s");
        learn.learn_conversations = true;
        assert_eq!(family::<Qwen35Dense>(&learn), None);
        learn.tp = 2;
        assert_eq!(family::<Qwen35Dense>(&learn).as_deref(), Some(QWEN35_LEARN_RANKS));
        learn.drafter = Some("x");
        assert_eq!(family::<Qwen35Dense>(&learn).as_deref(), Some(QWEN35_LEARN_RANKS));
    }

    /// Upstream: `cuda_refusal.zig` "--learn is refused whatever the family,
    /// and --slide or a learned-disk size alone is not".
    #[test]
    fn learn_is_refused_whatever_the_family_and_slide_or_learned_disk_size_alone_is_not() {
        let mut o = open("nemotron_h");
        o.learn = Some("/x");
        assert!(backend(&o)
            .unwrap_or_default()
            .starts_with("--learn learns shared prompt prefixes on Macs only"));
        o.learn_conversations = true;
        assert_eq!(backend(&o), None);
        let mut o = open("nemotron_h");
        o.slide = true;
        o.learn_gib = 8.0;
        o.learn_min_free_gib = 2.0;
        assert_eq!(backend(&o), None);
    }

    /// Upstream: `cuda_refusal.zig` "GLM-5.3-Flash takes --mtp-confidence
    /// alone: --mtp-drafts, or a drafter beside it, is refused by name".
    #[test]
    fn glm53_flash_takes_mtp_confidence_alone() {
        let mut o = open("glm5_next");
        o.mtp_confidence = Some(0.3);
        assert_eq!(backend(&o), None);
        let mut o = open("glm5_next");
        o.mtp_drafts = Some(2);
        assert!(backend(&o).unwrap_or_default().starts_with("--mtp-drafts: GLM-5.3-Flash's"));
        let mut o = open("glm5_next");
        o.mtp_confidence = Some(0.3);
        o.drafter = Some("x");
        assert!(backend(&o).unwrap_or_default().starts_with("--mtp-confidence stops"));
    }

    /// Upstream: `cuda_refusal.zig` "--rope-yarn opens only Qwen3.5 and 3.6,
    /// before any family branch (the routes past openWith too)".
    #[test]
    fn rope_yarn_opens_only_qwen35_and_36_before_any_family_branch() {
        for model_type in ["qwen3_5", "qwen3_5_moe"] {
            let mut o = open(model_type);
            o.rope_yarn = Some(4.0);
            assert_eq!(backend(&o), None);
        }
        for model_type in ["fish_omni", "qwen4", "qwen4_text", "lfm2_vl", "nemotron_h", "glm4_moe"] {
            let mut o = open(model_type);
            o.rope_yarn = Some(4.0);
            assert!(backend(&o).unwrap_or_default().starts_with("--rope-yarn"));
        }
        assert_eq!(backend(&open("qwen4")), None);
    }

    /// Upstream: `cuda_refusal.zig` "flags with nothing to do on CUDA are
    /// refused, not ignored".
    #[test]
    fn flags_with_nothing_to_do_on_cuda_are_refused_not_ignored() {
        let mut o = open("nemotron_h");
        o.speed_up = Some("rank0.json");
        assert!(backend(&o).unwrap_or_default().starts_with("--speed-up links two Macs"));
        let mut o = open("nemotron_h");
        o.prompt_cache_over_cap = true;
        assert!(backend(&o).unwrap_or_default().starts_with("--prompt-cache-over-cap"));
        let mut o = open("nemotron_h");
        o.prompt_cache_gib = Some(4.0);
        assert_eq!(backend(&o), None);
    }

    /// Upstream: `cuda_refusal.zig` "--vision is each family's to take: LFM2
    /// passes it on to core's gate at its open, its ranks are still refused".
    #[test]
    fn vision_is_each_familys_to_take_and_lfm2_ranks_still_refused() {
        for model_type in ["nemotron_h", "nemotron_h_omni", "glm5_next", "lfm2_vl"] {
            let mut o = open(model_type);
            o.vision = Some(VisionOpen::default());
            assert_eq!(backend(&o), None);
        }
        let mut o = open("lfm2_vl");
        o.vision = Some(VisionOpen::default());
        assert_eq!(lfm2(&o), None);
        assert_eq!(lfm2(&open("lfm2_vl")), None);
        let mut o = open("lfm2_vl");
        o.vision = Some(VisionOpen::default());
        o.tp = 2;
        assert_eq!(lfm2(&o), Some(NO_RANKS));
        let mut o = open("lfm2_vl");
        o.vision = Some(VisionOpen::default());
        o.rank = 1;
        o.given.rank = true;
        assert_eq!(lfm2(&o), Some(NO_RANKS));
    }

    /// Upstream: `cuda_refusal.zig` "--drafter opens only a family that takes
    /// one".
    #[test]
    fn drafter_opens_only_a_family_that_takes_one() {
        struct Mtp;
        impl CudaFamily for Mtp {
            const DECL: FamilyDecl = FamilyDecl::DEFAULT;
        }
        struct Drafted;
        impl CudaFamily for Drafted {
            const DECL: FamilyDecl = FamilyDecl {
                takes_drafter: true,
                ..FamilyDecl::DEFAULT
            };
        }
        let mut o = open("m");
        o.drafter = Some("/x");
        assert!(family::<Mtp>(&o)
            .unwrap_or_default()
            .starts_with("--drafter loads a separate drafter"));
        assert_eq!(family::<Drafted>(&o), None);
        assert_eq!(family::<Mtp>(&open("m")), None);
    }

    /// Upstream: `cuda_refusal.zig` "Inkling 2 Mini admits its external DFlash2
    /// checkpoint".
    #[test]
    fn inkling2_mini_admits_its_external_dflash2_checkpoint() {
        let mut o = open("inkling2_loop");
        o.drafter = Some("dflash2");
        assert_eq!(family::<Inkling2>(&o), None);
    }

    /// Upstream: `cuda_refusal.zig` "--kv-cache fp8 opens only a family whose
    /// options take it".
    #[test]
    fn kv_cache_fp8_opens_only_a_family_whose_options_take_it() {
        struct Bf16;
        impl CudaFamily for Bf16 {
            const DECL: FamilyDecl = FamilyDecl {
                options: OptionsDecl { ..OptionsDecl::DEFAULT },
                ..FamilyDecl::DEFAULT
            };
        }
        struct Fp8;
        impl CudaFamily for Fp8 {
            const DECL: FamilyDecl = FamilyDecl {
                options: OptionsDecl {
                    kv8: true,
                    ..OptionsDecl::DEFAULT
                },
                ..FamilyDecl::DEFAULT
            };
        }
        let mut o = open("m");
        o.kv8 = true;
        assert!(family::<Bf16>(&o).unwrap_or_default().starts_with("--kv-cache fp8"));
        assert_eq!(family::<Fp8>(&o), None);
        assert_eq!(family::<Bf16>(&open("m")), None);
    }

    /// Upstream: `cuda_refusal.zig` "--loops opens only a looped family, whose
    /// options take the count".
    #[test]
    fn loops_open_only_a_looped_family_whose_options_take_the_count() {
        struct Plain;
        impl CudaFamily for Plain {
            const DECL: FamilyDecl = FamilyDecl {
                options: OptionsDecl { ..OptionsDecl::DEFAULT },
                ..FamilyDecl::DEFAULT
            };
        }
        struct Looped;
        impl CudaFamily for Looped {
            const DECL: FamilyDecl = FamilyDecl {
                options: OptionsDecl {
                    loops: true,
                    ..OptionsDecl::DEFAULT
                },
                ..FamilyDecl::DEFAULT
            };
        }
        let mut o = open("m");
        o.loops = Some(4);
        assert!(family::<Plain>(&o).unwrap_or_default().starts_with("--loops"));
        let mut dory = open("dory");
        dory.loops = Some(4);
        assert_eq!(family::<Looped>(&dory), None);
        assert_eq!(family::<Plain>(&open("m")), None);
    }

    /// Upstream: `cuda_refusal.zig` "a family that explicitly declines a
    /// drafter refuses it".
    #[test]
    fn a_family_that_explicitly_declines_a_drafter_refuses_it() {
        struct Declined;
        impl CudaFamily for Declined {
            const DECL: FamilyDecl = FamilyDecl::DEFAULT;
        }
        let mut o = open("m");
        o.drafter = Some("draft");
        assert!(family::<Declined>(&o)
            .unwrap_or_default()
            .starts_with("--drafter loads a separate drafter"));
    }

    /// Upstream: `cuda_refusal.zig` "a family with no head of its own words its
    /// --drafter refusal".
    #[test]
    fn a_family_with_no_head_of_its_own_words_its_drafter_refusal() {
        struct Headless;
        impl CudaFamily for Headless {
            const DECL: FamilyDecl = FamilyDecl {
                drafter_refusal: Some("--drafter: none yet"),
                ..FamilyDecl::DEFAULT
            };
        }
        let mut o = open("m");
        o.drafter = Some("x");
        assert_eq!(family::<Headless>(&o).as_deref(), Some("--drafter: none yet"));
    }

    /// Upstream: `cuda_refusal.zig` "--learn-conversations opens Nemotron,
    /// GLM-5.3-Flash and a family whose states declare a disk image, no other".
    #[test]
    fn learn_conversations_opens_nemotron_glm_and_kept_disk_families_only() {
        let _env = env_lock();
        struct Other;
        impl CudaFamily for Other {
            const DECL: FamilyDecl = FamilyDecl::DEFAULT;
        }
        struct Imaged;
        impl CudaFamily for Imaged {
            const DECL: FamilyDecl = FamilyDecl {
                kept_disk: Some(KeptDisk { one_rank: false }),
                ..FamilyDecl::DEFAULT
            };
        }
        let mut o = open("m");
        o.learn_conversations = true;
        assert_eq!(family::<Imaged>(&o), None);
        assert_eq!(family::<FlashNext>(&o), None);
        o.tp = 2;
        o.drafts = false;
        assert!(family::<FlashNext>(&o)
            .unwrap_or_default()
            .starts_with("--learn-conversations keeps one rank's"));
        struct OneRank;
        impl CudaFamily for OneRank {
            const DECL: FamilyDecl = FamilyDecl {
                options: OptionsDecl {
                    rank: true,
                    ..OptionsDecl::DEFAULT
                },
                kept_disk: Some(KeptDisk { one_rank: true }),
                ..FamilyDecl::DEFAULT
            };
        }
        struct AllRanks;
        impl CudaFamily for AllRanks {
            const DECL: FamilyDecl = FamilyDecl {
                options: OptionsDecl {
                    rank: true,
                    ..OptionsDecl::DEFAULT
                },
                kept_disk: Some(KeptDisk { one_rank: false }),
                ..FamilyDecl::DEFAULT
            };
        }
        let mut one_rank_tp = open("m");
        one_rank_tp.tp = 2;
        one_rank_tp.learn_conversations = true;
        assert!(family::<OneRank>(&one_rank_tp)
            .unwrap_or_default()
            .starts_with("--learn-conversations keeps one rank's"));
        let mut learn = open("m");
        learn.learn_conversations = true;
        assert_eq!(family::<OneRank>(&learn), None);
        let mut all_tp = open("m");
        all_tp.tp = 2;
        all_tp.learn_conversations = true;
        assert_eq!(family::<AllRanks>(&all_tp), None);
        assert!(family::<Other>(&learn)
            .unwrap_or_default()
            .starts_with("--learn-conversations keeps"));
        assert_eq!(family::<NemotronNative>(&learn), None);
        assert_eq!(family::<GlmFlash>(&learn), None);
        assert_eq!(family::<GlmDsa>(&learn), None);
    }

    /// Upstream: `cuda_refusal.zig` "CUDA MTP controls respect window and
    /// probability bounds".
    #[test]
    fn cuda_mtp_controls_respect_window_and_probability_bounds() {
        for n in [0u32, 8, 15, 23, 31] {
            let mut o = open("nemotron_h_omni");
            o.mtp_drafts = Some(n);
            assert_eq!(backend(&o), None, "n={n}");
        }
        let mut o = open("nemotron_h_omni");
        o.mtp_drafts = Some(32);
        assert!(backend(&o).is_some());
        for c in [0.0f64, 0.5, 1.0] {
            let mut o = open("nemotron_h");
            o.mtp_confidence = Some(c);
            assert_eq!(backend(&o), None, "c={c}");
        }
        for c in [-0.1f64, 1.1, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut o = open("nemotron_h");
            o.mtp_confidence = Some(c);
            assert!(backend(&o).is_some(), "c={c}");
        }
    }

    /// Upstream: `cuda_refusal.zig` "CUDA MTP controls refuse unsupported
    /// families before device work".
    #[test]
    fn cuda_mtp_controls_refuse_unsupported_families_before_device_work() {
        for model_type in ["glm5_next", "lfm2_vl"] {
            assert_eq!(backend(&open(model_type)), None);
            let mut o = open(model_type);
            o.mtp_drafts = Some(0);
            assert!(backend(&o).unwrap_or_default().starts_with("--mtp-drafts"));
        }
        let mut o = open("lfm2_vl");
        o.mtp_confidence = Some(0.0);
        assert!(backend(&o).unwrap_or_default().starts_with("--mtp-drafts"));
    }

    /// Upstream: `cuda_refusal.zig` "policy options are refused by families that
    /// do not implement them".
    #[test]
    fn policy_options_are_refused_by_families_that_do_not_implement_them() {
        for model_type in ["nemotron_h", "lfm2_vl"] {
            let mut o = open(model_type);
            o.policy = "kv=fp8";
            assert!(backend(&o).is_some());
        }
    }

    /// Upstream: `cuda_refusal.zig` "prompt precision: int8 is refused unless a
    /// CUDA family consumes the option".
    #[test]
    fn prompt_precision_int8_is_refused_unless_a_cuda_family_consumes_the_option() {
        struct Bf16;
        impl CudaFamily for Bf16 {
            const DECL: FamilyDecl = FamilyDecl {
                options: OptionsDecl { ..OptionsDecl::DEFAULT },
                ..FamilyDecl::DEFAULT
            };
        }
        struct Int8;
        impl CudaFamily for Int8 {
            const DECL: FamilyDecl = FamilyDecl {
                options: OptionsDecl {
                    prompt_int8: true,
                    ..OptionsDecl::DEFAULT
                },
                ..FamilyDecl::DEFAULT
            };
        }
        let mut request = open("m");
        request.prompt_int8 = true;
        assert!(family::<Bf16>(&request)
            .unwrap_or_default()
            .starts_with("--prompt-precision int8:"));
        assert_eq!(family::<Int8>(&request), None);
        assert_eq!(family::<Bf16>(&open("m")), None);
    }

    /// Upstream: `cuda_refusal.zig` "CUDA prompt cache admission: a promptless
    /// family accepts null and zero and refuses a positive budget".
    #[test]
    fn cuda_prompt_cache_admission_refuses_a_positive_budget_on_a_promptless_family() {
        struct Promptless;
        impl CudaFamily for Promptless {
            const DECL: FamilyDecl = FamilyDecl {
                keeps_no_prompts: true,
                ..FamilyDecl::DEFAULT
            };
        }
        struct Declined;
        impl CudaFamily for Declined {
            const DECL: FamilyDecl = FamilyDecl::DEFAULT;
        }
        for gib in [None, Some(0.0), Some(4.0)] {
            let mut o = open("m");
            o.prompt_cache_gib = gib;
            if gib.unwrap_or(0.0) > 0.0 {
                assert_eq!(family::<Promptless>(&o).as_deref(), Some(NO_PROMPTS));
            } else {
                assert_eq!(family::<Promptless>(&o), None);
            }
            assert_eq!(family::<Declined>(&o), None);
        }
        let mut o = open("lfm2_moe");
        o.prompt_cache_gib = Some(4.0);
        assert_eq!(family::<Lfm2Moe>(&o), None);
    }

    /// Upstream: `cuda_refusal.zig` "--spill-gib and --checkpoint-slots open
    /// the families with a disk image; GLM takes slots, the rest refuse them by
    /// name".
    #[test]
    fn spill_and_checkpoint_slots_open_families_with_a_disk_image() {
        let _env = env_lock();
        let mut spilled = open("m");
        spilled.learn = Some("/s");
        spilled.learn_conversations = true;
        spilled.spill = Spill::Evicted;
        spilled.keep = Some(2);
        assert_eq!(backend(&spilled), None);
        assert_eq!(family::<NemotronNative>(&spilled), None);
        assert_eq!(family::<Qwen35Dense>(&spilled), None);
        assert_eq!(family::<Qwen35Moe>(&spilled), None);
        assert_eq!(family::<FlashNext>(&spilled), None);
        assert!(family::<GlmFlash>(&spilled)
            .unwrap_or_default()
            .starts_with("--spill-gib keeps evicted states"));
        let mut finish = open("glm5_next");
        finish.learn = Some("/s");
        finish.learn_conversations = true;
        finish.spill = Spill::Finish;
        let mut slots = open("glm5_next");
        slots.learn = Some("/s");
        slots.learn_conversations = true;
        slots.keep = Some(2);
        assert!(family::<GlmFlash>(&finish)
            .unwrap_or_default()
            .starts_with("--spill-gib: GLM-5.3-Flash "));
        assert_eq!(family::<GlmFlash>(&slots), None);
        let mut glue = open("glm5_next");
        glue.learn = Some("/s");
        glue.learn_conversations = true;
        assert_eq!(family::<GlmFlash>(&glue), None);
        let mut full_finish = finish;
        full_finish.model_type = "glm_moe_dsa";
        let mut full_slots = slots;
        full_slots.model_type = "glm_moe_dsa";
        let mut full_open = glue;
        full_open.model_type = "glm_moe_dsa";
        assert!(family::<GlmDsa>(&spilled)
            .unwrap_or_default()
            .starts_with("--spill-gib keeps evicted states"));
        let named = family::<GlmDsa>(&full_finish).unwrap_or_default();
        assert!(named.starts_with("--spill-gib: full GLM-5.3 "));
        assert!(!named.contains("Flash"));
        assert_eq!(family::<GlmDsa>(&full_slots), None);
        assert_eq!(family::<GlmDsa>(&full_open), None);
        struct Other;
        impl CudaFamily for Other {
            const DECL: FamilyDecl = FamilyDecl::DEFAULT;
        }
        assert!(family::<Other>(&spilled)
            .unwrap_or_default()
            .starts_with("--spill-gib keeps evicted states"));
        let mut keep = open("m");
        keep.keep = Some(2);
        assert!(backend(&keep)
            .unwrap_or_default()
            .starts_with("--checkpoint-slots sets how many"));
        assert_eq!(backend(&open("m")), None);
    }

    /// Upstream: `cuda_refusal.zig` "GLM keeps its prompt states on disk with
    /// --learn-conversations alone, and refuses it with TF_GLM_KV_LIVE_HALF=1".
    #[test]
    fn glm_keeps_prompt_states_on_disk_and_refuses_it_with_live_half() {
        let _env = env_lock();
        let mut spill = open("glm5_next");
        spill.learn = Some("/s");
        spill.learn_conversations = true;
        spill.spill = Spill::Evicted;
        assert!(family::<GlmFlash>(&spill)
            .unwrap_or_default()
            .starts_with("--spill-gib keeps evicted states"));
        let mut learn = open("glm5_next");
        learn.learn = Some("/s");
        learn.learn_conversations = true;
        assert_eq!(family::<GlmFlash>(&learn), None);
        // Safety: the test sets and restores the only environment variable it reads.
        unsafe {
            let before = std::env::var("TF_GLM_KV_LIVE_HALF").ok();
            std::env::set_var("TF_GLM_KV_LIVE_HALF", "1");
            let got = family::<GlmFlash>(&learn);
            match before {
                Some(v) => std::env::set_var("TF_GLM_KV_LIVE_HALF", v),
                None => std::env::remove_var("TF_GLM_KV_LIVE_HALF"),
            }
            assert!(got
                .unwrap_or_default()
                .starts_with("--learn-conversations and TF_GLM_KV_LIVE_HALF=1"));
        }
    }

    /// Upstream: `cuda_refusal.zig` "the CUDA server's startup check covers the
    /// Flash Next table only for a Flash Next checkpoint".
    #[test]
    fn the_cuda_servers_startup_check_covers_the_flash_next_table_only_for_flash_next() {
        assert!(startup_flags(&open("qwen4_exp")).flashnext);
        assert!(!startup_flags(&open("nemotron_h")).flashnext);
        let why = startup(&open("qwen4_exp"), &Fixture).unwrap();
        assert!(why.starts_with("TF_FLASHNEXT_GPU_TOPK"));
        assert_eq!(startup(&open("nemotron_h"), &Fixture), None);
    }

    /// Upstream: `cuda_refusal.zig` "a rank outside its world and a world the
    /// family does not serve refuse by name before admission".
    #[test]
    fn a_rank_outside_its_world_and_an_unserved_world_refuse_by_name_before_admission() {
        let mut o = open("m");
        o.tp = 3;
        o.given.tp = true;
        assert_eq!(
            place::<FlashNext>(&o).as_deref(),
            Some("Flash Next on CUDA runs on one GPU or at --tp 2 (two ranks): serve with --tp 1 or --tp 2")
        );
        let mut o = open("m");
        o.rank = 1;
        o.given.rank = true;
        assert_eq!(
            place::<FlashNext>(&o).as_deref(),
            Some("argument --rank: 1 is not below --tp 1")
        );
        let mut o = open("m");
        o.tp = 2;
        o.rank = 1;
        o.given.tp = true;
        o.given.rank = true;
        assert_eq!(place::<FlashNext>(&o), None);
        assert_eq!(place::<FlashNext>(&open("m")), None);
    }

    /// Upstream: `cuda_refusal.zig` "SenseNova loop: CUDA rejects unsupported
    /// modes".
    #[test]
    fn sensenova_loop_cuda_rejects_unsupported_modes() {
        let mut o = open("sensenova_loop");
        assert_eq!(backend(&o), None);
        o.vision = Some(VisionOpen::default());
        assert!(backend(&o)
            .unwrap_or_default()
            .starts_with("SenseNova Loop supports text only"));
        let mut o = open("sensenova_loop");
        o.drafter = Some("mtp");
        assert_eq!(backend(&o), None);
        assert_eq!(family::<Qwen35Loop>(&o), None);
        let mut o = open("sensenova_loop");
        o.mtp_drafts = Some(1);
        assert!(backend(&o)
            .unwrap_or_default()
            .starts_with("--mtp-drafts: this CUDA family"));
        let mut o = open("sensenova_loop");
        o.slide = true;
        assert!(backend(&o)
            .unwrap_or_default()
            .starts_with("SenseNova Loop does not support learning"));
        let mut o = open("sensenova_loop");
        o.learn_conversations = true;
        assert!(backend(&o)
            .unwrap_or_default()
            .starts_with("SenseNova Loop does not support learning"));
        let mut o = open("sensenova_loop");
        o.tp = 2;
        assert!(backend(&o)
            .unwrap_or_default()
            .starts_with("SenseNova Loop does not support pipeline"));
        let mut o = open("sensenova_loop");
        o.rank = 1;
        assert!(backend(&o)
            .unwrap_or_default()
            .starts_with("SenseNova Loop does not support pipeline"));
        let mut o = open("sensenova_loop");
        o.loops = Some(2);
        assert_eq!(family::<Qwen35Loop>(&o), None);
        o.loops = Some(0);
        assert!(backend(&o).unwrap_or_default().starts_with("--loops:"));
        o.loops = Some(5);
        assert!(backend(&o).unwrap_or_default().starts_with("--loops:"));
    }

    /// Port-added walk: the Sm110 product gate's ordered checks.
    #[test]
    fn sm110_product_refuses_unqualified_models_and_flags_in_order() {
        let o = open("llama");
        assert_eq!(
            sm110_product(&o, false, true).as_deref(),
            Some("sm_110 product: llama is not qualified; serve Qwen3.8-27B")
        );
        assert_eq!(
            sm110_product(&o, true, true).as_deref(),
            Some("sm_110 product: MOSS-Image is not qualified; serve Qwen3.8-27B")
        );
        let mut o = open("qwen3_5");
        o.drafts = true;
        o.drafter = Some("d");
        assert_eq!(sm110_product(&o, false, true), None);
        o.tp = 2;
        assert_eq!(
            sm110_product(&o, false, true).as_deref(),
            Some("sm_110 product: --tp and --rank must select one GPU")
        );
        o.tp = 1;
        o.vision = Some(VisionOpen::default());
        assert_eq!(
            sm110_product(&o, false, true).as_deref(),
            Some("sm_110 product: --vision is not qualified; serve text without --vision")
        );
        o.vision = None;
        o.precision = Some(Precision::Full);
        assert_eq!(
            sm110_product(&o, false, true).as_deref(),
            Some("sm_110 product: --precision full is not qualified; use checkpoint precision")
        );
        o.precision = None;
        o.mtp_drafts = Some(2);
        assert_eq!(
            sm110_product(&o, false, true).as_deref(),
            Some("sm_110 product: --mtp-drafts is not qualified; use the DFlash2 drafter")
        );
        o.mtp_drafts = None;
        o.drafter = None;
        assert_eq!(
            sm110_product(&o, false, true).as_deref(),
            Some("sm_110 product: use --drafter with a DFlash2 checkpoint and omit --no-drafts")
        );
        o.drafter = Some("d");
        o.drafter_bits = 0;
        assert_eq!(
            sm110_product(&o, false, true).as_deref(),
            Some("sm_110 product: --drafter-bits must be 4 for the qualified DFlash2 path")
        );
        o.drafter_bits = 4;
        assert_eq!(
            sm110_product(&o, false, false).as_deref(),
            Some("sm_110 product: use the Qwen3.8-27B MLX affine 4-bit/group-64 or NVIDIA ModelOpt NVFP4 checkpoint")
        );
    }

    /// Port-added walk: a zero stream or an unpaged spill still obeys the
    /// global ordering (backend before family).
    #[test]
    fn backend_checks_run_before_family_admission() {
        let mut o = open("qwen3_5");
        o.speed_up = Some("r.json");
        o.drafter = Some("x");
        assert!(backend(&o).is_some());
        o.speed_up = None;
        assert_eq!(family::<Qwen35Dense>(&o), None);
    }
}
