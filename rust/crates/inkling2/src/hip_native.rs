//! Inkling 2 Mini on one HIP rank, text only: the serve flags it refuses before
//! any load.
//!
//! Port of `zig/src/families/inkling2/hip_native.zig` (30 lines) and the
//! family's shared HIP refusal hook (`hip_families.zig`). The crate has no
//! `tensorfold-engine` dependency, so [`Open`] is the local subset of
//! `engine_api.Open` these refusals read.

use crate::config;
use crate::r#loop;

/// `config.json`'s name for Inkling 2 Mini, as the CUDA and Metal families read
/// it.
pub const MODEL_TYPE: &str = "inkling2_loop";

/// The largest `--prompt-cache-gib` budget taken, as on Metal
/// (`native/inkling2.zig`).
const MOST_CACHE_GIB: f64 = 1024.0 * 1024.0;

/// One run's serve flags (the subset of `engine_api.Open` the HIP refusals
/// read; defaults mirror `engine_api.Open`).
#[derive(Clone, Debug, PartialEq)]
pub struct Open {
    pub dir: String,
    pub model_type: String,
    pub tp: u32,
    pub cfg_enabled: bool,
    pub cfg_batched: bool,
    pub loops: Option<u32>,
    pub mtp_drafts: Option<u32>,
    pub mtp_confidence: Option<f64>,
    pub precision: Option<Precision>,
    pub prompt_int8: bool,
    pub learn: Option<String>,
    pub learn_conversations: bool,
    pub prompt_cache_gib: Option<f64>,
    pub rope_yarn: Option<f64>,
    // The remaining flags refusal ignores; kept so the upstream pass case reads
    // the same.
    pub context: Option<u32>,
    pub lanes: u32,
    pub lanes_fixed: bool,
    pub drafts: bool,
    pub prompt_cache_over_cap: bool,
    pub keep: u32,
    pub decode_share: f64,
    pub device: u32,
    pub recall: bool,
    pub execution_witness: bool,
    pub vision: Option<()>,
}

/// `--precision`'s named choices (engine_api.Precision).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    Full,
    Checkpoint,
}

impl Default for Open {
    fn default() -> Open {
        Open {
            dir: String::new(),
            model_type: String::new(),
            tp: 1,
            cfg_enabled: false,
            cfg_batched: false,
            loops: None,
            mtp_drafts: None,
            mtp_confidence: None,
            precision: None,
            prompt_int8: false,
            learn: None,
            learn_conversations: false,
            prompt_cache_gib: None,
            rope_yarn: None,
            context: None,
            lanes: 8,
            lanes_fixed: false,
            drafts: true,
            prompt_cache_over_cap: false,
            keep: 0,
            decode_share: 0.0,
            device: 0,
            recall: false,
            execution_witness: false,
            vision: None,
        }
    }
}

/// Whether this family reads `model_type` (its own only; no aliases).
///
/// Upstream: `hip_families.zig:8  pub fn reads`.
pub fn reads(model_type: &str) -> bool {
    model_type == MODEL_TYPE
}

/// Why these flags cannot open Inkling 2 Mini on HIP.
///
/// Upstream: `hip_native.zig:14  pub fn refusal`.
pub fn refusal(o: &Open) -> Option<&'static str> {
    if o.tp != 1 {
        return Some("inkling2_loop: this HIP engine serves one rank; serve with --tp 1");
    }
    if o.cfg_enabled || o.cfg_batched {
        return Some(
            "inkling2_loop: classifier-free guidance is unsupported; serve without --cfg-gamma, --cfg-allow-request-gamma and --cfg-batched",
        );
    }
    if o.loops.is_some() {
        return Some(
            "inkling2_loop: the model has exactly three core passes; --loops cannot override them",
        );
    }
    if o.mtp_drafts.is_some() || o.mtp_confidence.is_some() {
        return Some(
            "inkling2_loop: external draft controls are unsupported; serve without --mtp-drafts and --mtp-confidence",
        );
    }
    if o.precision.is_some() {
        return Some(
            "inkling2_loop: the checkpoint's NVFP4, MXFP8 and BF16 arithmetic is fixed; serve without --precision",
        );
    }
    if o.prompt_int8 {
        return Some(
            "inkling2_loop: the prompt matmuls keep the checkpoint's arithmetic; serve without --prompt-precision int8",
        );
    }
    if o.learn.is_some() || o.learn_conversations {
        return Some(
            "inkling2_loop: learned disk states are not implemented; serve without --learn and --learn-conversations",
        );
    }
    // a negative budget is the host's own refusal (native/hip.zig checkGroup)
    if let Some(g) = o.prompt_cache_gib {
        if !g.is_finite() || g > MOST_CACHE_GIB {
            return Some(
                "inkling2_loop: --prompt-cache-gib must be a finite budget of at most 1048576 GiB; serve with a smaller one",
            );
        }
    }
    None
}

/// The HIP host's refusal hook for this family: its own refusal first, then the
/// shared ones (`hip_families.zig:34 refused`).
pub fn refused(o: &Open) -> Option<&'static str> {
    if let Some(why) = refusal(o) {
        return Some(why);
    }
    if o.rope_yarn.is_some() {
        return Some(
            "--rope-yarn: the native HIP engine has no YaRN rope; serve without --rope-yarn, or on CUDA",
        );
    }
    None
}

/// Checkpoint config admission on one HIP rank: refuses EXL3 Mini and any
/// non-ModelOpt quantization.
///
/// Upstream: `hip_native.zig:28  pub fn validateConfig`.
pub fn validate_config(c: &config::Config) -> Result<(), r#loop::Error> {
    r#loop::validate_load(c, 1, false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{self, Quant};
    use crate::r#loop;

    const MINI: &[u8] = include_bytes!("../tests/fixtures/mini_config.json");

    fn mini() -> Open {
        Open {
            dir: "d".to_string(),
            model_type: MODEL_TYPE.to_string(),
            ..Open::default()
        }
    }

    fn why(o: Open) -> &'static str {
        refused(&o).unwrap_or("")
    }

    #[test]
    fn inkling2_hip_refusals_the_family_reads_inkling_2_minis_model_type() {
        // Upstream hip_native_test.zig:21
        assert_eq!(MODEL_TYPE, "inkling2_loop");
        assert!(reads(MODEL_TYPE) && !reads("inkling2"));
    }

    #[test]
    fn inkling2_hip_refusals_tp_above_one_rank() {
        // Upstream hip_native_test.zig:26
        assert_eq!(
            why(Open { tp: 2, ..mini() }),
            "inkling2_loop: this HIP engine serves one rank; serve with --tp 1"
        );
    }

    #[test]
    fn inkling2_hip_refusals_classifier_free_guidance() {
        // Upstream hip_native_test.zig:30
        assert_eq!(
            why(Open {
                cfg_enabled: true,
                ..mini()
            }),
            "inkling2_loop: classifier-free guidance is unsupported; serve without --cfg-gamma, --cfg-allow-request-gamma and --cfg-batched"
        );
    }

    #[test]
    fn inkling2_hip_refusals_batched_classifier_free_guidance() {
        // Upstream hip_native_test.zig:34
        assert_eq!(
            why(Open {
                cfg_batched: true,
                ..mini()
            }),
            "inkling2_loop: classifier-free guidance is unsupported; serve without --cfg-gamma, --cfg-allow-request-gamma and --cfg-batched"
        );
    }

    #[test]
    fn inkling2_hip_refusals_loops() {
        // Upstream hip_native_test.zig:38
        assert_eq!(
            why(Open {
                loops: Some(3),
                ..mini()
            }),
            "inkling2_loop: the model has exactly three core passes; --loops cannot override them"
        );
    }

    #[test]
    fn inkling2_hip_refusals_mtp_drafts_zero_included() {
        // Upstream hip_native_test.zig:42
        let msg = "inkling2_loop: external draft controls are unsupported; serve without --mtp-drafts and --mtp-confidence";
        assert_eq!(
            why(Open {
                mtp_drafts: Some(2),
                ..mini()
            }),
            msg
        );
        assert_eq!(
            why(Open {
                mtp_drafts: Some(0),
                ..mini()
            }),
            msg
        );
    }

    #[test]
    fn inkling2_hip_refusals_mtp_confidence() {
        // Upstream hip_native_test.zig:48
        assert_eq!(
            why(Open {
                mtp_confidence: Some(0.5),
                ..mini()
            }),
            "inkling2_loop: external draft controls are unsupported; serve without --mtp-drafts and --mtp-confidence"
        );
    }

    #[test]
    fn inkling2_hip_refusals_precision_full_and_checkpoint() {
        // Upstream hip_native_test.zig:52
        let msg = "inkling2_loop: the checkpoint's NVFP4, MXFP8 and BF16 arithmetic is fixed; serve without --precision";
        assert_eq!(
            why(Open {
                precision: Some(Precision::Full),
                ..mini()
            }),
            msg
        );
        assert_eq!(
            why(Open {
                precision: Some(Precision::Checkpoint),
                ..mini()
            }),
            msg
        );
    }

    #[test]
    fn inkling2_hip_refusals_prompt_precision_int8() {
        // Upstream hip_native_test.zig:58
        assert_eq!(
            why(Open {
                prompt_int8: true,
                ..mini()
            }),
            "inkling2_loop: the prompt matmuls keep the checkpoint's arithmetic; serve without --prompt-precision int8"
        );
    }

    #[test]
    fn inkling2_hip_refusals_learn() {
        // Upstream hip_native_test.zig:62
        assert_eq!(
            why(Open {
                learn: Some("/learned".to_string()),
                ..mini()
            }),
            "inkling2_loop: learned disk states are not implemented; serve without --learn and --learn-conversations"
        );
    }

    #[test]
    fn inkling2_hip_refusals_learn_conversations() {
        // Upstream hip_native_test.zig:66
        assert_eq!(
            why(Open {
                learn_conversations: true,
                ..mini()
            }),
            "inkling2_loop: learned disk states are not implemented; serve without --learn and --learn-conversations"
        );
    }

    #[test]
    fn inkling2_hip_refusals_a_non_finite_or_huge_prompt_cache_gib_a_negative_one_is_the_hosts() {
        // Upstream hip_native_test.zig:70
        let msg = "inkling2_loop: --prompt-cache-gib must be a finite budget of at most 1048576 GiB; serve with a smaller one";
        for g in [
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            1024.0 * 1024.0 + 1.0,
        ] {
            assert_eq!(
                why(Open {
                    prompt_cache_gib: Some(g),
                    ..mini()
                }),
                msg
            );
        }
        for g in [0.0, 1024.0 * 1024.0, -1.0] {
            assert_eq!(
                why(Open {
                    prompt_cache_gib: Some(g),
                    ..mini()
                }),
                ""
            );
        }
    }

    #[test]
    fn inkling2_hip_refusals_one_ranks_text_settings_pass() {
        // Upstream hip_native_test.zig:76
        let o = Open {
            context: Some(65536),
            lanes: 4,
            lanes_fixed: true,
            drafts: false,
            prompt_cache_gib: Some(8.0),
            prompt_cache_over_cap: true,
            keep: 16,
            decode_share: 0.5,
            device: 0,
            recall: true,
            execution_witness: true,
            vision: Some(()),
            ..mini()
        };
        assert_eq!(why(o), "");
        assert_eq!(why(mini()), "");
    }

    #[test]
    fn inkling2_hip_refusals_the_shared_hip_refusals_still_follow_the_familys() {
        // Upstream hip_native_test.zig:94
        assert_eq!(
            why(Open {
                rope_yarn: Some(4.0),
                ..mini()
            }),
            "--rope-yarn: the native HIP engine has no YaRN rope; serve without --rope-yarn, or on CUDA"
        );
    }

    #[test]
    fn inkling2_hip_refusals_validate_config_accepts_modelopt_nvfp4_and_refuses_exl3_mini_v1_and_v2()
     {
        // Upstream hip_native_test.zig:98
        let mut why = config::Why::default();
        let ok = config::parse(MINI, &mut why).expect("mini config");
        assert_eq!(validate_config(&ok), Ok(()));
        let base = std::str::from_utf8(MINI).unwrap();
        let from = "  \"quantization_config\": {\n    \"quant_method\": \"modelopt\",\n    \"quant_algo\": \"NVFP4\"\n  }";
        assert_eq!(base.matches(from).count(), 1);
        for fmt in ["inkling2-mini-exl3-v1", "inkling2-mini-exl3-v2"] {
            let to = format!(
                "  \"quantization_config\": {{\n    \"quant_method\": \"exl3\",\n    \"format\": \"{fmt}\"\n  }}"
            );
            let edited = base.replace(from, &to);
            let mut why_exl3 = config::Why::default();
            let exl3 = config::parse(edited.as_bytes(), &mut why_exl3).expect("exl3 config parses");
            assert_eq!(exl3.quant, Quant::Exl3MiniV1);
            assert_eq!(validate_config(&exl3), Err(r#loop::Error::UnsupportedQuant));
        }
    }
}
