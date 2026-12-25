//! The Metal engine's host-visible admission policy: its family table and
//! the `--learn`, `--spill-gib`, `--speed-up`, `--mtp-*`, `--recall`, `--slide`
//! and `--prompt-precision` refusals before any weights or device are touched.
//!
//! Port of `zig/src/native/metal.zig`'s `families`, `refusal`, `isGemma4`,
//! `prompt_int8_refusal`, `recall_refusal` and the early checks of `open`, plus
//! `metal_spill.zig`/`disk_spill.zig`'s slot and flag rules. The live engine
//! opens (`open`, `openQwen27`, `openFlashNext`, `openGlm`, `openGlmDsa`) and
//! the `Host` threading/ownership stay in the Metal engine layer.

use tensorfold_engine::open::{Open, Spill};

/// Every checkpoint-wide MLX affine width the per-module readers take (oQ quants): 2-8 bits but 7, groups 32-128.
///
/// Upstream: `metal.zig:21  affine_widths`.
pub const AFFINE_WIDTHS: [&str; 18] = [
    "mlx-q2g32", "mlx-q2g64", "mlx-q2g128",
    "mlx-q3g32", "mlx-q3g64", "mlx-q3g128",
    "mlx-q4g32", "mlx-q4g64", "mlx-q4g128",
    "mlx-q5g32", "mlx-q5g64", "mlx-q5g128",
    "mlx-q6g32", "mlx-q6g64", "mlx-q6g128",
    "mlx-q8g32", "mlx-q8g64", "mlx-q8g128",
];

/// Flash Next's: the MLX affine widths, and TFQ3 when the checkpoint holds its `.tffpw` records (tfq3_files.hasRecords).
///
/// Upstream: `metal.zig:33  flashnext_formats`.
pub const FLASHNEXT_FORMATS: [&str; 20] = [
    "mlx-q2g32", "mlx-q2g64", "mlx-q2g128",
    "mlx-q3g32", "mlx-q3g64", "mlx-q3g128",
    "mlx-q4g32", "mlx-q4g64", "mlx-q4g128",
    "mlx-q5g32", "mlx-q5g64", "mlx-q5g128",
    "mlx-q6g32", "mlx-q6g64", "mlx-q6g128",
    "mlx-q8g32", "mlx-q8g64", "mlx-q8g128",
    "tfq3", "exlr8",
];

/// Gemma 4's: MLX affine 2-6 or 8 bits in groups of 64, uniform or per module (oQ packs).
///
/// Upstream: `metal.zig:35  gemma4_widths`.
pub const GEMMA4_WIDTHS: [&str; 6] = [
    "mlx-q2g64", "mlx-q3g64", "mlx-q4g64", "mlx-q5g64", "mlx-q6g64", "mlx-q8g64",
];

/// Qwen4's host formats (upstream `@import("qwen4").family.native_host.formats`).
pub const QWEN4_HOST_FORMATS: [&str; 10] = [
    "exlr8", "bf16", "mlx-q4g32", "mlx-q4g64", "mlx-q4g128", "mlx-q8g32",
    "mlx-q8g64", "mlx-q8g128", "modelopt-fp8", "modelopt-nvfp4",
];

const FISH_OMNI: &[&str] = &["fp8-block128", "nvfp4"];
const GLM5_NEXT: &[&str] = &["mlx-q4g64", "tfq3"];
const SENSENOVA: &[&str] = &["bf16", "awq", "mlx-q4g64", "mlx-q5g64", "mlx-q6g64", "mlx-q8g64"];
const LFM3: &[&str] = &["mlx-q4g32", "mlx-q4g64", "mlx-q6g64", "mlx-q8g64"];
const LFM2_MOE: &[&str] = &["mlx-q4g64", "mlx-q6g64", "mlx-q8g64"];
const BF16: &[&str] = &["bf16"];
const LLAMA_FORMATS: &[&str] = &["bf16", "compressed-tensors-int4-g32", "tfq5"];
const TFQ5: &[&str] = &["tfq5"];
const INKLING2_LOOP: &[&str] = &["modelopt-nvfp4", "tfq3", "tfq5"];
const INKLING2: &[&str] = &["exl3"];
const MINIMAX: &[&str] = &["mlx-q3g64", "mlx-q8g64"];
const HY4: &[&str] = &["mlx-q4g64", "mlx-q8g64"];
const FLINT: &[&str] = &["mlx-q4g64"];
const RICURSIVE: &[&str] = &["bf16", "modelopt-nvfp4-mlp"];

/// The Metal families and their formats, in upstream's order.
///
/// Upstream: `metal.zig:38  pub const families`.
#[must_use]
pub fn families() -> Vec<(&'static str, &'static [&'static str])> {
    vec![
        ("kimi_k3", &["mxfp4"]),
        ("kimi_k31", &["mxfp4"]),
        ("qwen4", &QWEN4_HOST_FORMATS),
        ("qwen4_text", &QWEN4_HOST_FORMATS),
        ("fish_omni", FISH_OMNI),
        ("nemotron_h", &AFFINE_WIDTHS),
        ("nemotron_h_puzzle", &AFFINE_WIDTHS),
        ("qwen4_exp", &FLASHNEXT_FORMATS),
        ("glm5_next", GLM5_NEXT),
        ("qwen3_5", &AFFINE_WIDTHS),
        ("qwen3_5_moe", &AFFINE_WIDTHS),
        ("sensenova_loop", SENSENOVA),
        ("lfm3", LFM3),
        ("lfm3_vl", LFM3),
        ("lfm2_moe", LFM2_MOE),
        ("glm_moe_dsa", &["exlr8"]),
        ("gemma4", &GEMMA4_WIDTHS),
        ("gemma4_unified", &GEMMA4_WIDTHS),
        ("step5_vl", &["mlx-q2g128"]),
        ("spark2_5", &["bf16", "mlx-q2g64", "mlx-q3g64", "mlx-q4g64", "mlx-q5g64", "mlx-q6g64", "mlx-q8g64"]),
        ("inkling2_loop", INKLING2_LOOP),
        ("inkling2", INKLING2),
        ("minimax_m3_vl", MINIMAX),
        ("hy_v4_flash", HY4),
        ("qwen3", BF16),
        ("llama", LLAMA_FORMATS),
        ("qwen2", TFQ5),
        ("flint", FLINT),
        ("unlimited-ocr", BF16),
        ("ricursive", RICURSIVE),
    ]
}

/// Gemma 4 31B (gemma4) and 12B (gemma4_unified, its text model): one native family.
///
/// Upstream: `metal.zig:79  fn isGemma4`.
#[must_use]
pub fn is_gemma4(model_type: &str) -> bool {
    matches!(model_type, "gemma4" | "gemma4_unified")
}

/// Upstream: `metal.zig:323  pub const prompt_int8_refusal`.
pub const PROMPT_INT8_REFUSAL: &str =
    "--prompt-precision int8 is the CUDA Qwen3.5 engine's; the Metal engines prompt in bf16: serve without it";

/// Upstream: `metal.zig:325  const recall_refusal`.
pub const RECALL_REFUSAL: &str =
    "--recall drafts from a record in the lane engine's rounds; Flash Next's replay engine copies from its own history on the GPU and reads no record yet: serve it without --recall, --recall-dir, --recall-gib or --recall-read-only";

/// Upstream: `metal.zig:285  const models`.
const VARIANT_REFUSAL: &str =
    "--variant selects an EXLR8 manifest; this family has no native variant selector";
const KV8_REFUSAL: &str =
    "--kv-cache fp8 keeps fp8 caches on CUDA; the Metal engines keep bf16: serve without it";
const ROPE_YARN_REFUSAL: &str =
    "--rope-yarn: the Metal engine has no YaRN rope; serve without --rope-yarn";
const CFG_REFUSAL: &str = "--cfg-* guidance requires a Drama 3 speech model";

/// The Metal engine's `--learn` / `--drafter` / `--speed-up` / `--kv-cache`
/// refusals before any weights load.
///
/// Upstream: `metal.zig:331  fn refusal`.
#[must_use]
pub fn refusal(o: &Open<'_>, dense: bool) -> Option<String> {
    refusal_with(o, dense, legacy_pocket())
}

/// [`refusal`] with the legacy-pocket switch given (upstream
/// `mem_ctrl.useLegacyPocket()` reads `TF_SLIDE_LEGACY`).
#[must_use]
pub fn refusal_with(o: &Open<'_>, dense: bool, legacy_pocket: bool) -> Option<String> {
    let t = o.model_type;
    if o.variant.is_some() && !dense {
        return Some(VARIANT_REFUSAL.into());
    }
    let loop_sn = t == "sensenova_loop";
    if o.kv8 {
        return Some(KV8_REFUSAL.into());
    }
    if o.prompt_int8 {
        return Some(PROMPT_INT8_REFUSAL.into());
    }
    let supports_v3 = !legacy_pocket && matches!(t, "nemotron_h" | "qwen3_5" | "qwen3_5_moe");
    // the Metal learner registry holds Nemotron (and, with the v3 controller,
    // the Qwen3.5-family learners declared above)
    let learners_supports = t == "nemotron_h";
    if !learners_supports && !supports_v3 {
        if let Some(why) = o.slide_refusal("Macs") {
            return Some(why);
        }
    }
    if let Some(why) = tensorfold_qwen27::mtp_flags::refusal(
        o.mtp_drafts,
        o.mtp_confidence,
        o.drafter.is_some(),
        matches!(t, "qwen3_5" | "qwen3_5_moe") && dense,
    ) {
        return Some(why);
    }
    if o.drafter.is_some()
        && (!dense || loop_sn)
        && !is_gemma4(t)
        && t != "llama"
        && t != "qwen3_5_moe"
        && t != "flint"
        && t != "glm5_next"
        && t != "inkling2_loop"
        && t != "ricursive"
    {
        return Some("--drafter is supported for Qwen3.8-27B-class checkpoints (qwen3_5 with its own output head), Qwen3.5-MoE (qwen3_5_moe), GLM-5.3-Flash (glm5_next), Gemma 4 dense, Flint (DFlash2 on M5), Inkling 2 Mini (DSpark), Llama (a smaller Llama on the same tokenizer) and Ripple (its DFlash2 drafter)".into());
    }
    let one_mac = one_mac_name(t, dense);
    if o.speed_up.is_some() {
        if let Some(name) = one_mac {
            return Some(format!(
                "--speed-up joins two Macs for Flash Next, GLM-5.3-Flash and GLM-5.3 only: serve {name} without it"
            ));
        }
    }
    if o.recall && t == "qwen4_exp" {
        return Some(RECALL_REFUSAL.into());
    }
    if let Some(why) = spill_refusal(o) {
        return Some(why);
    }
    o.learn?;
    if o.learn_conversations && (loop_sn || (t == "qwen3_5" && dense)) {
        return None;
    }
    let name = learn_name(t, dense)?;
    if o.learn_conversations {
        return Some(format!(
            "{} keeps conversation states on disk for Qwen3.8-27B, Nemotron, Flash Next and GLM-5.3-Flash: serve {name} without it",
            spill_flag(o)
        ));
    }
    let or_talks = if loop_sn {
        " (keeps conversation states on disk with --learn-conversations)"
    } else if dense && t == "qwen3_5" {
        " (Qwen3.8-27B keeps conversation states on disk with --learn-conversations)"
    } else {
        ""
    };
    Some(format!(
        "--learn learns prompt prefixes for Nemotron, Flash Next and GLM-5.3-Flash only{or_talks}: serve {name} without --learn, --learn-dir or --learn-gib"
    ))
}

fn one_mac_name(t: &str, dense: bool) -> Option<&'static str> {
    if t == "sensenova_loop" {
        Some("SenseNova-Loop")
    } else if t == "nemotron_h" {
        Some("Nemotron")
    } else if t == "nemotron_h_puzzle" {
        Some("Nemotron 3.5 Bolt")
    } else if t == "lfm2_moe" {
        Some("LFM2.5-24B-A2B")
    } else if is_gemma4(t) {
        Some("Gemma 4")
    } else if t == "step5_vl" {
        Some("Step-5")
    } else if t == "spark2_5" {
        Some("Spark-X2.6")
    } else if t == "minimax_m3_vl" {
        Some("MiniMax-M3.1-Flash")
    } else if t == "qwen3_5_moe" {
        Some("Qwen3.5-MoE")
    } else if t == "llama" {
        Some("Llama")
    } else if t == "qwen2" {
        Some("Qwen2")
    } else if t == "flint" {
        Some("Flint")
    } else if t == "unlimited-ocr" {
        Some("Unlimited-OCR-2")
    } else if t == "ricursive" {
        Some("Ripple")
    } else if t != "qwen3_5" {
        None
    } else if dense {
        Some("Qwen3.8-27B")
    } else {
        Some("Qwen3.5-2B")
    }
}

fn learn_name(t: &str, dense: bool) -> Option<&'static str> {
    if t == "sensenova_loop" {
        Some("SenseNova-Loop")
    } else if t == "glm_moe_dsa" {
        Some("GLM-5.3 (EXLR8)")
    } else if t == "lfm2_moe" {
        Some("LFM2.5-24B-A2B")
    } else if is_gemma4(t) {
        Some("Gemma 4")
    } else if t == "step5_vl" {
        Some("Step-5")
    } else if t == "spark2_5" {
        Some("Spark-X2.6")
    } else if t == "minimax_m3_vl" {
        Some("MiniMax-M3.1-Flash")
    } else if t == "qwen3_5_moe" {
        Some("Qwen3.5-MoE")
    } else if t == "llama" {
        Some("Llama")
    } else if t == "qwen2" {
        Some("Qwen2")
    } else if t == "flint" {
        Some("Flint")
    } else if t == "unlimited-ocr" {
        Some("Unlimited-OCR-2")
    } else if t == "ricursive" {
        Some("Ripple")
    } else if t != "qwen3_5" {
        None
    } else if dense {
        Some("Qwen3.8-27B")
    } else {
        Some("Qwen3.5-2B")
    }
}

/// Whether the legacy pocket controller is selected (upstream
/// `mem_ctrl.useLegacyPocket()` reads `TF_SLIDE_LEGACY`, default false).
fn legacy_pocket() -> bool {
    match std::env::var("TF_SLIDE_LEGACY") {
        Ok(v) => matches!(v.as_str(), "1" | "true" | "on"),
        Err(_) => false,
    }
}

/// Whether the run reaches the engine at all, or is refused for a flag no
/// Metal family takes before checkpoint or device work.
///
/// Upstream: `metal.zig:132  pub fn open` early checks, and `metal.zig:387`
/// `openFlashNext` (FSR).
#[must_use]
pub fn open_early_refusal(o: &Open<'_>) -> Option<String> {
    if let Some(why) = o.fsr_refusal("metal") {
        return Some(why);
    }
    let sense_nova = o.model_type == "sensenova_loop";
    if o.prompt_int8 || (o.rope_yarn.is_some() && !sense_nova) {
        return Some(if o.prompt_int8 {
            PROMPT_INT8_REFUSAL.into()
        } else {
            ROPE_YARN_REFUSAL.into()
        });
    }
    if o.model_type == "fish_omni" {
        return None; // Drama 3's speech engine
    }
    if o.cfg_enabled || o.cfg_batched {
        return Some(CFG_REFUSAL.into());
    }
    None
}

// -- disk_spill.zig / metal_spill.zig --

/// `--checkpoint-slots`: the prompt states the RAM store keeps at most beside
/// its disk store (None: the family's plan).
///
/// Upstream: `disk_spill.zig:7  pub fn slots`.
#[must_use]
pub fn spill_slots(o: &Open<'_>) -> Option<usize> {
    o.keep.map(|n| n.max(0) as usize)
}

/// `--checkpoint-slots` bounds what stays in RAM beside the disk store: without
/// one it is refused (`where_`: " on Macs").
///
/// Upstream: `disk_spill.zig:12  pub fn refusal` and `metal_spill.zig:12`.
#[must_use]
pub fn spill_refusal_where(o: &Open<'_>, where_: &str) -> Option<String> {
    if o.keep.is_some() && !o.learn_conversations {
        return Some(format!(
            "--checkpoint-slots sets how many prompt states stay in RAM beside the disk store{where_}: serve with --spill-gib N (or --learn-conversations), or without it"
        ));
    }
    None
}

/// [`spill_refusal_where`] with " on Macs".
#[must_use]
pub fn spill_refusal(o: &Open<'_>) -> Option<String> {
    spill_refusal_where(o, " on Macs")
}

/// Whether a disk store writes states behind (`--learn`, `--learn-conversations`),
/// not only those RAM evicts (`--spill-gib`).
///
/// Upstream: `metal_spill.zig:17  pub fn writesBehind`.
#[must_use]
pub fn writes_behind(o: &Open<'_>) -> bool {
    o.learn.is_some() && o.spill != Spill::Evicted
}

/// The flag a family without the disk store names in its refusal: `--spill-gib`
/// when that alone asked for the store.
///
/// Upstream: `disk_spill.zig:19  pub fn flag`.
#[must_use]
pub fn spill_flag(o: &Open<'_>) -> &'static str {
    if o.spill == Spill::Evicted {
        "--spill-gib"
    } else {
        "--learn-conversations"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn open<'a>(model_type: &'a str) -> Open<'a> {
        Open::new(Path::new("d"), model_type)
    }

    /// Upstream: `metal.zig` "--learn is refused for the 27B, the 2B and GLM-5.3 (EXLR8), and not for the families that keep prompt states on disk".
    #[test]
    fn learn_is_refused_for_the_27b_the_2b_and_glm53_exlr8_and_not_for_the_families_that_keep_prompt_states_on_disk() {
        let mut learn = open("qwen3_5");
        learn.learn = Some("/x");
        let flags = " without --learn, --learn-dir or --learn-gib";
        assert!(refusal_with(&learn, true, false).unwrap().ends_with(&format!(": serve Qwen3.8-27B{flags}")));
        let mut talks = learn.clone();
        talks.learn_conversations = true;
        assert!(refusal_with(&talks, true, false).is_none()); // the 27B keeps conversation states on disk
        assert!(refusal_with(&talks, false, false).unwrap().ends_with(": serve Qwen3.5-2B without it"));
        assert!(refusal_with(&learn, false, false).unwrap().ends_with(&format!(": serve Qwen3.5-2B{flags}")));
        let mut glm = open("glm_moe_dsa");
        glm.learn = Some("/x");
        assert!(refusal_with(&glm, false, false).unwrap().ends_with(&format!(": serve GLM-5.3 (EXLR8){flags}")));
        for t in ["qwen3_5", "glm_moe_dsa"] {
            let mut o = open(t);
            o.learn_gib = 8.0;
            o.learn_min_free_gib = 2.0;
            assert!(refusal_with(&o, true, false).is_none());
        }
        for t in ["nemotron_h", "qwen4_exp", "glm5_next"] {
            let mut o = open(t);
            o.learn = Some("/x");
            assert!(refusal_with(&o, false, false).is_none());
        }
    }

    /// Upstream: `metal.zig` "--spill-gib with --checkpoint-slots opens the four families with a disk store, and the others refuse it by name".
    #[test]
    fn spill_gib_with_checkpoint_slots_opens_the_four_families_with_a_disk_store_and_the_others_refuse_it_by_name() {
        let mut spilled = open("qwen3_5");
        spilled.learn = Some("/s");
        spilled.learn_conversations = true;
        spilled.spill = Spill::Evicted;
        spilled.keep = Some(2);
        assert!(refusal_with(&spilled, true, false).is_none());
        for t in ["nemotron_h", "qwen4_exp", "glm5_next"] {
            let mut o = open(t);
            o.learn = Some("/s");
            o.learn_conversations = true;
            o.spill = Spill::Evicted;
            o.keep = Some(2);
            assert!(refusal_with(&o, false, false).is_none());
        }
        assert_eq!(
            refusal_with(&spilled, false, false).unwrap(),
            "--spill-gib keeps conversation states on disk for Qwen3.8-27B, Nemotron, Flash Next and GLM-5.3-Flash: serve Qwen3.5-2B without it"
        );
        let mut keep = open("glm5_next");
        keep.keep = Some(2);
        assert!(refusal_with(&keep, false, false).unwrap().starts_with("--checkpoint-slots"));
    }

    /// Upstream: `metal.zig` "--speed-up is refused by Nemotron, Bolt, the 27B and the 2B before any load, and not by the two-Mac families".
    #[test]
    fn speed_up_is_refused_by_nemotron_bolt_the_27b_and_the_2b_before_any_load_and_not_by_the_two_mac_families() {
        let mut two = open("qwen3_5");
        two.speed_up = Some("pair.json");
        assert!(refusal_with(&two, true, false).unwrap().ends_with(" only: serve Qwen3.8-27B without it"));
        assert!(refusal_with(&two, false, false).unwrap().ends_with(" only: serve Qwen3.5-2B without it"));
        for (t, name) in [("nemotron_h", "Nemotron"), ("nemotron_h_puzzle", "Nemotron 3.5 Bolt")] {
            let mut o = open(t);
            o.speed_up = Some("pair.json");
            assert!(refusal_with(&o, false, false).unwrap().ends_with(&format!(" only: serve {name} without it")));
        }
        let mut moe = open("qwen3_5_moe");
        moe.speed_up = Some("pair.json");
        assert!(refusal_with(&moe, true, false).unwrap().ends_with(" only: serve Qwen3.5-MoE without it"));
        let mut moe_learn = open("qwen3_5_moe");
        moe_learn.learn = Some("/x");
        assert_eq!(
            refusal_with(&moe_learn, true, false).unwrap(),
            "--learn learns prompt prefixes for Nemotron, Flash Next and GLM-5.3-Flash only: serve Qwen3.5-MoE without --learn, --learn-dir or --learn-gib"
        );
        for t in ["qwen4_exp", "glm5_next", "glm_moe_dsa"] {
            let mut o = open(t);
            o.speed_up = Some("pair.json");
            assert!(refusal_with(&o, false, false).is_none());
        }
    }

    /// Upstream: `metal.zig` "--mtp-drafts is taken by the 27B and the 35B-A3B and refused by the other families".
    #[test]
    fn mtp_drafts_is_taken_by_the_27b_and_the_35b_a3b_and_refused_by_the_other_families() {
        for t in ["qwen3_5", "qwen3_5_moe"] {
            let mut o = open(t);
            o.mtp_drafts = Some(3);
            assert!(refusal_with(&o, true, false).is_none());
        }
        let mut other = open("nemotron_h");
        other.mtp_drafts = Some(3);
        assert!(refusal_with(&other, false, false).unwrap().starts_with("--mtp-drafts and --mtp-confidence draft with Qwen3.8-27B's"));
    }

    /// Upstream: `metal.zig` "--recall is refused by Flash Next before any load, and not by the lane engine's families".
    #[test]
    fn recall_is_refused_by_flash_next_before_any_load_and_not_by_the_lane_engines_families() {
        let mut flash_next = open("qwen4_exp");
        flash_next.recall = true;
        assert_eq!(refusal_with(&flash_next, false, false).unwrap(), RECALL_REFUSAL);
        for t in ["nemotron_h", "qwen3_5", "glm5_next", "glm_moe_dsa"] {
            let mut o = open(t);
            o.recall = true;
            assert!(refusal_with(&o, true, false).is_none());
        }
    }

    /// Upstream: `metal.zig` "--slide is accepted by Nemotron and Qwen3.5/Qwen3.8 and refused by unsupported families".
    #[test]
    fn slide_is_accepted_by_nemotron_and_qwen35_and_refused_by_unsupported_families() {
        for t in ["nemotron_h", "qwen3_5", "qwen3_5_moe"] {
            let mut o = open(t);
            o.slide = true;
            assert!(refusal_with(&o, true, false).is_none());
        }
        for t in ["glm_moe_dsa", "qwen4_exp", "glm5_next"] {
            let mut o = open(t);
            o.slide = true;
            assert_eq!(
                refusal_with(&o, true, false).unwrap(),
                format!("--slide: {t} checkpoints do not learn on Macs yet")
            );
        }
    }

    /// Upstream: `metal_test.zig` "prompt precision: Metal refuses int8 before any model or family-specific load".
    #[test]
    fn prompt_precision_metal_refuses_int8_before_any_model_or_family_specific_load() {
        for model in ["qwen3_5", "fish_omni", "nemotron_h", "gemma4", "unknown"] {
            let mut o = open(model);
            o.prompt_int8 = true;
            assert_eq!(open_early_refusal(&o).unwrap(), PROMPT_INT8_REFUSAL);
        }
    }

    /// Upstream: `metal_test.zig` "Metal capabilities: fish_omni retains FP8 and includes its native NVFP4 expert format".
    #[test]
    fn metal_capabilities_fish_omni_retains_fp8_and_includes_its_native_nvfp4_expert_format() {
        let fams = families();
        let fish = fams.iter().find(|f| f.0 == "fish_omni").expect("fish_omni");
        assert!(fish.1.contains(&"fp8-block128"));
        assert!(fish.1.contains(&"nvfp4"));
        assert_eq!(fams.len(), 30);
        assert!(fams.iter().any(|f| f.0 == "gemma4_unified" && f.1 == GEMMA4_WIDTHS.as_slice()));
        assert!(fams.iter().any(|f| f.0 == "qwen4_exp" && f.1 == FLASHNEXT_FORMATS.as_slice()));
        assert_eq!(AFFINE_WIDTHS.len(), 18);
        assert!(AFFINE_WIDTHS.contains(&"mlx-q4g64") && AFFINE_WIDTHS.contains(&"mlx-q8g128"));
    }

    /// Upstream: `disk_spill.zig` "--checkpoint-slots takes the disk store's company, and a refusal names the flag that asked".
    #[test]
    fn checkpoint_slots_takes_the_disk_stores_company_and_a_refusal_names_the_flag_that_asked() {
        let mut alone = open("nemotron_h");
        alone.keep = Some(2);
        assert_eq!(
            spill_refusal_where(&alone, " on Macs").unwrap(),
            "--checkpoint-slots sets how many prompt states stay in RAM beside the disk store on Macs: serve with --spill-gib N (or --learn-conversations), or without it"
        );
        assert!(spill_refusal_where(&alone, "").unwrap().starts_with(
            "--checkpoint-slots sets how many prompt states stay in RAM beside the disk store: serve"
        ));
        assert!(spill_refusal_where(&open("nemotron_h"), "").is_none());
        let mut spilled = open("nemotron_h");
        spilled.keep = Some(2);
        spilled.learn = Some("/s");
        spilled.learn_conversations = true;
        spilled.spill = Spill::Evicted;
        assert!(spill_refusal_where(&spilled, "").is_none());
        assert_eq!(spill_slots(&spilled), Some(2));
        assert_eq!(spill_slots(&open("nemotron_h")), None);
        assert_eq!(spill_flag(&spilled), "--spill-gib");
        for m in [Spill::Off, Spill::Finish] {
            let mut o = open("t");
            o.spill = m;
            assert_eq!(spill_flag(&o), "--learn-conversations");
        }
    }

    /// Upstream: `metal_spill.zig` "--spill-gib alone writes nothing behind, so Flash Next's shared sessions may open with it".
    #[test]
    fn spill_gib_alone_writes_nothing_behind_so_flash_nexts_shared_sessions_may_open_with_it() {
        assert!(!writes_behind(&open("qwen4_exp")));
        let mut evicted = open("qwen4_exp");
        evicted.learn = Some("/s");
        evicted.learn_conversations = true;
        evicted.spill = Spill::Evicted;
        assert!(!writes_behind(&evicted));
        let mut finish = evicted.clone();
        finish.spill = Spill::Finish;
        assert!(writes_behind(&finish));
        let mut learn = open("qwen4_exp");
        learn.learn = Some("/s");
        assert!(writes_behind(&learn));
    }

    /// Port-added: `--rope-yarn` and `--cfg-*` early refusals name their flags; the Drama 3 speech engine keeps its early path.
    #[test]
    fn port_added_early_refusals_name_rope_yarn_and_cfg_flags() {
        let mut yarn = open("qwen3_5");
        yarn.rope_yarn = Some(2.0);
        assert_eq!(open_early_refusal(&yarn).unwrap(), ROPE_YARN_REFUSAL);
        let mut sn = open("sensenova_loop");
        sn.rope_yarn = Some(2.0);
        assert!(open_early_refusal(&sn).is_none());
        let mut cfg = open("nemotron_h");
        cfg.cfg_enabled = true;
        assert_eq!(open_early_refusal(&cfg).unwrap(), CFG_REFUSAL);
        let mut batched = open("nemotron_h");
        batched.cfg_batched = true;
        assert_eq!(open_early_refusal(&batched).unwrap(), CFG_REFUSAL);
        let mut fish = open("fish_omni");
        fish.cfg_enabled = true;
        assert!(open_early_refusal(&fish).is_none());
    }
}
