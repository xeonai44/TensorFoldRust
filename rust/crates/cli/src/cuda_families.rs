//! The CUDA families: the registry the host opens from, and the capability entries each model_type lists.
//!
//! Port of `zig/src/native/cuda_families.zig` (163 lines): the registry's
//! static table (the family crates' declarations) in the same order, with
//! aliases, decision-only formats and the Ripple/Qwen4 format merges.

use tensorfold_engine::open::Family;

/// Fewer-imported placeholder for a family declaration in the registry.
///
/// Upstream: `cuda_families.zig:14  pub const registry`.
pub struct RegistryEntry {
    pub model_type: &'static str,
    pub formats: &'static [&'static str],
    pub decision_formats: &'static [&'static str],
    pub also_model_types: &'static [&'static str],
    pub default_context: i64,
}

impl RegistryEntry {
    const fn new(
        model_type: &'static str,
        formats: &'static [&'static str],
        decision_formats: &'static [&'static str],
        also_model_types: &'static [&'static str],
        default_context: i64,
    ) -> RegistryEntry {
        RegistryEntry {
            model_type,
            formats,
            decision_formats,
            also_model_types,
            default_context,
        }
    }
}

const NEMOTRON_FORMATS: &[&str] = &["mlx-q4g64", "modelopt-nvfp4", "modelopt-ggml"];
const GLM_FORMATS: &[&str] = &["modelopt-nvfp4", "modelopt-mixed", "exl3", "tfq3", "tfq5"];
const FPNX_FORMATS: &[&str] = &["mlx-q4g32", "modelopt-mixed", "tfq3"];
const QWEN35_FORMATS: &[&str] = &["mlx-q4g64", "exl3", "tfq3", "tfq5", "modelopt-mixed", "modelopt-nvfp4"];
const QWEN35_DECISION: &[&str] = &["bf16"];
const QWEN35_MOE_FORMATS: &[&str] = &["mlx-q4g64", "modelopt-mixed", "modelopt-nvfp4"];
const GEMMA_FORMATS: &[&str] = &["mlx-q2g64", "mlx-q3g64", "mlx-q4g64", "mlx-q5g64", "mlx-q6g64", "mlx-q8g64"];
const RICURSIVE_FORMATS: &[&str] = &["modelopt-nvfp4"];
const RICURSIVE_TP2_FORMATS: &[&str] = &["exl3"];
const RIPPLE_FORMATS: &[&str] = &["modelopt-nvfp4", "exl3"];
const QWEN4_FORMATS: &[&str] = &["mlx-q4g32", "modelopt-mixed", "tfq3", "exlr8"];
const QWEN4_HOST_FORMATS: &[&str] = &[
    "exlr8",
    "bf16",
    "mlx-q4g32",
    "mlx-q4g64",
    "mlx-q4g128",
    "mlx-q8g32",
    "mlx-q8g64",
    "mlx-q8g128",
    "modelopt-fp8",
    "modelopt-nvfp4",
];
const NO_FORMATS: &[&str] = &[];
const KOLIBRI_ALIASES: &[&str] = &["kolibri1_1"];

/// The CUDA family registry, in upstream's order (Ripple's tp2 first of its pair).
pub static REGISTRY: [RegistryEntry; 23] = [
    RegistryEntry::new("nemotron_h", NEMOTRON_FORMATS, NO_FORMATS, &["nemotron_h_omni", "nemo_speechlm"], 16384),
    RegistryEntry::new("nemotron_h_omni", NEMOTRON_FORMATS, NO_FORMATS, NO_FORMATS, 16384),
    RegistryEntry::new("nemo_speechlm", NEMOTRON_FORMATS, NO_FORMATS, NO_FORMATS, 16384),
    RegistryEntry::new("glm5_next", GLM_FORMATS, NO_FORMATS, NO_FORMATS, 8192),
    RegistryEntry::new("glm_moe_dsa", RICURSIVE_TP2_FORMATS, NO_FORMATS, NO_FORMATS, 8192),
    RegistryEntry::new("minimax_m3_vl", RICURSIVE_TP2_FORMATS, NO_FORMATS, NO_FORMATS, 32768),
    RegistryEntry::new("qwen3_5", QWEN35_FORMATS, QWEN35_DECISION, NO_FORMATS, 32768),
    RegistryEntry::new("qwen3_5_moe", QWEN35_MOE_FORMATS, NO_FORMATS, NO_FORMATS, 32768),
    RegistryEntry::new("sensenova_loop", &["bf16"], NO_FORMATS, NO_FORMATS, 32768),
    RegistryEntry::new("qwen4_exp", FPNX_FORMATS, NO_FORMATS, NO_FORMATS, 32768),
    RegistryEntry::new("kolibri1", &["fp8-block"], NO_FORMATS, KOLIBRI_ALIASES, 65536),
    RegistryEntry::new("gemma4_unified", GEMMA_FORMATS, NO_FORMATS, NO_FORMATS, 32768),
    RegistryEntry::new("gemma4", GEMMA_FORMATS, NO_FORMATS, NO_FORMATS, 32768),
    RegistryEntry::new("spark2_5", GEMMA_FORMATS, NO_FORMATS, NO_FORMATS, 32768),
    RegistryEntry::new("dory", &["modelopt-nvfp4"], NO_FORMATS, NO_FORMATS, 32768),
    RegistryEntry::new("dots_ocr", &["bf16"], NO_FORMATS, NO_FORMATS, 32768),
    RegistryEntry::new("muse_spark", &["exl3"], NO_FORMATS, NO_FORMATS, 131072),
    RegistryEntry::new("hy_v4_flash", &["fp8-block128"], NO_FORMATS, NO_FORMATS, 32768),
    RegistryEntry::new("ricursive", RICURSIVE_TP2_FORMATS, NO_FORMATS, NO_FORMATS, RICURSIVE_TP2_DEFAULT_CONTEXT),
    RegistryEntry::new("ricursive", RICURSIVE_FORMATS, NO_FORMATS, NO_FORMATS, RICURSIVE_NATIVE_DEFAULT_CONTEXT),
    RegistryEntry::new("lfm3", &["mlx-q4g64", "modelopt-nvfp4", "fp8-block128"], NO_FORMATS, NO_FORMATS, 32768),
    RegistryEntry::new("lfm2_moe", &["mlx-q4g64"], NO_FORMATS, NO_FORMATS, 32768),
    RegistryEntry::new("inkling2_loop", &["modelopt-mixed", "tfq3", "tfq5"], NO_FORMATS, NO_FORMATS, 1_048_576),
];

/// Upstream: `ricursive_cuda.native.default_context`.
pub const RICURSIVE_NATIVE_DEFAULT_CONTEXT: i64 = 32768;
/// Upstream: `ricursive_cuda.tp2.native.default_context`.
pub const RICURSIVE_TP2_DEFAULT_CONTEXT: i64 = 1048576;

/// Model types the CUDA opener also takes (`cuda_also_model_types`): listed after the families, with their formats.
pub fn aliases() -> usize {
    REGISTRY.iter().map(|e| e.also_model_types.len()).sum()
}

/// The number of family metadata entries (the registry minus Ripple's runtime variant).
pub const METADATA_COUNT: usize = REGISTRY.len() - 1;

/// The capability entries the host lists, in upstream's order.
///
/// Upstream: `cuda_families.zig:47  pub const families`.
#[must_use]
pub fn families() -> Vec<Family> {
    let mut out: Vec<Family> = Vec::with_capacity(METADATA_COUNT + 6 + aliases());
    for e in &REGISTRY {
        if e.model_type == "ricursive" && e.formats.as_ptr() == RICURSIVE_TP2_FORMATS.as_ptr() {
            continue;
        }
        let formats = if e.model_type == "ricursive" {
            RIPPLE_FORMATS
        } else if e.model_type == "qwen4_exp" {
            QWEN4_FORMATS
        } else {
            e.formats
        };
        out.push(Family {
            model_type: e.model_type,
            formats,
            raw_text: true,
            decision_formats: e.decision_formats,
        });
    }
    debug_assert_eq!(out.len(), METADATA_COUNT);
    out.push(Family::new("lfm2_vl", &["bf16"]));
    out.push(Family::new("fish_omni", &["fp8-block128"]));
    out.push(Family::new("qwen4", QWEN4_HOST_FORMATS));
    out.push(Family::new("qwen4_text", QWEN4_HOST_FORMATS));
    out.push(Family::new("qwen3", &["bf16"]));
    out.push(Family::new("zonos3", &["bf16"]));
    for e in &REGISTRY {
        for &alias in e.also_model_types {
            out.push(Family {
                model_type: alias,
                formats: e.formats,
                raw_text: true,
                decision_formats: e.decision_formats,
            });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `cuda_families.zig` "every registered family and d1's decision engine are listed for capabilities".
    #[test]
    fn every_registered_family_and_d1s_decision_engine_are_listed_for_capabilities() {
        let families = families();
        assert_eq!(families.len(), METADATA_COUNT + 6 + aliases());
        assert_eq!(families[0].model_type, "nemotron_h");
        assert_eq!(families[METADATA_COUNT - 2].model_type, "lfm2_moe");
        assert_eq!(families[METADATA_COUNT - 1].model_type, "inkling2_loop");
        assert_eq!(families[METADATA_COUNT].model_type, "lfm2_vl");
        assert_eq!(families[METADATA_COUNT + 2].model_type, "qwen4");
        assert_eq!(families[METADATA_COUNT + 3].model_type, "qwen4_text");
        assert_eq!(families[METADATA_COUNT + 4].model_type, "qwen3");
        assert_eq!(families[METADATA_COUNT + 5].model_type, "zonos3");
    }

    /// Upstream: `cuda_families.zig` "CUDA aliases: each is listed for capabilities, model info and benchmarks, with its family's formats".
    #[test]
    fn cuda_aliases_each_is_listed_for_capabilities_model_info_and_benchmarks_with_its_familys_formats() {
        let families = families();
        let mut seen = 0usize;
        for e in &REGISTRY {
            for &alias in e.also_model_types {
                let f = families
                    .iter()
                    .find(|f| f.model_type == alias)
                    .expect("alias not listed");
                assert_eq!(f.formats.as_ptr(), e.formats.as_ptr());
                seen += 1;
            }
        }
        assert!(seen >= 1);
        assert!(families.iter().any(|f| f.model_type == "kolibri1_1"));
    }

    /// Upstream: `cuda_families.zig` "dots.mocr serves its publisher's BF16 weights on CUDA through the dense engine".
    #[test]
    fn dots_mocr_serves_its_publishers_bf16_weights_on_cuda_through_the_dense_engine() {
        let f = families().into_iter().find(|f| f.model_type == "dots_ocr").expect("no dots family");
        assert_eq!(f.formats.len(), 1);
        assert_eq!(f.formats[0], "bf16");
    }

    /// Upstream: `cuda_families.zig` "GLM capabilities: CUDA offers the EXL3 format its loader accepts".
    #[test]
    fn glm_capabilities_cuda_offers_the_exl3_format_its_loader_accepts() {
        let config_json = r#"{"quantization_config":{"quant_method":"exl3","bits":4,"codebook":"mcg"}}"#;
        assert!(tensorfold_glm::cuda_exl3::is_exl3(config_json));
        let mut why = tensorfold_core::modelopt::Why::default();
        tensorfold_glm::cuda_exl3::admit(config_json, &mut why).expect("admitted");
        let families = families();
        let glm = families.iter().find(|f| f.model_type == "glm5_next").expect("no glm");
        assert!(glm.formats.contains(&"exl3"));
    }

    /// Upstream: `cuda_families.zig` "capability audit: CUDA Qwen3.5 lists BF16 under decisions only, the MoE entry and the others none".
    #[test]
    fn capability_audit_cuda_qwen35_lists_bf16_under_decisions_only_the_moe_entry_and_the_others_none() {
        for f in families() {
            if f.formats.contains(&"bf16") {
                assert!(!f.model_type.starts_with("qwen3_5"));
            }
            if f.model_type == "qwen3_5" {
                assert_eq!(f.decision_formats, &["bf16"]);
            } else {
                assert!(f.decision_formats.is_empty());
            }
        }
    }

    /// Upstream: `cuda_families.zig` "capability audit: dense Qwen3.5 lists the ModelOpt formats its loader reads".
    #[test]
    fn capability_audit_dense_qwen35_lists_the_modelopt_formats_its_loader_reads() {
        let families = families();
        let f = families.iter().find(|f| f.model_type == "qwen3_5").expect("no qwen35");
        assert!(f.formats.contains(&"modelopt-nvfp4"));
        assert!(f.formats.contains(&"modelopt-mixed"));
    }

    /// Upstream: `cuda_families.zig` "CUDA aliases: Ripple metadata lists both rank formats once".
    #[test]
    fn cuda_aliases_ripple_metadata_lists_both_rank_formats_once() {
        let families = families();
        let mut count = 0usize;
        let mut nvfp4 = false;
        let mut exl3 = false;
        for f in &families {
            if f.model_type == "ricursive" {
                count += 1;
                nvfp4 |= f.formats.contains(&"modelopt-nvfp4");
                exl3 |= f.formats.contains(&"exl3");
            }
        }
        assert_eq!(count, 1);
        assert!(nvfp4 && exl3);
        assert_eq!(RICURSIVE_NATIVE_DEFAULT_CONTEXT, 32768);
        assert_eq!(RICURSIVE_TP2_DEFAULT_CONTEXT, 1048576);
    }

    /// Upstream: `cuda_families.zig` "CUDA aliases: Qwen4 EXLR8 format joins the native release owner and retains existing formats".
    #[test]
    fn cuda_aliases_qwen4_exlr8_format_joins_the_native_release_owner_and_retains_existing_formats() {
        let families = families();
        let f = families.iter().find(|f| f.model_type == "qwen4_exp").expect("missing qwen4");
        assert_eq!(&f.formats[..FPNX_FORMATS.len()], FPNX_FORMATS);
        assert_eq!(f.formats[f.formats.len() - 1], "exlr8");
    }
}
