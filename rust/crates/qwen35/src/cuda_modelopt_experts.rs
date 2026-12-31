//! A ModelOpt Qwen3.5 MoE checkpoint's NVFP4 experts on Nvfp4Experts: gate-up
//! and down tables, the shared expert last.
//!
//! Port of the bounded host sizing math of
//! `zig/src/families/qwen3_5/cuda_modelopt_experts.zig` (91 lines): the
//! inline walk at `:77` is mirrored exactly (Qwen3.6-35B-A3B's NVFP4 layer
//! 455,810,560 device bytes and 151,584,768-byte stage). The host loader
//! part is ported: `expert` reads one NVFP4 projection through the core
//! `modelopt_part::read` with Qwen's finite positive global-scale refusal,
//! and the parts table/module naming and stage fit check mirror `routed`'s
//! host loop. The device `routed` body (arena uploads, `pack.fp4Experts`,
//! staging uploads and stream synchronize) stays with the unported CUDA
//! ModelOpt loader.
//!
//! Labelled adaptation: the device `X.bytes(n, k, width, parts)` table byte
//! helper is the ported [`nvfp4_experts_bytes`] formula (`tables + router`
//! terms) matching `cuda.experts.Nvfp4Experts.bytes`.

use tensorfold_core::checkpoint::Checkpoint;
use tensorfold_core::modelopt_part::{self, Act, Kind as PartKind, Want};

use crate::cuda_sm110::Geometry;
use crate::loop_weights::aligned;

/// The NVFP4 expert table's packed byte formula for `experts` rows of
/// `n x k` with `parts` half/two part width, as `cuda.experts.Nvfp4Experts.bytes`
/// sizes one projection table (codes `n*k/2` plus scales `n*k/16` per expert,
/// rounded to the engine's 256-byte arena alignment).
#[must_use]
pub fn nvfp4_experts_bytes(experts: usize, n: usize, k: usize, parts: usize) -> usize {
    // `cuda/experts.zig:358 cols = 32`, `:359 words = 144`, `:481 bytes`:
    // [E][n/32][k/32][parts][144] int32 (128 code words then 16 e4m3 scales).
    const COLS: usize = 32;
    const WORDS: usize = 144;
    experts * (n / COLS) * (k / 32) * parts * WORDS * 4
}

/// One projection of every expert as stored (upstream `Part` in
/// `cuda_modelopt_experts.zig:26`): its module tail, its table part count and
/// its position in the gate-up pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PartSpec {
    pub name: &'static str,
    pub parts: usize,
    pub m: usize,
}

/// The three expert projections in upstream order.
/// Upstream: `cuda_modelopt_experts.zig:59  const parts`.
pub const PARTS: [PartSpec; 3] = [
    PartSpec {
        name: "gate_proj",
        parts: 2,
        m: 0,
    },
    PartSpec {
        name: "up_proj",
        parts: 2,
        m: 1,
    },
    PartSpec {
        name: "down_proj",
        parts: 1,
        m: 0,
    },
];

/// The checkpoint module name of expert `x` (the shared expert last) under
/// layer prefix `p` (`cuda_modelopt_experts.zig:63-64`).
#[must_use]
pub fn expert_module(prefix: &str, x: usize, experts: usize, projection: &str) -> String {
    if x < experts {
        format!("{prefix}mlp.experts.{x}.{projection}")
    } else {
        format!("{prefix}mlp.shared_expert.{projection}")
    }
}

/// Whether the stage buffer holds one projection of all `experts + 1`
/// experts (`cuda_modelopt_experts.zig:61-62`): `e1 * (n*k/2 + n*k/16)`.
#[must_use]
pub fn stage_fits(experts: usize, n: usize, k: usize, stage_len: usize) -> bool {
    let e1 = experts + 1;
    e1.saturating_mul(n.saturating_mul(k) / 2 + n.saturating_mul(k) / 16) <= stage_len
}

/// One expert projection's NVFP4 part `[n, k]`; a non-positive or non-finite
/// global scale is Qwen's own `UnsupportedQwenQuantization`.
///
/// Upstream: `cuda_modelopt_experts.zig:37  pub fn expert`.
///
/// # Errors
/// [`ExpertError::Part`] from the core ModelOpt reader (missing/unexpected
/// tensors), or [`ExpertError::UnsupportedQwenQuantization`] for the scale
/// refusal.
pub fn expert<'a>(
    ck: &'a Checkpoint,
    module: &str,
    n: usize,
    k: usize,
) -> Result<modelopt_part::Part<'a>, ExpertError> {
    let want = Want {
        kind: Some(PartKind::Nvfp4),
        n: Some(n),
        k: Some(k),
        act: Act::Skip,
        ..Want::default()
    };
    let w = modelopt_part::read(ck, module, want)?;
    if !scale_accepted(w.scale) {
        return Err(ExpertError::UnsupportedQwenQuantization);
    }
    Ok(w)
}

/// Why a ModelOpt expert read refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertError {
    Part(modelopt_part::Error),
    UnsupportedQwenQuantization,
}

impl std::fmt::Display for ExpertError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ExpertError::Part(e) => e.fmt(f),
            ExpertError::UnsupportedQwenQuantization => f.write_str("UnsupportedQwenQuantization"),
        }
    }
}

impl std::error::Error for ExpertError {}

impl From<modelopt_part::Error> for ExpertError {
    fn from(e: modelopt_part::Error) -> Self {
        ExpertError::Part(e)
    }
}

/// A layer's device bytes: the gate-up and down tables, their global scales
/// and the router's bf16 rows.
///
/// Upstream: `cuda_modelopt_experts.zig:16  pub fn routedBytes`.
#[must_use]
pub fn routed_bytes(g: &Geometry) -> usize {
    let e1 = g.experts + 1;
    let tables = aligned(nvfp4_experts_bytes(e1, g.intermediate, g.hidden, 2))
        + aligned(nvfp4_experts_bytes(e1, g.hidden, g.intermediate, 1));
    tables + aligned(e1 * 2 * 4) + aligned(e1 * 4) + aligned(e1 * g.hidden * 2)
}

/// One projection of every expert as stored, codes then block scales: the
/// stage its table packs from.
///
/// Upstream: `cuda_modelopt_experts.zig:22  pub fn stageBytes`.
#[must_use]
pub fn stage_bytes(g: &Geometry) -> usize {
    let e1 = g.experts + 1;
    e1 * g.intermediate * g.hidden / 2 + e1 * g.intermediate * g.hidden / 16
}

/// Whether a ModelOpt part's global scale is usable (upstream `expert`'s
/// `!isFinite(scale) or scale <= 0` refusal).
#[must_use]
pub fn scale_accepted(scale: f32) -> bool {
    scale.is_finite() && scale > 0.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn qwen36_35b_a3b() -> Geometry {
        let mut g = Geometry {
            hidden: 2048,
            intermediate: 512,
            layers: 40,
            vocab: 248320,
            k_heads: 16,
            v_heads: 32,
            q_heads: 16,
            kv_heads: 2,
            eps: 1e-6,
            tied: false,
            context: 4096,
            linear: [false; 128],
            ..Geometry::default()
        };
        g.experts = 256;
        g.top_k = 8;
        g
    }

    /// Mirrors `cuda_modelopt_experts.zig:77  test "Qwen3.6-35B-A3B's NVFP4
    /// layer: 455,810,560 device bytes, a 151,584,768-byte stage"`.
    #[test]
    fn qwen3_6_35b_a3b_nvfp4_layer_device_and_stage_bytes() {
        let g = qwen36_35b_a3b();
        assert_eq!(routed_bytes(&g), 455_810_560);
        assert_eq!(stage_bytes(&g), 151_584_768);
    }

    /// Port-added: the per-expert table formula and scale guard.
    #[test]
    fn nvfp4_table_formula_and_scale_guard() {
        assert_eq!(nvfp4_experts_bytes(1, 32, 32, 1), 576);
        assert_eq!(nvfp4_experts_bytes(2, 64, 32, 2), 4608);
        assert_eq!(nvfp4_experts_bytes(3, 64, 64, 1), 6912);
        // non-multiple widths truncate like upstream integer division
        assert_eq!(nvfp4_experts_bytes(1, 63, 63, 1), 576);
        assert_eq!(nvfp4_experts_bytes(3, 8, 8, 1), 0);
        assert!(scale_accepted(1.0));
        assert!(scale_accepted(f32::MIN_POSITIVE));
        assert!(!scale_accepted(0.0));
        assert!(!scale_accepted(-1.0));
        assert!(!scale_accepted(f32::NAN));
        assert!(!scale_accepted(f32::INFINITY));
    }

    fn moe_text_config() -> &'static str {
        r#""text_config":{"model_type":"qwen3_5_moe_text","attention_bias":false,"attn_output_gate":true,"hidden_act":"silu",
"head_dim":256,"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,
"hidden_size":2048,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,"num_experts":256,
"num_experts_per_tok":8,"num_hidden_layers":4,"vocab_size":248320,"linear_num_key_heads":16,
"linear_num_value_heads":32,"num_attention_heads":16,"num_key_value_heads":2,"rms_norm_eps":1e-06,
"max_position_embeddings":262144,"tie_word_embeddings":false,
"layer_types":["linear_attention","linear_attention","linear_attention","full_attention"],
"rope_parameters":{"rope_type":"default","rope_theta":10000000,"partial_rotary_factor":0.25}}}"#
    }

    /// Upstream `cuda_modelopt_moe_test.zig:14 mixed` then `:30`.
    fn mixed(extra: &str) -> String {
        let mut q = String::from(
            r#"{"model_type":"qwen3_5_moe","tie_word_embeddings":false,"quantization_config":{"quant_method":"modelopt","quant_algo":"MIXED_PRECISION","quantized_layers":{"lm_head":{"quant_algo":"W4A16_NVFP4","group_size":16}"#,
        );
        let w16 = r#"{"quant_algo":"W4A16_NVFP4","group_size":16}"#;
        for i in 0..4 {
            let mixer: &[&str] = if i < 3 {
                &[
                    "linear_attn.in_proj_qkv",
                    "linear_attn.in_proj_z",
                    "linear_attn.out_proj",
                ]
            } else {
                &[
                    "self_attn.q_proj",
                    "self_attn.k_proj",
                    "self_attn.v_proj",
                    "self_attn.o_proj",
                ]
            };
            for m in mixer {
                q.push_str(&format!(
                    ",\"model.language_model.layers.{i}.{m}\":{{\"quant_algo\":\"FP8\"}}"
                ));
            }
            q.push_str(&format!(
                ",\"model.language_model.layers.{i}.mlp.experts\":{w16}"
            ));
            for p in ["gate_proj", "up_proj", "down_proj"] {
                q.push_str(&format!(
                    ",\"model.language_model.layers.{i}.mlp.shared_expert.{p}\":{w16}"
                ));
            }
        }
        q.push_str(extra);
        q.push_str("},\"ignore\":[\"mtp.layers.0*\",\"mtp*\"]},");
        q.push_str(moe_text_config());
        q
    }

    fn refused(text: &str) {
        assert_eq!(
            crate::cuda_geometry::parse(text.as_bytes()).map(|_| ()),
            Err(crate::Error::UnsupportedQwenQuantization),
            "{text}"
        );
    }

    /// Mirrors `cuda_modelopt_moe_test.zig:54  test "nvidia/Qwen3.6-35B-A3B-NVFP4's recipes: W4A16 experts and shared expert, FP8 mixers, bf16 a, b and router"`.
    /// Labelled adaptation: the two CUDA weight-total/stage assertions
    /// (`cuda_weights.zig` `total`/`stageBytes` are not ported) are omitted;
    /// the geometry, kinds, embed width and explicit stage bytes are checked.
    #[test]
    fn nvidia_qwen3_6_35b_a3b_nvfp4_recipes() {
        let text = mixed("");
        let g = crate::cuda_geometry::parse(text.as_bytes()).unwrap();
        assert!(g.kinds.modelopt && g.moe());
        assert_eq!(g.kinds.experts, crate::cuda_sm110::Kind::Nvfp4W16);
        assert_eq!(g.kinds.head, crate::cuda_sm110::Kind::Nvfp4W16);
        assert_eq!(
            g.kinds.of(0, crate::cuda_sm110::Slot::Qkv),
            crate::cuda_sm110::Kind::Fp8
        );
        assert_eq!(
            g.kinds.of(0, crate::cuda_sm110::Slot::A),
            crate::cuda_sm110::Kind::Bf16
        );
        assert_eq!(
            g.kinds.of(3, crate::cuda_sm110::Slot::O),
            crate::cuda_sm110::Kind::Fp8
        );
        // a MoE layer has no dense MLP
        assert_eq!(
            g.kinds.of(0, crate::cuda_sm110::Slot::Gate),
            crate::cuda_sm110::Kind::Affine
        );
        assert_eq!(g.bits.embed, 16);
        assert_eq!(stage_bytes(&g), 151_584_768);
        assert!(stage_fits(
            g.experts,
            g.intermediate,
            g.hidden,
            stage_bytes(&g)
        ));
    }

    /// Mirrors `cuda_modelopt_moe_test.zig:72  test "an expert projection in another recipe, a quantized router or a mixed expert recipe is refused"`.
    #[test]
    fn expert_projection_other_recipe_quantized_router_or_mixed_expert_is_refused() {
        for extra in [
            ",\"model.language_model.layers.2.mlp.experts.7.gate_proj\":{\"quant_algo\":\"FP8\"}",
            ",\"model.language_model.layers.0.mlp.gate\":{\"quant_algo\":\"FP8\"}",
            ",\"model.language_model.layers.3.mlp.shared_expert_gate\":{\"quant_algo\":\"W4A16_NVFP4\",\"group_size\":16}",
        ] {
            refused(&mixed(extra));
        }
        let base = mixed("");
        let w16 = "{\"quant_algo\":\"W4A16_NVFP4\",\"group_size\":16}";
        for (from, to) in [
            (
                format!("layers.1.mlp.shared_expert.up_proj\":{w16}"),
                "layers.1.mlp.shared_expert.up_proj\":{\"quant_algo\":\"FP8\"}".to_owned(),
            ),
            (
                format!("layers.1.mlp.experts\":{w16}"),
                "layers.1.mlp.experts\":{\"quant_algo\":\"NVFP4\",\"group_size\":16}".to_owned(),
            ),
        ] {
            let text = base.replace(&from, &to);
            assert_ne!(text, base);
            refused(&text);
        }
    }

    /// Mirrors `cuda_modelopt_moe_test.zig:93  test "a compressed-tensors MoE export is refused by its format"`.
    #[test]
    fn compressed_tensors_moe_export_is_refused() {
        let text = format!(
            "{{\"model_type\":\"qwen3_5_moe\",\"tie_word_embeddings\":false,\"quantization_config\":{{\"quant_method\":\"compressed-tensors\"}},{}",
            moe_text_config()
        );
        refused(&text);
    }

    fn single(ignore: &str) -> String {
        format!(
            "{{\"model_type\":\"qwen3_5_moe\",\"tie_word_embeddings\":false,\"quantization_config\":{{\"quant_method\":\"modelopt\",\"quant_algo\":\"NVFP4\",\"config_groups\":{{\"group_0\":{{\"weights\":{{\"num_bits\":4,\"type\":\"float\",\"group_size\":16}},\"targets\":[\"Linear\"]}}}},\"ignore\":[{ignore}]}},{}",
            moe_text_config()
        )
    }

    /// Mirrors `cuda_modelopt_moe_test.zig:111  test "a single-format NVFP4 MoE: experts NVFP4 unless ignored, the router ignored"`.
    #[test]
    fn single_format_nvfp4_moe_experts_router_rules() {
        let ok = single(
            "\"lm_head\",\"model.language_model.embed_tokens\",\"model.language_model.layers.0.mlp.gate\",\"model.language_model.layers.0.mlp.shared_expert_gate\",\"model.language_model.layers.1.mlp.gate\",\"model.language_model.layers.1.mlp.shared_expert_gate\",\"model.language_model.layers.2.mlp.gate\",\"model.language_model.layers.2.mlp.shared_expert_gate\",\"model.language_model.layers.3.mlp.gate\",\"model.language_model.layers.3.mlp.shared_expert_gate\"",
        );
        let g = crate::cuda_geometry::parse(ok.as_bytes()).unwrap();
        assert_eq!(g.kinds.experts, crate::cuda_sm110::Kind::Nvfp4);
        assert_eq!(g.kinds.head, crate::cuda_sm110::Kind::Bf16);
        refused(&single("\"lm_head\",\"model.language_model.embed_tokens\""));
        let at = ok.find("\"lm_head\"").unwrap();
        let ignored_expert = format!(
            "{}\"model.language_model.layers.2.mlp.experts.9*\",{}",
            &ok[..at],
            &ok[at..]
        );
        refused(&ignored_expert);
    }

    /// Mirrors `cuda_modelopt_moe_test.zig:126  test "Qwen ModelOpt experts: a zero, negative or NaN weight_scale_2 keeps Qwen's own UnsupportedQwenQuantization"`.
    /// Labelled adaptation: test-local synthetic safetensors via core's
    /// `checkpoint_fixture` and `Checkpoint::open` instead of Zig's tmpDir
    /// writer/cache path.
    #[test]
    fn modelopt_expert_positive_scale_guard() {
        use tensorfold_core::checkpoint_fixture::{self, Entry as FixtureEntry};
        let codes = [0x21u8; 8 * 32];
        let blocks = [0x38u8; 8 * 4];
        let dir =
            std::env::temp_dir().join(format!("tf-qwen35-modelopt-experts-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for v in [0.0f32, -0.5, f32::NAN, 0.25] {
            let scale = v.to_le_bytes();
            let entries = [
                FixtureEntry {
                    name: "e.weight",
                    dtype: "U8",
                    shape: &[8, 32],
                    bytes: &codes,
                },
                FixtureEntry {
                    name: "e.weight_scale",
                    dtype: "F8_E4M3",
                    shape: &[8, 4],
                    bytes: &blocks,
                },
                FixtureEntry {
                    name: "e.weight_scale_2",
                    dtype: "F32",
                    shape: &[],
                    bytes: &scale,
                },
            ];
            let path = dir.join("model.safetensors");
            checkpoint_fixture::write(&path, &entries).unwrap();
            let ck = Checkpoint::open(&dir).unwrap();
            if v > 0.0 {
                assert_eq!(expert(&ck, "e", 8, 64).unwrap().scale, v);
            } else {
                assert_eq!(
                    expert(&ck, "e", 8, 64).err(),
                    Some(ExpertError::UnsupportedQwenQuantization)
                );
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Port-added: the loader's module naming, parts table and stage fit.
    #[test]
    fn loader_module_names_parts_and_stage_fit() {
        assert_eq!(
            expert_module("model.language_model.layers.0.", 7, 256, "gate_proj"),
            "model.language_model.layers.0.mlp.experts.7.gate_proj"
        );
        assert_eq!(
            expert_module("p", 256, 256, "down_proj"),
            "pmlp.shared_expert.down_proj"
        );
        assert_eq!(PARTS[0].parts, 2);
        assert_eq!(PARTS[1].m, 1);
        assert_eq!(PARTS[2].parts, 1);
        assert!(stage_fits(256, 512, 2048, 151_584_768));
        assert!(!stage_fits(256, 512, 2048, 151_584_767));
    }
}
