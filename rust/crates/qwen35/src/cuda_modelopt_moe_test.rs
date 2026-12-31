//! A ModelOpt Qwen3.5 MoE config's admission: every expert projection by its
//! effective recipe, the router bf16. Mirrors the host walks of
//! `zig/src/families/qwen3_5/cuda_modelopt_moe_test.zig`.

use crate::cuda_geometry as geometry;
use crate::cuda_modelopt_experts as experts;
use crate::cuda_sm110::{Kind, Slot};
use crate::cuda_weights;

const TEXT_CONFIG: &str = r#" "text_config":{"model_type":"qwen3_5_moe_text","attention_bias":false,"attn_output_gate":true,"hidden_act":"silu",
 "head_dim":256,"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,
 "hidden_size":2048,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,"num_experts":256,
 "num_experts_per_tok":8,"num_hidden_layers":4,"vocab_size":248320,"linear_num_key_heads":16,
 "linear_num_value_heads":32,"num_attention_heads":16,"num_key_value_heads":2,"rms_norm_eps":1e-06,
 "max_position_embeddings":262144,"tie_word_embeddings":false,
 "layer_types":["linear_attention","linear_attention","linear_attention","full_attention"],
 "rope_parameters":{"rope_type":"default","rope_theta":10000000,"partial_rotary_factor":0.25}}}"#;

/// nvidia/Qwen3.6-35B-A3B-NVFP4's recipes over four layers, `extra` entries
/// appended to quantized_layers.
fn mixed(extra: &str) -> String {
    let mut q = String::from(
        "{\"model_type\":\"qwen3_5_moe\",\"tie_word_embeddings\":false,\"quantization_config\":{\"quant_method\":\"modelopt\",\"quant_algo\":\"MIXED_PRECISION\",\"quantized_layers\":{",
    );
    q.push_str("\"lm_head\":{\"quant_algo\":\"W4A16_NVFP4\",\"group_size\":16}");
    let w16 = "{\"quant_algo\":\"W4A16_NVFP4\",\"group_size\":16}";
    for i in 0..4 {
        let mixers: &[&str] = if i < 3 {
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
        for m in mixers {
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
    q.push_str(TEXT_CONFIG);
    q
}

fn refused(text: &str) {
    assert_eq!(
        geometry::parse(text.as_bytes()).map(|_| ()),
        Err(crate::Error::UnsupportedQwenQuantization)
    );
}

/// Mirrors `cuda_modelopt_moe_test.zig:48  test "nvidia/Qwen3.6-35B-A3B-NVFP4's recipes: W4A16 experts and shared expert, FP8 mixers, bf16 a, b and router"`.
#[test]
fn nvidia_qwen3_6_35b_a3b_nvfp4_recipes_admit_with_expected_kinds_and_totals() {
    let text = mixed("");
    let g = geometry::parse(text.as_bytes()).expect("parse");
    assert!(g.kinds.modelopt && g.moe());
    assert_eq!(Kind::Nvfp4W16, g.kinds.experts);
    assert_eq!(Kind::Nvfp4W16, g.kinds.head);
    assert_eq!(Kind::Fp8, g.kinds.of(0, Slot::Qkv));
    assert_eq!(Kind::Bf16, g.kinds.of(0, Slot::A));
    assert_eq!(Kind::Fp8, g.kinds.of(3, Slot::O));
    assert_eq!(Kind::Affine, g.kinds.of(0, Slot::Gate));
    assert_eq!(16u8, g.bits.embed);
    assert!(cuda_weights::total(&g) > g.layers * experts::routed_bytes(&g));
    assert!(cuda_weights::stage_bytes(&g) >= experts::stage_bytes(&g));
}

/// Mirrors `cuda_modelopt_moe_test.zig:60  test "an expert projection in another recipe, a quantized router or a mixed expert recipe is refused"`.
#[test]
fn expert_projection_other_recipe_quantized_router_or_mixed_expert_recipe_is_refused() {
    for extra in [
        ",\"model.language_model.layers.2.mlp.experts.7.gate_proj\":{\"quant_algo\":\"FP8\"}",
        ",\"model.language_model.layers.0.mlp.gate\":{\"quant_algo\":\"FP8\"}",
        ",\"model.language_model.layers.3.mlp.shared_expert_gate\":{\"quant_algo\":\"W4A16_NVFP4\",\"group_size\":16}",
    ] {
        refused(&mixed(extra));
    }
    let base = mixed("");
    let w16 = "{\"quant_algo\":\"W4A16_NVFP4\",\"group_size\":16}";
    let swaps = [
        (
            format!("layers.1.mlp.shared_expert.up_proj\":{w16}"),
            "layers.1.mlp.shared_expert.up_proj\":{\"quant_algo\":\"FP8\"}".to_string(),
        ),
        (
            format!("layers.1.mlp.experts\":{w16}"),
            "layers.1.mlp.experts\":{\"quant_algo\":\"NVFP4\",\"group_size\":16}".to_string(),
        ),
    ];
    for (from, to) in swaps {
        let text = base.replace(&from, &to);
        assert_ne!(text, base);
        refused(&text);
    }
}

/// Mirrors `cuda_modelopt_moe_test.zig:82  test "a compressed-tensors MoE export is refused by its format"`.
#[test]
fn compressed_tensors_moe_export_is_refused_by_its_format() {
    let text = format!(
        "{{\"model_type\":\"qwen3_5_moe\",\"tie_word_embeddings\":false,\"quantization_config\":{{\"quant_method\":\"compressed-tensors\"}},{TEXT_CONFIG}"
    );
    refused(&text);
}

/// A single-format NVFP4 config over four layers with the `ignore` list given.
fn single(ignore: &str) -> String {
    format!(
        "{{\"model_type\":\"qwen3_5_moe\",\"tie_word_embeddings\":false,\"quantization_config\":{{\"quant_method\":\"modelopt\",\"quant_algo\":\"NVFP4\",\"config_groups\":{{\"group_0\":{{\"weights\":{{\"num_bits\":4,\"type\":\"float\",\"group_size\":16}},\"targets\":[\"Linear\"]}}}},\"ignore\":[{ignore}]}},{TEXT_CONFIG}"
    )
}

/// Mirrors `cuda_modelopt_moe_test.zig:98  test "a single-format NVFP4 MoE: experts NVFP4 unless ignored, the router ignored"`.
#[test]
fn single_format_nvfp4_moe_experts_nvfp4_unless_ignored_router_ignored() {
    let ok = single(
        "\"lm_head\",\"model.language_model.embed_tokens\",\"model.language_model.layers.0.mlp.gate\",\"model.language_model.layers.0.mlp.shared_expert_gate\",\"model.language_model.layers.1.mlp.gate\",\"model.language_model.layers.1.mlp.shared_expert_gate\",\"model.language_model.layers.2.mlp.gate\",\"model.language_model.layers.2.mlp.shared_expert_gate\",\"model.language_model.layers.3.mlp.gate\",\"model.language_model.layers.3.mlp.shared_expert_gate\"",
    );
    let g = geometry::parse(ok.as_bytes()).expect("parse");
    assert_eq!(Kind::Nvfp4, g.kinds.experts);
    assert_eq!(Kind::Bf16, g.kinds.head);
    let unignored_router = single("\"lm_head\",\"model.language_model.embed_tokens\"");
    refused(&unignored_router);
    let at = ok.find("\"lm_head\"").expect("head");
    let ignored_expert = format!(
        "{}\"model.language_model.layers.2.mlp.experts.9*\",{}",
        &ok[..at],
        &ok[at..]
    );
    refused(&ignored_expert);
}
