//! Actual Qwen geometry admission must validate every routed quantization
//! override.
//!
//! Port of `zig/src/families/qwen3_5/cuda_quant_admission_test.zig` (49
//! lines): both inline walks are mirrored. Labelled adaptation: an owned
//! `String` replaces the arena-allocated config text.

use tensorfold_qwen35::Error;
use tensorfold_qwen35::cuda_geometry::parse;

const FIXTURE: &str = r#"{"model_type":"qwen3_5_moe","quantization":{"group_size":64,"bits":4,"mode":"affine"},"tie_word_embeddings":false,
 "text_config":{"model_type":"qwen3_5_moe_text","attention_bias":false,"attn_output_gate":true,"hidden_act":"silu",
 "head_dim":256,"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,
 "hidden_size":2048,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,"num_experts":256,
 "num_experts_per_tok":8,"num_hidden_layers":4,"vocab_size":248320,"linear_num_key_heads":16,
 "linear_num_value_heads":32,"num_attention_heads":16,"num_key_value_heads":2,"rms_norm_eps":1e-06,
 "max_position_embeddings":262144,
 "layer_types":["linear_attention","linear_attention","linear_attention","full_attention"],
 "rope_parameters":{"rope_type":"default","rope_theta":10000000,"partial_rotary_factor":0.25}}}"#;

fn config(mode: &str, replacement: Option<&str>) -> String {
    let mut q = String::from("\"quantization\":{\"group_size\":64,\"bits\":4,\"mode\":\"affine\"");
    for i in 0..4 {
        for (pi, name) in ["gate", "up", "down"].iter().enumerate() {
            let key = match (i, pi, replacement) {
                (3, 2, Some(key)) => key.to_string(),
                _ => format!("language_model.model.layers.{i}.mlp.switch_mlp.{name}_proj"),
            };
            q.push_str(&format!(
                ",\"{key}\":{{\"group_size\":64,\"bits\":3,\"mode\":\"{mode}\"}}"
            ));
        }
    }
    q.push('}');
    FIXTURE.replace(
        "\"quantization\":{\"group_size\":64,\"bits\":4,\"mode\":\"affine\"}",
        &q,
    )
}

/// Mirrors `cuda_quant_admission_test.zig:29  test "a routed override in
/// another mode is refused before loading"`.
#[test]
fn routed_override_in_another_mode_is_refused_before_loading() {
    let valid = config("affine", None);
    assert_eq!(3, parse(valid.as_bytes()).unwrap().expert_bits);
    let bad = config("symmetric", None);
    assert!(matches!(
        parse(bad.as_bytes()),
        Err(Error::UnsupportedQwenQuantization)
    ));
}

/// Mirrors `cuda_quant_admission_test.zig:37  test "a misspelt or
/// out-of-range routed key cannot stand in for an expected one"`.
#[test]
fn misspelt_or_out_of_range_routed_key_cannot_stand_in() {
    for key in [
        "language_model.model.layers.3.mlp.switch_mlp.typo_proj",
        "language_model.model.layers.4.mlp.switch_mlp.down_proj",
        "language_model.model.layers.03.mlp.switch_mlp.down_proj",
        "other.model.layers.3.mlp.switch_mlp.down_proj",
        "language_model.model.layers.-1.mlp.switch_mlp.down_proj",
    ] {
        let bad = config("affine", Some(key));
        assert!(
            matches!(
                parse(bad.as_bytes()),
                Err(Error::UnsupportedQwenQuantization)
            ),
            "{key}"
        );
    }
}
