//! A plain BF16 Qwen3.5 config (no quantization at all, as Clef-Flash ships)
//! parses with every module bf16, dense only.
//!
//! Port of `zig/src/families/qwen3_5/cuda_bf16_admission_test.zig` (51
//! lines): all three inline walks are mirrored. Labelled adaptation: an owned
//! `String` replaces the arena-allocated config text.

use tensorfold_qwen35::Error;
use tensorfold_qwen35::cuda_geometry::parse;
use tensorfold_qwen35::cuda_sm110::{Kind, Slot};

const TEXT: &str = r#" "text_config":{"model_type":"qwen3_5_text","attention_bias":false,"attn_output_gate":true,"hidden_act":"silu",
 "head_dim":256,"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,
 "hidden_size":4096,"intermediate_size":12288,"num_hidden_layers":4,"vocab_size":248320,
 "linear_num_key_heads":16,"linear_num_value_heads":32,"num_attention_heads":16,"num_key_value_heads":4,
 "rms_norm_eps":1e-06,"max_position_embeddings":262144,
 "layer_types":["linear_attention","linear_attention","linear_attention","full_attention"],
 "rope_parameters":{"mrope_interleaved":true,"mrope_section":[11,11,10],"rope_type":"default",
 "rope_theta":10000000,"partial_rotary_factor":0.25}TAIL}
"#;

fn config(extra: &str, tied: bool, tail: &str) -> String {
    let t = TEXT.replace("TAIL", tail);
    format!("{{\"model_type\":\"qwen3_5\",{extra}\"tie_word_embeddings\":{tied},{t}}}")
}

/// Mirrors `cuda_bf16_admission_test.zig:22  test "a plain BF16 config parses
/// as bf16 with every used module and the head bf16"`.
#[test]
fn plain_bf16_config_parses_every_used_module_and_head_bf16() {
    let c = config("", false, "");
    let g = parse(c.as_bytes()).unwrap();
    assert!(g.bf16 && !g.exl3 && g.kinds.modelopt && !g.kinds.ct);
    assert_eq!(Kind::Bf16, g.kinds.head);
    assert_eq!(16, g.bits.embed);
    for i in 0..g.layers {
        let linear = g.linear[i];
        for slot in [Slot::Gate, Slot::Up, Slot::Down] {
            assert_eq!(Kind::Bf16, g.kinds.of(i, slot));
        }
        for slot in [Slot::Qkv, Slot::Z, Slot::A, Slot::B, Slot::Out] {
            assert_eq!(
                if linear { Kind::Bf16 } else { Kind::Affine },
                g.kinds.of(i, slot)
            );
        }
        for slot in [Slot::Q, Slot::K, Slot::V, Slot::O] {
            assert_eq!(
                if linear { Kind::Affine } else { Kind::Bf16 },
                g.kinds.of(i, slot)
            );
        }
    }
}

/// Mirrors `cuda_bf16_admission_test.zig:39  test "a tied plain BF16 config
/// (LightOnOCR-3 0.8B/4B) parses with its head bf16, packed from the
/// embedding"`.
#[test]
fn tied_plain_bf16_config_parses_head_bf16_packed_from_embedding() {
    let c = config("", true, "");
    let g = parse(c.as_bytes()).unwrap();
    assert!(g.bf16 && g.tied && g.kinds.modelopt);
    assert_eq!(Kind::Bf16, g.kinds.head);
}

/// Mirrors `cuda_bf16_admission_test.zig:47  test "a plain BF16 config is
/// refused with a learned pocket (a MoE one: cuda_exl3_admission_test)"`.
#[test]
fn plain_bf16_config_with_learned_pocket_is_refused() {
    let pocket = config("", false, ",\"tensorfold_learned_neurons\":64");
    assert!(matches!(
        parse(pocket.as_bytes()),
        Err(Error::UnsupportedLearningFormat)
    ));
}
