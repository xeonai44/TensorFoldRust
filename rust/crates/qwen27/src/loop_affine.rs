//! MLX-affine SenseNova-Loop-9B weight loading: tensor lifecycle decisions.
//!
//! Port of the host-testable half of `zig/src/families/qwen27/loop_affine.zig`
//! (261 lines): `repackedAffine` and the tensor-lifecycle rules it combines.
//! The MLX-affine loader (`loadAffine`, `loadPhysicalLayer`, `loadEmbed`,
//! `loadWeights`) needs the Metal checkpoint stage, projections and lane
//! ordering and is a device tranche gap.

/// SenseNova-Loop checkpoint tensors omitted by TensorFold's loader (unused
/// gating logits).
///
/// Upstream: `sensenova_loop/config.zig:177  pub fn isSkippedTensor`.
#[must_use]
pub fn is_skipped_tensor(name: &str) -> bool {
    matches!(
        name,
        "model.language_model.loop_gate.logits"
            | "language_model.loop_gate.logits"
            | "loop_gate.logits"
    )
}

/// Modules the graph reads only through repacked copies: their tensors stay
/// in the files until load stages them.
///
/// Upstream: `qwen27/gpu_weights.zig:60  repacked_modules`.
const REPACKED_MODULES: [&str; 12] = [
    ".mlp.gate_proj",
    ".mlp.up_proj",
    ".mlp.down_proj",
    ".linear_attn.in_proj_qkv",
    ".linear_attn.in_proj_z",
    ".linear_attn.in_proj_b",
    ".linear_attn.in_proj_a",
    ".linear_attn.out_proj",
    ".self_attn.q_proj",
    ".self_attn.k_proj",
    ".self_attn.v_proj",
    ".self_attn.o_proj",
];

/// Whether `name` is a weight, scales or biases tensor of a repacked module
/// or the LM head.
///
/// Upstream: `qwen27/gpu_weights.zig:71  pub fn repacked`.
#[must_use]
pub fn weights_repacked(name: &str) -> bool {
    let Some(dot) = name.rfind('.') else {
        return false;
    };
    let leaf = &name[dot + 1..];
    if !matches!(leaf, "weight" | "scales" | "biases") {
        return false;
    }
    let module = &name[..dot];
    if module == "lm_head" || module.ends_with(".lm_head") {
        return true;
    }
    REPACKED_MODULES
        .iter()
        .any(|suffix| module.ends_with(suffix))
}

/// Whether a checkpoint tensor is repacked, dtype-rounded, or ignored during
/// SenseNova MLX-affine loading.
///
/// Upstream: `loop_affine.zig:16  pub fn repackedAffine`.
#[must_use]
pub fn repacked_affine(name: &str, rank: usize) -> bool {
    if is_skipped_tensor(name) {
        return true;
    }
    if weights_repacked(name) {
        return true;
    }
    let _ = rank;
    let Some(dot) = name.rfind('.') else {
        return false;
    };
    let leaf = &name[dot + 1..];
    leaf == "A_log" || leaf == "dt_bias"
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors loop_affine.zig:219: repackedAffine matches SenseNova
    /// MLX-affine tensor lifecycle.
    #[test]
    fn repacked_affine_matches_sensenova_mlx_affine_tensor_lifecycle() {
        assert!(repacked_affine(
            "model.language_model.layers.0.mlp.gate_proj.weight",
            2
        ));
        assert!(repacked_affine(
            "model.language_model.layers.3.self_attn.v_proj.scales",
            2
        ));
        assert!(repacked_affine(
            "model.language_model.layers.0.linear_attn.in_proj_qkv.biases",
            2
        ));
        assert!(repacked_affine("lm_head.weight", 2));
        assert!(repacked_affine(
            "model.language_model.layers.0.linear_attn.A_log",
            1
        ));
        assert!(repacked_affine(
            "model.language_model.layers.0.linear_attn.dt_bias",
            1
        ));
        assert!(repacked_affine(
            "model.language_model.loop_gate.logits",
            1
        ));
        assert!(!repacked_affine(
            "model.language_model.embed_tokens.weight",
            2
        ));
        assert!(!repacked_affine(
            "model.language_model.embed_tokens.scales",
            2
        ));
        assert!(!repacked_affine(
            "model.language_model.layers.4.mhc_attn.weight",
            2
        ));
        assert!(!repacked_affine(
            "model.language_model.layers.0.linear_attn.conv1d.weight",
            3
        ));
        assert!(!repacked_affine(
            "model.language_model.norm.weight",
            1
        ));
    }

    /// Mirrors loop_affine.zig:234: admit resolves and admits SenseNova-Loop
    /// MLX-affine g64 4/5/6/8-bit configs.
    #[test]
    fn admit_resolves_and_admits_sensenova_loop_mlx_affine_g64_widths() {
        let lt = "\"linear_attention\",\"linear_attention\",\"linear_attention\",\"full_attention\",";
        let lt_last = "\"linear_attention\",\"linear_attention\",\"linear_attention\",\"full_attention\"";
        for bits in [4u8, 5, 6, 8] {
            let json = format!(
                r#"{{"model_type":"sensenova_loop","loop_settings":{{"counts":[2],"end":28,"eval_count":2,"start":4}},
"mhc":{{"end":28,"fixed_identity":false,"iterations":20,"pre_scale":1.0,"start":4,"streams":2}},
"tie_word_embeddings":false,"text_config":{{"model_type":"qwen3_5_text","hidden_size":4096,
"intermediate_size":12288,"num_hidden_layers":32,"num_attention_heads":16,"num_key_value_heads":4,
"head_dim":256,"vocab_size":248320,"linear_num_key_heads":16,"linear_num_value_heads":32,
"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,
"full_attention_interval":4,"max_position_embeddings":524288,"tie_word_embeddings":false,
"eos_token_id":248044,"layer_types":[{lt}{lt}{lt}{lt}{lt}{lt}{lt}{lt_last}],"rope_parameters":{{
"mrope_interleaved":true,"mrope_section":[11,11,10],"partial_rotary_factor":0.25,
"rope_theta":10000000,"rope_type":"yarn","factor":2.0,"original_max_position_embeddings":262144}}}},
"quantization":{{"bits":{bits},"group_size":64,"mode":"affine"}}}}"#
            );
            let c = crate::config::parse(json.as_bytes(), None).unwrap();
            assert!(c.looped);
            assert_eq!(32, c.physical_layers());
            assert_eq!(56, c.layers);
            let ws = crate::widths::Widths::resolve_model(&json, c.clone()).unwrap();
            assert_eq!(crate::widths::Kind::Affine, ws.head.kind);
            assert_eq!(bits, ws.head.bits);
            let mut why = crate::widths::Why::default();
            let chip = crate::widths::Chip {
                tensor_units: true,
                ..crate::widths::Chip::default()
            };
            crate::widths::admit(&ws, &c, chip, &mut why).unwrap();
        }
    }

    /// Port-added: the skipped-tensor spellings and repacked leaf rules.
    #[test]
    fn port_added_skipped_names_and_leaf_rules() {
        assert!(is_skipped_tensor("language_model.loop_gate.logits"));
        assert!(is_skipped_tensor("loop_gate.logits"));
        assert!(!is_skipped_tensor("model.language_model.layers.4.mhc_attn.weight"));
        assert!(weights_repacked("model.layers.0.lm_head.weight"));
        assert!(!weights_repacked("model.layers.0.lm_head.bias"));
        assert!(!weights_repacked("no_dot"));
        assert!(!repacked_affine("no_dot", 1));
    }
}
