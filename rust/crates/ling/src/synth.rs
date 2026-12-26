//! A tiny Ling-3.1 config: the real config.json's schema with fewer heads,
//! experts and dims, in any loader format.
//!
//! Port of `zig/src/families/ling/synth.zig` (138 lines).

use serde_json::{json, Value};

use crate::config::{self, Quant};

pub const REAL_CONFIG: &str = include_str!("../fixtures/config.json");
/// Ling-3.0-tiny's config.json, the base of `--tiny` checkpoints: its real
/// widths with a 1,024-token vocabulary.
pub const TINY_CONFIG: &str = include_str!("../fixtures/tiny_config.json");

/// Which model's schema a synthetic checkpoint follows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Base {
    Flash,
    Tiny,
}

/// The shrunk widths; KDA's head dim 128, MLA's 512 latent, 64 rope and
/// 128-wide heads stay as the kernels take them.
pub const SHAPE: Shape = Shape {
    hidden: 512,
    heads: 4,
    dense_inter: 256,
    moe_inter: 128,
    experts: 16,
    topk: 4,
    n_group: 4,
    topk_group: 2,
    q_lora: 512,
    vocab: 1024,
    group: 2,
};

#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub hidden: u64,
    pub heads: u64,
    pub dense_inter: u64,
    pub moe_inter: u64,
    pub experts: u64,
    pub topk: u64,
    pub n_group: u64,
    pub topk_group: u64,
    pub q_lora: u64,
    pub vocab: u64,
    pub group: u64,
}

const FP8_BLOCK: &str = r#"{"activation_scheme": "dynamic", "fmt": "e4m3", "quant_method": "fp8", "weight_block_size": [128, 128],
 "modules_to_not_convert": ["lm_head", "model.word_embeddings", "b_proj", "mlp.gate"]}"#;
const MODELOPT_BLOCK: &str = r#"{"quant_method": "modelopt", "quant_algo": "NVFP4", "config_groups": {"group_0": {"targets": ["Linear"],
 "weights": {"dynamic": false, "num_bits": 4, "type": "float", "group_size": 16},
 "input_activations": {"dynamic": false, "num_bits": 4, "type": "float", "group_size": 16}}},
 "ignore": ["lm_head", "model.word_embeddings", "*.b_proj", "*.mlp.gate", "model.layers.0.mlp*"]}"#;

/// The tiny config for `layers` backbone layers (at least 2: layer 0 KDA +
/// dense, 1 MLA + MoE) and one MTP layer.
///
/// Upstream: `synth.zig:25  pub fn configJson`.
///
/// # Errors
/// `BadLayerCount` for fewer than 2 or more than `MAX_LAYERS - 1`.
pub fn config_json(format: Quant, layers: u32) -> Result<String, config::Error> {
    config_json_of(Base::Flash, format, layers)
}

/// `config_json` for either base; tiny's is its real widths and has no MTP.
///
/// Upstream: `synth.zig:32  pub fn configJsonOf`.
///
/// # Errors
/// `BadConfig` for a layer count outside 2..=`MAX_LAYERS - 1`, or `BadConfig`
/// for malformed embedded fixtures.
pub fn config_json_of(
    base: Base,
    format: Quant,
    layers: u32,
) -> Result<String, config::Error> {
    if !(2..=(config::MAX_LAYERS as u32 - 1)).contains(&layers) {
        return Err(config::Error::BadConfig);
    }
    let mut root: Value = serde_json::from_str(match base {
        Base::Tiny => TINY_CONFIG,
        Base::Flash => REAL_CONFIG,
    })
    .map_err(|_| config::Error::BadConfig)?;
    let o = root.as_object_mut().ok_or(config::Error::BadConfig)?;
    if base == Base::Tiny {
        o.insert("vocab_size".into(), json!(SHAPE.vocab));
        o.insert("eos_token_id".into(), json!(SHAPE.vocab - 1));
        o.insert("pad_token_id".into(), json!(SHAPE.vocab - 2));
        o.insert("num_hidden_layers".into(), json!(layers));
        let group = o
            .get("layer_group_size")
            .and_then(Value::as_u64)
            .ok_or(config::Error::BadConfig)?;
        match format {
            Quant::Bf16 => {
                o.remove("quantization_config");
            }
            Quant::Fp8Block128 => {
                o.insert(
                    "quantization_config".into(),
                    quant(FP8_BLOCK, layers, group, false)?,
                );
            }
            Quant::Nvfp4 => {
                o.insert(
                    "quantization_config".into(),
                    quant(MODELOPT_BLOCK, layers, group, false)?,
                );
            }
        }
        return serde_json::to_string(&root).map_err(|_| config::Error::BadConfig);
    }
    for (key, value) in [
        ("hidden_size", SHAPE.hidden),
        ("num_attention_heads", SHAPE.heads),
        ("num_key_value_heads", SHAPE.heads),
        ("intermediate_size", SHAPE.dense_inter),
        ("moe_intermediate_size", SHAPE.moe_inter),
        ("moe_shared_expert_intermediate_size", SHAPE.moe_inter),
        ("num_experts", SHAPE.experts),
        ("num_experts_per_tok", SHAPE.topk),
        ("n_group", SHAPE.n_group),
        ("topk_group", SHAPE.topk_group),
        ("q_lora_rank", SHAPE.q_lora),
        ("vocab_size", SHAPE.vocab),
        ("eos_token_id", SHAPE.vocab - 1),
        ("pad_token_id", SHAPE.vocab - 2),
        ("layer_group_size", SHAPE.group),
        ("first_k_dense_replace", 1),
        ("num_hidden_layers", u64::from(layers)),
        ("num_nextn_predict_layers", 1),
    ] {
        o.insert(key.into(), json!(value));
    }
    for key in [
        "expert_swiglu_limit_list",
        "share_expert_swiglu_limit_list",
    ] {
        let list: Vec<u64> = (0..layers)
            .map(|i| if i + 1 == layers { 10 } else { 0 })
            .collect();
        o.insert(key.into(), json!(list));
    }
    match format {
        Quant::Bf16 => {
            o.remove("quantization_config");
        }
        Quant::Fp8Block128 => {
            o.insert(
                "quantization_config".into(),
                quant(FP8_BLOCK, layers, SHAPE.group, true)?,
            );
        }
        Quant::Nvfp4 => {
            o.insert(
                "quantization_config".into(),
                quant(MODELOPT_BLOCK, layers, SHAPE.group, true)?,
            );
        }
    }
    serde_json::to_string(&root).map_err(|_| config::Error::BadConfig)
}

/// The block with the real file's per-layer exceptions added: each MLA
/// layer's g_proj and the MTP layer's eh_proj.
fn quant(
    block: &str,
    layers: u32,
    group: u64,
    mtp: bool,
) -> Result<Value, config::Error> {
    let mut q: Value = serde_json::from_str(block).map_err(|_| config::Error::BadConfig)?;
    let key = if q.get("ignore").is_some() {
        "ignore"
    } else {
        "modules_to_not_convert"
    };
    let list = q
        .get_mut(key)
        .and_then(Value::as_array_mut)
        .ok_or(config::Error::BadConfig)?;
    let mut i = group - 1;
    while i < u64::from(layers) {
        list.push(Value::String(format!(
            "model.layers.{i}.attention.g_proj"
        )));
        i += group;
    }
    if mtp {
        list.push(Value::String(format!("model.layers.{layers}.eh_proj")));
    }
    Ok(q)
}

#[cfg(test)]
#[allow(clippy::field_reassign_with_default)]
mod tests {
    use super::*;
    use crate::config::Why;

    fn parse(json: &str) -> Result<config::Config, config::Error> {
        let mut why = Why::default();
        config::parse(json.as_bytes(), &mut why)
    }

    /// Mirrors `synth.zig:118  test "the tiny configs parse in every format: KDA dense 0, MLA MoE 1, two groups, the MTP layer, the exceptions"`.
    #[test]
    fn the_tiny_configs_parse_in_every_format() {
        for f in [Quant::Bf16, Quant::Fp8Block128, Quant::Nvfp4] {
            let json = config_json(f, 4).unwrap();
            let c = parse(&json).unwrap();
            assert_eq!(f, c.quant);
            assert!(c.kind(0) == config::Kind::Kda
                && c.kind(1) == config::Kind::Mla
                && c.kind(2) == config::Kind::Kda
                && c.kind(4) == config::Kind::Mla);
            assert!(!c.is_moe(0) && c.is_moe(1) && c.mtp == 1 && c.n_group == 4 && c.topk_group == 2);
            assert_eq!(10.0, c.expert_limit[3]);
            assert_eq!(512, c.kv_lora);
            assert_eq!(Quant::Bf16, c.format("model.layers.3.attention.g_proj"));
            assert_eq!(Quant::Bf16, c.format("model.layers.2.attention.b_proj"));
            assert_eq!(Quant::Bf16, c.format("model.layers.4.eh_proj"));
            assert_eq!(f, c.format("model.layers.2.attention.g_proj"));
            assert_eq!(f, c.format("model.layers.1.mlp.experts.3.down_proj"));
            assert_eq!(
                if f == Quant::Nvfp4 {
                    Quant::Bf16
                } else {
                    f
                },
                c.format("model.layers.0.mlp.up_proj")
            );
        }
    }

    /// Mirrors `synth.zig:139  test "tiny-shaped configs parse in every format: groups of 4, 128 experts, q_lora_rank 256, no MTP, g_proj on layer 3"`.
    #[test]
    fn tiny_shaped_configs_parse_in_every_format() {
        for f in [Quant::Bf16, Quant::Fp8Block128, Quant::Nvfp4] {
            let json = config_json_of(Base::Tiny, f, 4).unwrap();
            let c = parse(&json).unwrap();
            assert_eq!(f, c.quant);
            assert!(c.kind(2) == config::Kind::Kda
                && c.kind(3) == config::Kind::Mla
                && !c.is_moe(0)
                && c.is_moe(1)
                && c.mtp == 0);
            assert!(c.experts == 128 && c.q_lora == 256 && c.hidden == 1536 && c.layers == 4);
            assert_eq!(Quant::Bf16, c.format("model.layers.3.attention.g_proj"));
            assert_eq!(f, c.format("model.layers.2.attention.g_proj"));
        }
    }
}
