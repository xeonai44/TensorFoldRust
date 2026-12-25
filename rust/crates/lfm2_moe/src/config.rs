//! Admission for LFM2.5-24B-A2B MLX affine checkpoints: pinned geometry, 4-, 6-
//! or 8-bit groups of 64, a tied head.
//!
//! Port of `zig/src/families/lfm2_moe/config.zig` (198 lines).

use serde_json::{Map, Value};

pub const HIDDEN: usize = 2048;
pub const VOCAB: usize = 128_000;
pub const LAYERS: usize = 40;
pub const INTERMEDIATE: usize = 11_776;
pub const MOE_INTERMEDIATE: usize = 1536;
pub const EXPERTS: usize = 64;
pub const TOPK: usize = 4;
pub const DENSE_LAYERS: usize = 2;
pub const CONV_TAPS: usize = 3;
pub const QUERY_HEADS: usize = 32;
pub const KV_HEADS: usize = 8;
pub const HEAD_DIM: usize = 64;
pub const GROUP: usize = 64;
pub const EPS: f32 = 1e-5;
pub const BIT_WIDTHS: [u8; 3] = [4, 6, 8];

#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub context: usize,
    pub theta: f32,
    pub scale: f32,
    /// Code widths: every projection's, and the embedding's (the tied head), which may differ.
    pub bits: u8,
    pub embed_bits: u8,
    pub attention: [bool; LAYERS],
}

impl Config {
    /// Upstream: `config.zig:34  pub fn moe`.
    #[must_use]
    pub fn moe(&self, layer: usize) -> bool {
        layer >= DENSE_LAYERS
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConfigError {
    BadLfmConfig,
    UnsupportedLfmConfig,
    UnsupportedLfmGeometry,
    UnsupportedLfmRotary,
    UnsupportedLfmQuantization,
}

impl std::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            ConfigError::BadLfmConfig => "BadLfmConfig",
            ConfigError::UnsupportedLfmConfig => "UnsupportedLfmConfig",
            ConfigError::UnsupportedLfmGeometry => "UnsupportedLfmGeometry",
            ConfigError::UnsupportedLfmRotary => "UnsupportedLfmRotary",
            ConfigError::UnsupportedLfmQuantization => "UnsupportedLfmQuantization",
        })
    }
}

impl std::error::Error for ConfigError {}

fn object(v: &Value) -> Result<&Map<String, Value>, ConfigError> {
    v.as_object().ok_or(ConfigError::BadLfmConfig)
}

fn field<'a>(o: &'a Map<String, Value>, key: &str) -> Result<&'a Value, ConfigError> {
    o.get(key).ok_or(ConfigError::BadLfmConfig)
}

fn number(v: &Value) -> Result<f64, ConfigError> {
    match v {
        Value::Number(n) => n.as_f64().ok_or(ConfigError::BadLfmConfig),
        _ => Err(ConfigError::BadLfmConfig),
    }
}

fn integer(o: &Map<String, Value>, key: &str) -> Result<usize, ConfigError> {
    match field(o, key)? {
        Value::Number(n) => match n.as_i64() {
            Some(i) if i >= 1 => usize::try_from(i).map_err(|_| ConfigError::BadLfmConfig),
            _ => Err(ConfigError::BadLfmConfig),
        },
        _ => Err(ConfigError::BadLfmConfig),
    }
}

fn string_eq(o: &Map<String, Value>, key: &str, expected: &str) -> Result<(), ConfigError> {
    match field(o, key)? {
        Value::String(s) if s == expected => Ok(()),
        _ => Err(ConfigError::UnsupportedLfmConfig),
    }
}

fn bool_eq(o: &Map<String, Value>, key: &str, expected: bool) -> Result<(), ConfigError> {
    match field(o, key)? {
        Value::Bool(b) if *b == expected => Ok(()),
        _ => Err(ConfigError::UnsupportedLfmConfig),
    }
}

/// One quantization entry's bits: affine, groups of 64, a supported width.
///
/// Upstream: `config.zig:80  fn width`.
fn width(v: &Value) -> Result<u8, ConfigError> {
    let o = object(v).map_err(|_| ConfigError::UnsupportedLfmQuantization)?;
    let bits = integer(o, "bits").map_err(|_| ConfigError::UnsupportedLfmQuantization)?;
    if integer(o, "group_size").map_err(|_| ConfigError::UnsupportedLfmQuantization)? != GROUP {
        return Err(ConfigError::UnsupportedLfmQuantization);
    }
    let bits_u8 = u8::try_from(bits).map_err(|_| ConfigError::UnsupportedLfmQuantization)?;
    if !BIT_WIDTHS.contains(&bits_u8) {
        return Err(ConfigError::UnsupportedLfmQuantization);
    }
    if let Some(mode) = o.get("mode") {
        if mode.as_str() != Some("affine") {
            return Err(ConfigError::UnsupportedLfmQuantization);
        }
    }
    Ok(bits_u8)
}

/// The projections' width and the embedding's: its own entry when the export
/// names one, no other per-tensor entries.
///
/// Upstream: `config.zig:94  fn quantization`.
fn quantization(v: &Value) -> Result<[u8; 2], ConfigError> {
    let o = object(v).map_err(|_| ConfigError::UnsupportedLfmQuantization)?;
    let bits = width(v)?;
    let mut embed = bits;
    for (k, value) in o {
        if k == "bits" || k == "group_size" || k == "mode" {
            continue;
        }
        if k != "model.embed_tokens" {
            return Err(ConfigError::UnsupportedLfmQuantization);
        }
        embed = width(value)?;
    }
    Ok([bits, embed])
}

/// Upstream: `config.zig:112  pub fn parse`.
///
/// # Errors
/// [`ConfigError`] naming the refusal.
pub fn parse(bytes: &str) -> Result<Config, ConfigError> {
    let doc: Value = serde_json::from_str(bytes).map_err(|_| ConfigError::BadLfmConfig)?;
    let root = object(&doc)?;
    string_eq(root, "model_type", "lfm2_moe")?;
    bool_eq(root, "tie_word_embeddings", true)?;
    bool_eq(root, "conv_bias", false)?;
    bool_eq(root, "norm_topk_prob", true)?;
    bool_eq(root, "use_expert_bias", true)?;
    let dims = [
        ("hidden_size", HIDDEN),
        ("vocab_size", VOCAB),
        ("num_hidden_layers", LAYERS),
        ("intermediate_size", INTERMEDIATE),
        ("num_experts", EXPERTS),
        ("num_experts_per_tok", TOPK),
        ("moe_intermediate_size", MOE_INTERMEDIATE),
        ("num_dense_layers", DENSE_LAYERS),
        ("conv_L_cache", CONV_TAPS),
        ("num_attention_heads", QUERY_HEADS),
        ("num_key_value_heads", KV_HEADS),
    ];
    for (key, want) in dims {
        if integer(root, key)? != want {
            return Err(ConfigError::UnsupportedLfmGeometry);
        }
    }
    if number(field(root, "norm_eps")?)? != 1e-5f64 {
        return Err(ConfigError::UnsupportedLfmConfig);
    }
    let context = integer(root, "max_position_embeddings")?;
    let scale = number(field(root, "routed_scaling_factor")?)?;
    if scale.is_nan() || scale <= 0.0 {
        return Err(ConfigError::UnsupportedLfmConfig);
    }
    let types = field(root, "layer_types")?;
    let Value::Array(items) = types else {
        return Err(ConfigError::UnsupportedLfmGeometry);
    };
    if items.len() != LAYERS {
        return Err(ConfigError::UnsupportedLfmGeometry);
    }
    let mut attention = [false; LAYERS];
    let mut any = false;
    for (kind, a) in items.iter().zip(attention.iter_mut()) {
        let Some(s) = kind.as_str() else {
            return Err(ConfigError::UnsupportedLfmGeometry);
        };
        if s == "full_attention" {
            *a = true;
        } else if s == "conv" {
            *a = false;
        } else {
            return Err(ConfigError::UnsupportedLfmGeometry);
        }
        any = any || *a;
    }
    if !any {
        return Err(ConfigError::UnsupportedLfmGeometry);
    }
    let rope = object(field(root, "rope_parameters")?)?;
    string_eq(rope, "rope_type", "default")?;
    let theta = number(field(rope, "rope_theta")?)?;
    if theta.is_nan() || theta <= 1.0 {
        return Err(ConfigError::UnsupportedLfmRotary);
    }
    let q = quantization(
        root.get("quantization")
            .or_else(|| root.get("quantization_config"))
            .ok_or(ConfigError::UnsupportedLfmQuantization)?,
    )?;
    if let Some(other) = root.get("quantization_config") {
        if quantization(other)? != q {
            return Err(ConfigError::UnsupportedLfmQuantization);
        }
    }
    Ok(Config {
        context,
        theta: theta as f32,
        scale: scale as f32,
        bits: q[0],
        embed_bits: q[1],
        attention,
    })
}

/// The d1/24B-A2B config.json as the release ships it (upstream's `config.zig` fixture).
pub const FIXTURE: &str = r#"{"architectures":["Lfm2MoeForCausalLM"],"bos_token_id":124894,"conv_L_cache":3,"conv_bias":false,"dtype":"bfloat16",
"eos_token_id":[124900],"hidden_size":2048,"intermediate_size":11776,
"layer_types":["conv","conv","full_attention","conv","conv","conv","full_attention","conv","conv","conv",
"full_attention","conv","conv","conv","full_attention","conv","conv","conv","full_attention","conv","conv","conv",
"full_attention","conv","conv","conv","full_attention","conv","conv","conv","full_attention","conv","conv","conv",
"full_attention","conv","conv","conv","full_attention","conv"],
"max_position_embeddings":131072,"model_type":"lfm2_moe","moe_intermediate_size":1536,"norm_eps":1e-05,
"norm_topk_prob":true,"num_attention_heads":32,"num_dense_layers":2,"num_experts":64,"num_experts_per_tok":4,
"num_hidden_layers":40,"num_key_value_heads":8,"pad_token_id":124893,
"quantization":{"group_size":64,"bits":4,"mode":"affine","model.embed_tokens":{"group_size":64,"bits":6,"mode":"affine"}},
"quantization_config":{"group_size":64,"bits":4,"mode":"affine","model.embed_tokens":{"group_size":64,"bits":6,"mode":"affine"}},
"rope_parameters":{"rope_theta":10000000.0,"rope_type":"default"},"routed_scaling_factor":1.0,
"tie_word_embeddings":true,"use_cache":true,"use_expert_bias":true,"vocab_size":128000}"#;

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `config.zig:165  test "admit the 24B-A2B geometry, its layer pattern and embedding width"`.
    #[test]
    fn admit_the_24b_a2b_geometry_its_layer_pattern_and_embedding_width() {
        let config = parse(FIXTURE).unwrap();
        assert_eq!(config.context, 131072);
        assert_eq!(config.bits, 4);
        assert_eq!(config.embed_bits, 6);
        assert_eq!(config.theta, 1e7);
        assert!(!config.attention[0] && config.attention[2] && config.attention[38] && !config.attention[39]);
        let changes = [
            ("\"hidden_size\":2048", "\"hidden_size\":1024", ConfigError::UnsupportedLfmGeometry),
            ("\"num_experts\":64", "\"num_experts\":32", ConfigError::UnsupportedLfmGeometry),
            ("\"bits\":4,", "\"bits\":5,", ConfigError::UnsupportedLfmQuantization),
            ("\"group_size\":64,\"bits\":4", "\"group_size\":32,\"bits\":4", ConfigError::UnsupportedLfmQuantization),
            ("\"rope_type\":\"default\"", "\"rope_type\":\"yarn\"", ConfigError::UnsupportedLfmConfig),
            ("\"tie_word_embeddings\":true", "\"tie_word_embeddings\":false", ConfigError::UnsupportedLfmConfig),
            ("\"model_type\":\"lfm2_moe\"", "\"model_type\":\"lfm2\"", ConfigError::UnsupportedLfmConfig),
            ("\"layer_types\":[\"conv\"", "\"layer_types\":[\"sliding\"", ConfigError::UnsupportedLfmGeometry),
        ];
        for (from, to, err) in changes {
            assert!(FIXTURE.contains(from), "fixture lacks {from}");
            let bad = FIXTURE.replace(from, to);
            assert_eq!(parse(&bad), Err(err));
        }
    }

    /// Upstream: `config.zig:186  test "admit 6- and 8-bit exports without an embedding entry"`.
    #[test]
    fn admit_6_and_8_bit_exports_without_an_embedding_entry() {
        let plain = "\"quantization\":{\"group_size\":64,\"bits\":8,\"mode\":\"affine\"},\"quantization_config\":{\"group_size\":64,\"bits\":8,\"mode\":\"affine\"},";
        let at = FIXTURE.find("\"quantization\":").unwrap();
        let end = FIXTURE.find("\"rope_parameters\"").unwrap();
        let eight = format!("{}{}{}", &FIXTURE[..at], plain, &FIXTURE[end..]);
        let config = parse(&eight).unwrap();
        assert_eq!(config.bits, 8);
        assert_eq!(config.embed_bits, 8);
    }

    /// Port-added: mismatched quantization and quantization_config blocks refuse.
    #[test]
    fn port_added_mismatched_quantization_blocks_refuse() {
        let bad = FIXTURE.replace(
            "\"quantization_config\":{\"group_size\":64,\"bits\":4",
            "\"quantization_config\":{\"group_size\":64,\"bits\":8",
        );
        assert_eq!(parse(&bad), Err(ConfigError::UnsupportedLfmQuantization));
    }
}
