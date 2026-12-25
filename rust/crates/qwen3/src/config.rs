//! A Qwen3 dense checkpoint's config.json: the geometry the HIP forward runs,
//! and refusals of what it does not.
//!
//! Port of `zig/src/families/qwen3/config.zig` (171 lines).

use serde_json::{Map, Value};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidConfig,
    UnsupportedConfig,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::InvalidConfig => "InvalidConfig",
            Error::UnsupportedConfig => "UnsupportedConfig",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// The forward's geometry and constants, as config.json names them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spec {
    pub layers: usize,
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub inter: usize,
    pub vocab: usize,
    pub eps: f64,
    pub theta: f64,
    pub max_positions: usize,
    /// `tie_word_embeddings`: the output head is the embedding table.
    pub tied: bool,
}

fn count(o: &Map<String, Value>, key: &str) -> Result<usize, Error> {
    let v = o.get(key).ok_or(Error::InvalidConfig)?;
    let Some(n) = v.as_i64() else {
        return Err(Error::InvalidConfig);
    };
    if n < 1 {
        return Err(Error::InvalidConfig);
    }
    usize::try_from(n).map_err(|_| Error::InvalidConfig)
}

fn number(o: &Map<String, Value>, key: &str) -> Result<f64, Error> {
    let v = o.get(key).ok_or(Error::InvalidConfig)?;
    match v {
        Value::Number(n) => n.as_f64().ok_or(Error::InvalidConfig),
        _ => Err(Error::InvalidConfig),
    }
}

fn flag(o: &Map<String, Value>, key: &str, default: bool) -> Result<bool, Error> {
    match o.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(b)) => Ok(*b),
        _ => Err(Error::InvalidConfig),
    }
}

/// The spec of config.json's `bytes`; a missing or malformed key is InvalidConfig,
/// an unrun feature UnsupportedConfig.
///
/// Upstream: `config.zig  pub fn parse`.
pub fn parse(bytes: &str) -> Result<Spec, Error> {
    let doc: Value = serde_json::from_str(bytes).map_err(|_| Error::InvalidConfig)?;
    let Some(o) = doc.as_object() else {
        return Err(Error::InvalidConfig);
    };
    match o.get("model_type") {
        None => return Err(Error::InvalidConfig),
        Some(Value::String(s)) if s == "qwen3" => {}
        Some(_) => return Err(Error::UnsupportedConfig),
    }
    let head_dim = match o.get("head_dim") {
        None | Some(Value::Null) => 128,
        Some(_) => count(o, "head_dim")?,
    };
    let s = Spec {
        layers: count(o, "num_hidden_layers")?,
        hidden: count(o, "hidden_size")?,
        heads: count(o, "num_attention_heads")?,
        kv_heads: count(o, "num_key_value_heads")?,
        head_dim,
        inter: count(o, "intermediate_size")?,
        vocab: count(o, "vocab_size")?,
        eps: number(o, "rms_norm_eps")?,
        theta: number(o, "rope_theta")?,
        max_positions: count(o, "max_position_embeddings")?,
        tied: flag(o, "tie_word_embeddings", false)?,
    };
    if flag(o, "attention_bias", false)? {
        return Err(Error::UnsupportedConfig);
    }
    if flag(o, "use_sliding_window", false)? {
        return Err(Error::UnsupportedConfig);
    }
    if let Some(r) = o.get("rope_scaling") {
        if !r.is_null() {
            return Err(Error::UnsupportedConfig);
        }
    }
    if s.head_dim > 256 {
        return Err(Error::UnsupportedConfig);
    }
    if s.kv_heads == 0 || s.heads % s.kv_heads != 0 {
        return Err(Error::UnsupportedConfig);
    }
    let act = o.get("hidden_act").ok_or(Error::InvalidConfig)?;
    if act.as_str() != Some("silu") {
        return Err(Error::UnsupportedConfig);
    }
    if s.eps.is_nan() || s.eps <= 0.0 || s.theta.is_nan() || s.theta <= 0.0 {
        return Err(Error::InvalidConfig);
    }
    Ok(s)
}

/// Qwen3-Embedding-8B's config.json (the reranker's differs only in vocab_size 151669).
pub const EMBEDDING: &str = r#"{"architectures": ["Qwen3ForCausalLM"], "attention_bias": false, "attention_dropout": 0.0,
 "bos_token_id": 151643, "eos_token_id": 151645, "head_dim": 128, "hidden_act": "silu",
 "hidden_size": 4096, "initializer_range": 0.02, "intermediate_size": 12288,
 "max_position_embeddings": 40960, "max_window_layers": 36, "model_type": "qwen3",
 "num_attention_heads": 32, "num_hidden_layers": 36, "num_key_value_heads": 8, "rms_norm_eps": 1e-06,
 "rope_scaling": null, "rope_theta": 1000000, "sliding_window": null, "tie_word_embeddings": false,
 "torch_dtype": "bfloat16", "transformers_version": "4.51.2", "use_cache": true,
 "use_sliding_window": false, "vocab_size": 151665}"#;
