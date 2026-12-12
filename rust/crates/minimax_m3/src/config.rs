//! MiniMax-M3.1-Flash's shape from the release's config.json (text_config):
//! routed or dense MLP, sparse attention.
//!
//! Port of `zig/src/families/minimax_m3/config.zig` (210 lines).

use serde_json::{Map, Value};
use std::path::Path;

pub const MAX_LAYERS: usize = 128;

/// A layer's attention (block-sparse with the lightning indexer, or dense) and
/// its MLP (routed or dense).
///
/// Upstream: `config.zig:7  pub const Layer`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Layer {
    pub sparse: bool,
    pub moe: bool,
}

/// The admitted checkpoint shape.
///
/// Upstream: `config.zig:9  pub const Config`.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub hidden: u32,
    pub layers: u32,
    pub vocab: u32,
    pub eps: f32,
    pub heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    /// Rotated dims of each head (and of each index head): the first `rotary`,
    /// NeoX halves.
    pub rotary: u32,
    pub theta: f32,
    pub dense_intermediate: u32,
    pub moe_intermediate: u32,
    pub shared_intermediate: u32,
    pub experts: u32,
    pub topk: u32,
    pub routed_scale: f32,
    pub swiglu_alpha: f32,
    pub swiglu_limit: f32,
    pub index_heads: u32,
    pub index_dim: u32,
    /// Keys an index block pools: the unit of selection.
    pub block: u32,
    /// Blocks a query keeps at most (its own included).
    pub topk_blocks: u32,
    pub context: u32,
    pub image_token: u32,
    pub layer: [Layer; MAX_LAYERS],
}

impl Default for Config {
    fn default() -> Self {
        Config {
            hidden: 6144,
            layers: 60,
            vocab: 200064,
            eps: 1e-6,
            heads: 64,
            kv_heads: 4,
            head_dim: 128,
            rotary: 64,
            theta: 1e7,
            dense_intermediate: 12288,
            moe_intermediate: 3072,
            shared_intermediate: 3072,
            experts: 128,
            topk: 4,
            routed_scale: 2.0,
            swiglu_alpha: 1.702,
            swiglu_limit: 7.0,
            index_heads: 4,
            index_dim: 128,
            block: 128,
            topk_blocks: 16,
            context: 1048576,
            image_token: 200025,
            layer: [Layer::default(); MAX_LAYERS],
        }
    }
}

impl Config {
    /// `dir`'s config.json.
    ///
    /// Upstream: `config.zig:38  pub fn read`.
    ///
    /// # Errors
    /// The file's own error, or the parse's.
    pub fn read(dir: &Path) -> Result<Config, Error> {
        let bytes = std::fs::read(dir.join("config.json"))?;
        parse(&bytes)
    }

    /// Key and value width of one token in one layer.
    ///
    /// Upstream: `config.zig:47  pub fn kvWidth`.
    pub fn kv_width(&self) -> u32 {
        self.kv_heads * self.head_dim
    }

    /// Rows of the stacked q | k | v | index q | index k projection.
    ///
    /// Upstream: `config.zig:52  pub fn qkvRows`.
    pub fn qkv_rows(&self) -> u32 {
        (self.heads + 2 * self.kv_heads) * self.head_dim + (self.index_heads + 1) * self.index_dim
    }

    /// Index blocks a context of `len` keys spans.
    ///
    /// Upstream: `config.zig:57  pub fn blocks`.
    pub fn blocks(&self, len: usize) -> usize {
        len.div_ceil(self.block as usize)
    }
}

/// The config reader's refusals.
#[derive(Debug)]
pub enum Error {
    BadMiniMaxConfig,
    UnsupportedMiniMaxConfig,
    UnsupportedMiniMaxAttention,
    UnsupportedMiniMaxExperts,
    Json(serde_json::Error),
    Io(std::io::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadMiniMaxConfig => "BadMiniMaxConfig",
            Error::UnsupportedMiniMaxConfig => "UnsupportedMiniMaxConfig",
            Error::UnsupportedMiniMaxAttention => "UnsupportedMiniMaxAttention",
            Error::UnsupportedMiniMaxExperts => "UnsupportedMiniMaxExperts",
            Error::Json(e) => return e.fmt(f),
            Error::Io(e) => return e.fmt(f),
        })
    }
}

impl std::error::Error for Error {}

impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Self {
        Error::Json(e)
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

fn field<'a>(o: &'a Map<String, Value>, key: &str) -> Result<&'a Value, Error> {
    o.get(key).ok_or(Error::BadMiniMaxConfig)
}

fn number(v: &Value) -> Result<f64, Error> {
    match v {
        Value::Number(n) => n.as_f64().ok_or(Error::BadMiniMaxConfig),
        _ => Err(Error::BadMiniMaxConfig),
    }
}

fn int(o: &Map<String, Value>, key: &str) -> Result<u32, Error> {
    match field(o, key)? {
        Value::Number(n) => n
            .as_i64()
            .filter(|i| (1..=i64::from(u32::MAX)).contains(i))
            .map(|i| i as u32)
            .ok_or(Error::BadMiniMaxConfig),
        _ => Err(Error::BadMiniMaxConfig),
    }
}

fn flag(o: &Map<String, Value>, key: &str, want: bool) -> Result<(), Error> {
    match field(o, key)? {
        Value::Bool(b) if *b == want => Ok(()),
        _ => Err(Error::UnsupportedMiniMaxConfig),
    }
}

fn says(o: &Map<String, Value>, key: &str, want: &str) -> Result<(), Error> {
    match field(o, key)? {
        Value::String(s) if s == want => Ok(()),
        _ => Err(Error::UnsupportedMiniMaxConfig),
    }
}

/// A per-layer 0/1 list of `layers` entries.
fn per_layer(
    o: &Map<String, Value>,
    key: &str,
    layers: u32,
    out: &mut [bool],
) -> Result<(), Error> {
    let Value::Array(items) = field(o, key)? else {
        return Err(Error::BadMiniMaxConfig);
    };
    if items.len() != layers as usize {
        return Err(Error::BadMiniMaxConfig);
    }
    for (i, x) in items.iter().enumerate() {
        match x {
            Value::Number(n) if matches!(n.as_i64(), Some(0 | 1)) => {
                out[i] = n.as_i64() == Some(1);
            }
            _ => return Err(Error::BadMiniMaxConfig),
        }
    }
    Ok(())
}

/// The release's config.json as the shape the kernels read.
///
/// Upstream: `config.zig:103  pub fn parse`.
///
/// # Errors
/// A malformed document, an unsupported setting, or a shape the kernels do
/// not read.
#[expect(
    clippy::field_reassign_with_default,
    reason = "the field reads mirror upstream's sequential parse order"
)]
pub fn parse(bytes: &[u8]) -> Result<Config, Error> {
    let doc: Value = serde_json::from_slice(bytes)?;
    let Value::Object(root) = &doc else {
        return Err(Error::BadMiniMaxConfig);
    };
    says(root, "model_type", "minimax_m3_vl")?;
    let Some(Value::Object(t)) = root.get("text_config") else {
        return Err(Error::BadMiniMaxConfig);
    };
    let mut c = Config::default();
    c.hidden = int(t, "hidden_size")?;
    c.layers = int(t, "num_hidden_layers")?;
    c.vocab = int(t, "vocab_size")?;
    c.eps = number(field(t, "rms_norm_eps")?)? as f32;
    c.heads = int(t, "num_attention_heads")?;
    c.kv_heads = int(t, "num_key_value_heads")?;
    c.head_dim = int(t, "head_dim")?;
    c.rotary = int(t, "rotary_dim")?;
    c.theta = number(field(t, "rope_theta")?)? as f32;
    c.dense_intermediate = int(t, "dense_intermediate_size")?;
    c.moe_intermediate = int(t, "intermediate_size")?;
    c.shared_intermediate = int(t, "shared_intermediate_size")?;
    c.experts = int(t, "num_local_experts")?;
    c.topk = int(t, "num_experts_per_tok")?;
    c.routed_scale = number(field(t, "routed_scaling_factor")?)? as f32;
    c.swiglu_alpha = number(field(t, "swiglu_alpha")?)? as f32;
    c.swiglu_limit = number(field(t, "swiglu_limit")?)? as f32;
    c.context = int(t, "max_position_embeddings")?;
    if let Some(Value::Number(n)) = root.get("image_token_index") {
        if let Some(i) = n.as_i64() {
            if i > 0 {
                c.image_token = u32::try_from(i).map_err(|_| Error::BadMiniMaxConfig)?;
            }
        }
    }
    if c.layers > MAX_LAYERS as u32 {
        return Err(Error::BadMiniMaxConfig);
    }
    // the release's arithmetic: Gemma norms on every head, sigmoid scores with
    // the correction bias, one shared expert
    flag(t, "use_gemma_norm", true)?;
    flag(t, "use_qk_norm", true)?;
    flag(t, "use_routing_bias", true)?;
    flag(t, "attention_output_gate", false)?;
    flag(t, "tie_word_embeddings", false)?;
    says(t, "scoring_func", "sigmoid")?;
    says(t, "hidden_act", "swigluoai")?;
    says(t, "qk_norm_type", "per_head")?;
    if int(t, "n_shared_experts")? != 1 {
        return Err(Error::UnsupportedMiniMaxConfig);
    }
    let Some(Value::Object(s)) = t.get("sparse_attention_config") else {
        return Err(Error::BadMiniMaxConfig);
    };
    flag(s, "use_sparse_attention", true)?;
    says(s, "sparse_score_type", "max")?;
    c.index_heads = int(s, "sparse_num_index_heads")?;
    c.index_dim = int(s, "sparse_index_dim")?;
    c.block = int(s, "sparse_block_size")?;
    c.topk_blocks = int(s, "sparse_topk_blocks")?;
    // init blocks 0 and one local block (the query's own) are what the
    // selection kernels force
    let init = field(s, "sparse_init_block")?;
    if !matches!(init, Value::Number(n) if n.as_i64() == Some(0))
        || int(s, "sparse_local_block")? != 1
    {
        return Err(Error::UnsupportedMiniMaxAttention);
    }
    let mut sparse = [false; MAX_LAYERS];
    let mut moe = [false; MAX_LAYERS];
    let mut no_value = [false; MAX_LAYERS];
    per_layer(s, "sparse_attention_freq", c.layers, &mut sparse)?;
    per_layer(s, "sparse_disable_index_value", c.layers, &mut no_value)?;
    per_layer(t, "moe_layer_freq", c.layers, &mut moe)?;
    for i in 0..c.layers as usize {
        // the index-value branch is off on every sparse layer of the release;
        // dense attention layers are not built
        if !sparse[i] || !no_value[i] {
            return Err(Error::UnsupportedMiniMaxAttention);
        }
        c.layer[i] = Layer {
            sparse: sparse[i],
            moe: moe[i],
        };
    }
    validate(&c)?;
    Ok(c)
}

/// The kernels' shape limits: a head in 32 lanes' registers, four index heads
/// (one a key head), 128-key blocks.
///
/// Upstream: `config.zig:185  pub fn validate`.
///
/// # Errors
/// [`Error::UnsupportedMiniMaxAttention`] or
/// [`Error::UnsupportedMiniMaxExperts`] for a shape outside the kernels.
pub fn validate(c: &Config) -> Result<(), Error> {
    if c.head_dim != 128
        || c.index_dim != 128
        || c.heads % c.kv_heads != 0
        || c.heads / c.kv_heads > 32
        || c.index_heads != c.kv_heads
        || c.index_heads != 4
        || c.rotary == 0
        || c.rotary > c.head_dim
        || c.rotary % 2 != 0
        || c.block != 128
        || c.topk_blocks == 0
        || c.topk_blocks > 32
    {
        return Err(Error::UnsupportedMiniMaxAttention);
    }
    if c.hidden == 0
        || c.hidden % 1024 != 0
        || c.experts == 0
        || c.experts % 8 != 0
        || c.experts > 256
        || c.topk == 0
        || c.topk > 8
        || c.moe_intermediate % 64 != 0
        || c.shared_intermediate % 64 != 0
        || c.dense_intermediate % 64 != 0
    {
        return Err(Error::UnsupportedMiniMaxExperts);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURE: &str = include_str!("../fixtures/config_fixture.json");

    /// Mirrors config.zig:191: the release's shape, three dense layers, every
    /// layer sparse.
    #[test]
    fn the_release_shape_has_dense_layers_and_sparse_attention() {
        let c = parse(FIXTURE.as_bytes()).expect("the release");
        assert_eq!(c.layers, 60);
        assert!(!c.layer[0].moe && !c.layer[2].moe && c.layer[3].moe && c.layer[59].moe);
        assert!(c.layer[0].sparse && c.layer[59].sparse);
        assert_eq!(c.rotary, 64);
        assert_eq!(c.qkv_rows(), 9856);
        assert_eq!(c.blocks(2049), 17);
        assert_eq!(c.routed_scale, 2.0);
    }

    /// Mirrors config.zig:202: the flat converted form, softmax scores, init
    /// blocks, an index-value branch or a dense layer are refused.
    #[test]
    fn the_unsupported_forms_are_refused() {
        let cases: [(&str, &str); 7] = [
            (
                "\"model_type\": \"minimax_m3_vl\"",
                "\"model_type\": \"minimax_m3\"",
            ),
            (
                "\"scoring_func\": \"sigmoid\"",
                "\"scoring_func\": \"softmax\"",
            ),
            ("\"sparse_init_block\": 0", "\"sparse_init_block\": 1"),
            (
                "\"sparse_disable_index_value\": [\n    1,",
                "\"sparse_disable_index_value\": [\n    0,",
            ),
            (
                "\"sparse_attention_freq\": [\n    1,",
                "\"sparse_attention_freq\": [\n    0,",
            ),
            ("\"head_dim\": 128", "\"head_dim\": 96"),
            ("\"num_experts_per_tok\": 4", "\"num_experts_per_tok\": 9"),
        ];
        for (from, to) in cases {
            let bytes = FIXTURE.replace(from, to);
            assert_ne!(bytes, FIXTURE, "{from}");
            assert!(parse(bytes.as_bytes()).is_err(), "{from}");
        }
        // and the exact variants
        let bytes = FIXTURE.replace("\"head_dim\": 128", "\"head_dim\": 96");
        assert!(matches!(
            parse(bytes.as_bytes()),
            Err(Error::UnsupportedMiniMaxAttention)
        ));
        let bytes = FIXTURE.replace("\"num_experts_per_tok\": 4", "\"num_experts_per_tok\": 9");
        assert!(matches!(
            parse(bytes.as_bytes()),
            Err(Error::UnsupportedMiniMaxExperts)
        ));
        let bytes = FIXTURE.replace(
            "\"model_type\": \"minimax_m3_vl\"",
            "\"model_type\": \"minimax_m3\"",
        );
        assert!(matches!(
            parse(bytes.as_bytes()),
            Err(Error::UnsupportedMiniMaxConfig)
        ));
    }
}
