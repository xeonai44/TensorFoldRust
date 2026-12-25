//! Native Ergo (1.1T MXFP4) architecture config and synthetic-only validation
//! (#5951).
//!
//! Port of `zig/src/families/ergo/config.zig` (124 lines).

use serde_json::Value;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    pub hidden: u32,
    pub layers: u32,
    pub vocab: u32,
    pub max_pos: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub local_window: u32,
    pub global_every_n: u32,
    pub rope_theta: f64,
    pub rms_norm_eps: f32,
    pub num_dense_blocks: u32,
    pub dense_inter: u32,
    pub shared_inter: u32,
    pub moe_inter: u32,
    pub experts: u32,
    pub topk: u32,
    pub routed_scaling: f32,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            hidden: 8192,
            layers: 64,
            vocab: 262_144,
            max_pos: 1_048_576,
            heads: 64,
            kv_heads: 8,
            head_dim: 128,
            local_window: 512,
            global_every_n: 4,
            rope_theta: 1_000_000.0,
            rms_norm_eps: 1e-12,
            num_dense_blocks: 1,
            dense_inter: 32768,
            shared_inter: 4096,
            moe_inter: 4096,
            experts: 256,
            topk: 8,
            routed_scaling: 2.828_427,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadErgoConfig,
    UnsupportedModelType,
    BadErgoHidden,
    BadErgoGeometry,
    BadErgoHeads,
    BadErgoHeadDim,
    BadErgoWindow,
    BadErgoExperts,
    BadErgoTopk,
    BadErgoIntermediate,
    BadErgoDenseBlocks,
    BadErgoHyperparams,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::BadErgoConfig => "BadErgoConfig",
            Error::UnsupportedModelType => "UnsupportedModelType",
            Error::BadErgoHidden => "BadErgoHidden",
            Error::BadErgoGeometry => "BadErgoGeometry",
            Error::BadErgoHeads => "BadErgoHeads",
            Error::BadErgoHeadDim => "BadErgoHeadDim",
            Error::BadErgoWindow => "BadErgoWindow",
            Error::BadErgoExperts => "BadErgoExperts",
            Error::BadErgoTopk => "BadErgoTopk",
            Error::BadErgoIntermediate => "BadErgoIntermediate",
            Error::BadErgoDenseBlocks => "BadErgoDenseBlocks",
            Error::BadErgoHyperparams => "BadErgoHyperparams",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

impl Config {
    /// Upstream: `config.zig  pub fn isLocalLayer`.
    #[must_use]
    pub fn is_local_layer(&self, layer: u32) -> bool {
        (layer + 1) % self.global_every_n != 0
    }

    /// Upstream: `config.zig  pub fn isMoeLayer`.
    #[must_use]
    pub fn is_moe_layer(&self, layer: u32) -> bool {
        layer >= self.num_dense_blocks
    }

    /// Upstream: `config.zig  pub fn validate`.
    pub fn validate(&self) -> Result<(), Error> {
        if self.hidden == 0 || self.hidden % 128 != 0 {
            return Err(Error::BadErgoHidden);
        }
        if self.layers == 0 || self.vocab == 0 || self.max_pos == 0 {
            return Err(Error::BadErgoGeometry);
        }
        if self.heads == 0 || self.kv_heads == 0 || self.heads % self.kv_heads != 0 {
            return Err(Error::BadErgoHeads);
        }
        if self.head_dim == 0 || self.head_dim % 32 != 0 {
            return Err(Error::BadErgoHeadDim);
        }
        if self.local_window == 0 || self.global_every_n == 0 {
            return Err(Error::BadErgoWindow);
        }
        if self.experts == 0 || !self.experts.is_power_of_two() {
            return Err(Error::BadErgoExperts);
        }
        if self.topk == 0 || self.topk > self.experts {
            return Err(Error::BadErgoTopk);
        }
        if self.moe_inter == 0 || self.moe_inter % 64 != 0 {
            return Err(Error::BadErgoIntermediate);
        }
        if self.dense_inter == 0 || self.dense_inter % 64 != 0 {
            return Err(Error::BadErgoIntermediate);
        }
        if self.shared_inter == 0 || self.shared_inter % 64 != 0 {
            return Err(Error::BadErgoIntermediate);
        }
        if self.num_dense_blocks > self.layers {
            return Err(Error::BadErgoDenseBlocks);
        }
        if self.rms_norm_eps.is_nan()
            || self.rms_norm_eps <= 0.0
            || self.rope_theta.is_nan()
            || self.rope_theta <= 0.0
            || self.routed_scaling.is_nan()
            || self.routed_scaling <= 0.0
        {
            return Err(Error::BadErgoHyperparams);
        }
        Ok(())
    }

    /// Estimated checkpoint weight footprint in bytes (MXFP4 experts + BF16 attention/shared/embed).
    ///
    /// Upstream: `config.zig  pub fn estimatedWeightBytes`.
    #[must_use]
    pub fn estimated_weight_bytes(&self) -> u64 {
        let moe_layers = u64::from(self.layers - self.num_dense_blocks);
        let expert_elems = 2 * u64::from(self.moe_inter) * u64::from(self.hidden);
        let mxfp4_bytes = moe_layers
            * u64::from(self.experts)
            * (expert_elems / 2 + expert_elems / 32);
        let attn_elems = u64::from(self.layers)
            * (2 * u64::from(self.heads) * u64::from(self.head_dim) * u64::from(self.hidden)
                + 2 * u64::from(self.kv_heads) * u64::from(self.head_dim) * u64::from(self.hidden));
        let shared_elems = moe_layers
            * 2
            * u64::from(self.shared_inter)
            * u64::from(self.hidden)
            + u64::from(self.num_dense_blocks)
                * 2
                * u64::from(self.dense_inter)
                * u64::from(self.hidden);
        let embed_elems = 2 * u64::from(self.vocab) * u64::from(self.hidden);
        mxfp4_bytes + (attn_elems + shared_elems + embed_elems) * 2
    }

    /// Parse and validate an ErgoForCausalLM config.json.
    ///
    /// Upstream: `config.zig  pub fn parseJson`.
    pub fn parse_json(text: &str) -> Result<Config, Error> {
        let doc: Value = serde_json::from_str(text).map_err(|_| Error::BadErgoConfig)?;
        let obj = doc.as_object().ok_or(Error::BadErgoConfig)?;
        let mtype = obj.get("model_type").ok_or(Error::UnsupportedModelType)?;
        if mtype.as_str() != Some("ergo") {
            return Err(Error::UnsupportedModelType);
        }
        let mut c = Config::default();
        if let Some(v) = obj.get("hidden_size") {
            c.hidden = as_u32(v)?;
        }
        if let Some(v) = obj.get("num_hidden_layers") {
            c.layers = as_u32(v)?;
        }
        if let Some(v) = obj.get("vocab_size") {
            c.vocab = as_u32(v)?;
        }
        if let Some(v) = obj.get("max_position_embeddings") {
            c.max_pos = as_u32(v)?;
        }
        if let Some(v) = obj.get("num_attention_heads") {
            c.heads = as_u32(v)?;
        }
        if let Some(v) = obj.get("num_key_value_heads") {
            c.kv_heads = as_u32(v)?;
        }
        if let Some(v) = obj.get("head_dim") {
            c.head_dim = as_u32(v)?;
        }
        if let Some(v) = obj.get("local_attention_window") {
            c.local_window = as_u32(v)?;
        }
        if let Some(v) = obj.get("global_attention_every_n_layers") {
            c.global_every_n = as_u32(v)?;
        }
        if let Some(v) = obj.get("first_dense_intermediate_size") {
            c.dense_inter = as_u32(v)?;
        }
        if let Some(v) = obj.get("intermediate_size") {
            c.shared_inter = as_u32(v)?;
        }
        if let Some(v) = obj.get("moe_intermediate_size") {
            c.moe_inter = as_u32(v)?;
        }
        if let Some(v) = obj.get("num_experts") {
            c.experts = as_u32(v)?;
        }
        if let Some(v) = obj.get("num_experts_per_tok") {
            c.topk = as_u32(v)?;
        }
        if let Some(v) = obj.get("num_dense_blocks") {
            c.num_dense_blocks = as_u32(v)?;
        }
        if let Some(v) = obj.get("rope_theta") {
            c.rope_theta = as_f64(v)?;
        }
        if let Some(v) = obj.get("rms_norm_eps") {
            c.rms_norm_eps = as_f64(v)? as f32;
        }
        if let Some(v) = obj.get("routed_scaling_factor") {
            c.routed_scaling = as_f64(v)? as f32;
        }
        c.validate()?;
        Ok(c)
    }
}

fn as_u32(v: &Value) -> Result<u32, Error> {
    let Some(n) = v.as_i64() else {
        return Err(Error::BadErgoConfig);
    };
    if !(0..=i64::from(u32::MAX)).contains(&n) {
        return Err(Error::BadErgoConfig);
    }
    Ok(n as u32)
}

fn as_f64(v: &Value) -> Result<f64, Error> {
    match v {
        Value::Number(n) => n.as_f64().ok_or(Error::BadErgoConfig),
        _ => Err(Error::BadErgoConfig),
    }
}

/// Synthetic-only sample config: written here, not read from a published checkpoint.
pub const SYNTHETIC_SAMPLE: &str = r#"{"model_type":"ergo","hidden_size":8192,"num_hidden_layers":64,"vocab_size":262144,
"max_position_embeddings":1048576,"num_attention_heads":64,"num_key_value_heads":8,
"head_dim":128,"local_attention_window":512,"global_attention_every_n_layers":4,
"first_dense_intermediate_size":32768,"intermediate_size":4096,"moe_intermediate_size":4096,
"num_experts":256,"num_experts_per_tok":8,"num_dense_blocks":1}"#;
