//! Step-5's text model shape from config.json's text_config: per-layer attention kind,
//! rotary span, theta and limits.
//!
//! Port of `zig/src/families/step5/config.zig` (231 lines).

use serde_json::{Map, Value};

pub const MAX_LAYERS: usize = 128;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Kind {
    #[default]
    Sliding,
    Full,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Layer {
    pub kind: Kind,
    pub span: u32,
    pub theta: f32,
    pub limit: f32,
    pub shared_limit: f32,
    pub moe: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadStep5Config,
    UnsupportedStep5Experts,
    UnsupportedStep5Router,
    UnsupportedStep5Attention,
    UnsupportedStep5Indexer,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::BadStep5Config => "BadStep5Config",
            Error::UnsupportedStep5Experts => "UnsupportedStep5Experts",
            Error::UnsupportedStep5Router => "UnsupportedStep5Router",
            Error::UnsupportedStep5Attention => "UnsupportedStep5Attention",
            Error::UnsupportedStep5Indexer => "UnsupportedStep5Indexer",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

type Result<T> = std::result::Result<T, Error>;

#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub hidden: u32,
    pub layers: u32,
    /// MTP layers after the main stack (their per-layer entries follow the main stack's).
    pub mtp: u32,
    pub vocab: u32,
    pub eps: f32,
    pub heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub intermediate: u32,
    pub moe_intermediate: u32,
    pub shared_intermediate: u32,
    pub experts: u32,
    pub topk: u32,
    pub routed_scale: f32,
    pub window: u32,
    /// The sparse indexer: heads (4 a KV group), proxy width, rotary span, regions kept,
    /// tokens a region.
    pub index_heads: u32,
    pub proxy: u32,
    pub index_span: u32,
    pub index_topk: u32,
    pub region: u32,
    pub context: u32,
    pub eos: [u32; 2],
    pub layer: [Layer; MAX_LAYERS],
}

impl Default for Config {
    fn default() -> Config {
        Config {
            hidden: 4096,
            layers: 92,
            mtp: 0,
            vocab: 128896,
            eps: 1e-5,
            heads: 64,
            kv_heads: 4,
            head_dim: 192,
            intermediate: 13824,
            moe_intermediate: 1536,
            shared_intermediate: 1536,
            experts: 352,
            topk: 8,
            routed_scale: 3.0,
            window: 512,
            index_heads: 16,
            proxy: 256,
            index_span: 32,
            index_topk: 512,
            region: 8,
            context: 1_048_576,
            eos: [1, 2],
            layer: [Layer::default(); MAX_LAYERS],
        }
    }
}

impl Config {
    /// Key and value width of one token in one layer.
    #[must_use]
    pub fn kv_width(&self) -> u32 {
        self.kv_heads * self.head_dim
    }

    /// `dir`'s config.json, as `parse` reads it.
    /// Upstream: `config.zig:37  Config.read`.
    pub fn load(dir: &std::path::Path) -> Result<Config> {
        let bytes = std::fs::read_to_string(dir.join("config.json"))
            .map_err(|_| Error::BadStep5Config)?;
        parse(&bytes)
    }
}

fn field<'a>(o: &'a Map<String, Value>, key: &str) -> Result<&'a Value> {
    o.get(key).ok_or(Error::BadStep5Config)
}

fn number(v: &Value) -> Result<f64> {
    v.as_f64().ok_or(Error::BadStep5Config)
}

fn int(o: &Map<String, Value>, key: &str) -> Result<u32> {
    let v = field(o, key)?;
    let n = v.as_i64().ok_or(Error::BadStep5Config)?;
    if n <= 0 || n > i64::from(u32::MAX) {
        return Err(Error::BadStep5Config);
    }
    Ok(n as u32)
}

/// Indexer heads: sparse_indexer_num_heads, provider groups being the KV groups.
fn index_heads(sp: &Map<String, Value>, kv: u32) -> Result<u32> {
    let groups = int(sp, "num_provider_groups")?;
    if groups != kv {
        return Err(Error::UnsupportedStep5Indexer);
    }
    int(sp, "sparse_indexer_num_heads")
}

fn list<'a>(o: &'a Map<String, Value>, key: &str, n: u32) -> Result<&'a [Value]> {
    let v = field(o, key)?;
    let items = v
        .as_array()
        .filter(|a| a.len() >= n as usize)
        .ok_or(Error::BadStep5Config)?;
    Ok(items)
}

/// The router, indexed experts and shared scratch must all admit the same shape.
/// Upstream: `config.zig:78  pub fn validateExperts`.
pub fn validate_experts(c: &Config) -> std::result::Result<(), Error> {
    if c.hidden == 0
        || c.hidden % 64 != 0
        || c.experts == 0
        || c.experts > 512
        || c.experts % 4 != 0
        || c.topk == 0
        || c.topk > c.experts
        || c.topk > 16
        || c.intermediate == 0
        || c.intermediate % 16 != 0
        || c.moe_intermediate == 0
        || c.moe_intermediate % 16 != 0
        || c.shared_intermediate == 0
        || c.shared_intermediate % 16 != 0
        || c.shared_intermediate > c.intermediate
    {
        return Err(Error::UnsupportedStep5Experts);
    }
    Ok(())
}

/// Upstream: `config.zig:84  pub fn parse`.
pub fn parse(bytes: &str) -> Result<Config> {
    let doc: Value = serde_json::from_str(bytes).map_err(|_| Error::BadStep5Config)?;
    let top = doc.as_object().ok_or(Error::BadStep5Config)?;
    let t = match top.get("text_config") {
        Some(v) => v.as_object().ok_or(Error::BadStep5Config)?,
        None => top,
    };
    let mut c = Config {
        hidden: int(t, "hidden_size")?,
        layers: int(t, "num_hidden_layers")?,
        ..Config::default()
    };
    if let Some(v) = t.get("num_nextn_predict_layers") {
        if let Some(n) = v.as_i64() {
            if n > 0 {
                c.mtp = n as u32;
            }
        }
    }
    c.vocab = int(t, "vocab_size")?;
    c.eps = number(field(t, "rms_norm_eps")?)? as f32;
    c.heads = int(t, "num_attention_heads")?;
    c.kv_heads = int(t, "num_attention_groups")?;
    c.head_dim = int(t, "head_dim")?;
    c.intermediate = int(t, "intermediate_size")?;
    c.moe_intermediate = int(t, "moe_intermediate_size")?;
    c.shared_intermediate = int(t, "share_expert_dim")?;
    c.experts = int(t, "moe_num_experts")?;
    c.topk = int(t, "moe_top_k")?;
    c.routed_scale = number(field(t, "moe_router_scaling_factor")?)? as f32;
    c.window = int(t, "sliding_window")?;
    c.context = int(t, "max_position_embeddings")?;
    validate_experts(&c)?;
    if c.layers + c.mtp > MAX_LAYERS as u32
        || c.heads % c.kv_heads != 0
        || c.head_dim % 32 != 0
        || c.head_dim > 256
    {
        return Err(Error::BadStep5Config);
    }
    let norm = field(t, "norm_expert_weight")?;
    if norm.as_bool() != Some(true) {
        return Err(Error::UnsupportedStep5Router);
    }
    let sparse = field(t, "sparse_config")?;
    let sp = sparse.as_object().ok_or(Error::BadStep5Config)?;
    if field(sp, "enabled")?.as_bool() != Some(true) {
        return Err(Error::UnsupportedStep5Attention);
    }
    c.region = int(sp, "region_block_size")?;
    c.index_topk = int(sp, "topk")?;
    c.proxy = int(sp, "proxy_dim")?;
    c.index_span = int(sp, "sparse_indexer_rope_dim")?;
    c.index_heads = index_heads(sp, c.kv_heads)?;
    if c.region != 8
        || c.proxy != 256
        || c.index_heads != 4 * c.kv_heads
        || c.index_span % 2 != 0
        || c.index_span > c.proxy
    {
        return Err(Error::UnsupportedStep5Indexer);
    }
    let eos = field(t, "eos_token_id")?;
    if let Some(items) = eos.as_array() {
        if items.len() == 2 {
            for (e, v) in c.eos.iter_mut().zip(items) {
                *e = v.as_i64().ok_or(Error::BadStep5Config)? as u32;
            }
        }
    }
    let all = c.layers + c.mtp;
    let kinds = list(t, "layer_types", all)?;
    let factors = list(t, "partial_rotary_factors", all)?;
    let thetas = list(t, "rope_theta", all)?;
    let limits = list(t, "swiglu_limits", all)?;
    let shared = list(t, "swiglu_limits_shared", all)?;
    let mut moe = [false; MAX_LAYERS];
    let moe_list = field(t, "moe_layer_list")?
        .as_array()
        .ok_or(Error::BadStep5Config)?;
    for v in moe_list {
        let Some(i) = v.as_i64() else {
            return Err(Error::BadStep5Config);
        };
        if i < 0 || i >= MAX_LAYERS as i64 {
            return Err(Error::BadStep5Config);
        }
        moe[i as usize] = true;
    }
    for i in 0..all as usize {
        let kind_str = kinds[i].as_str().ok_or(Error::BadStep5Config)?;
        let kind = match kind_str {
            "sliding_attention" => Kind::Sliding,
            "full_attention" => Kind::Full,
            _ => return Err(Error::BadStep5Config),
        };
        let factor = number(&factors[i])?;
        if !(0.0..=1.0).contains(&factor) {
            return Err(Error::BadStep5Config);
        }
        let mut span = ((f64::from(c.head_dim) * factor).round()) as u32;
        span -= span % 2;
        c.layer[i] = Layer {
            kind,
            span,
            theta: number(&thetas[i])? as f32,
            limit: number(&limits[i])? as f32,
            shared_limit: number(&shared[i])? as f32,
            moe: moe[i],
        };
    }
    Ok(c)
}

pub const FIXTURE: &str = include_str!("../fixtures/config_fixture.json");

#[cfg(test)]
mod tests {
    use super::*;

    const TEXT: &str = r#"{"text_config": {"hidden_size": 4096, "num_hidden_layers": 4, "vocab_size": 128896, "rms_norm_eps": 1e-05,
 "num_attention_heads": 64, "num_attention_groups": 4, "head_dim": 192, "intermediate_size": 13824,
 "moe_intermediate_size": 1536, "share_expert_dim": 1536, "moe_num_experts": 352, "moe_top_k": 8,
 "moe_router_scaling_factor": 3.0, "sliding_window": 512, "max_position_embeddings": 1048576,
 "norm_expert_weight": true, "eos_token_id": [1, 2], "moe_layer_list": [3],
 "sparse_config": {"enabled": true, "region_block_size": 8, "topk": 512, "proxy_dim": 256, "sparse_indexer_rope_dim": 32,
  "sparse_indexer_num_heads": 16, "num_provider_groups": 4},
 "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
 "partial_rotary_factors": [1.0, 1.0, 1.0, 0.3333333333333333],
 "rope_theta": [10000.0, 10000.0, 10000.0, 10000000.0],
 "swiglu_limits": [7.0, 7.0, 7.0, 7.0], "swiglu_limits_shared": [7.0, 7.0, 7.0, 7.0]}}"#;

    /// Mirrors config.zig:167 "a sliced Step-5 config: kinds, spans, thetas and the dense limit".
    #[test]
    fn a_sliced_step5_config_kinds_spans_thetas_and_dense_limit() {
        let c = parse(TEXT).unwrap();
        assert_eq!(c.layers, 4);
        assert_eq!(c.layer[3].kind, Kind::Full);
        assert_eq!(c.layer[3].span, 64);
        assert_eq!(c.layer[0].span, 192);
        assert!(c.layer[3].moe && !c.layer[2].moe);
        assert_eq!(c.layer[3].theta, 1e7);
        assert_eq!(c.index_topk, 512);
        assert_eq!(c.index_heads, 16);
        assert_eq!(c.kv_width(), 768);
        for bad in ["1.5", "-0.5"] {
            let sliced = TEXT.replace("0.3333333333333333", bad);
            assert_eq!(parse(&sliced), Err(Error::BadStep5Config));
        }
    }

    /// Mirrors config.zig:205 "step5 host: expert geometry is refused by the serialized
    /// config before loading".
    #[test]
    fn expert_geometry_is_refused_before_loading() {
        let cases = [
            ("\"moe_top_k\": 8", "\"moe_top_k\": 17"),
            ("\"moe_top_k\": 8", "\"moe_top_k\": 353"),
            ("\"moe_num_experts\": 352", "\"moe_num_experts\": 4"),
            ("\"moe_num_experts\": 352", "\"moe_num_experts\": 350"),
            ("\"moe_num_experts\": 352", "\"moe_num_experts\": 516"),
            ("\"share_expert_dim\": 1536", "\"share_expert_dim\": 13840"),
        ];
        for (from, to) in cases {
            let bytes = FIXTURE.replace(from, to);
            assert_eq!(parse(&bytes), Err(Error::UnsupportedStep5Experts), "{from}");
        }
    }

    /// Mirrors config.zig:228 "step5 host: expert endpoints and released rotary refusals
    /// stay admitted or refused".
    #[test]
    fn expert_endpoints_and_rotary_refusals() {
        let mut c = Config::default();
        validate_experts(&c).unwrap();
        for experts in [4u32, 512] {
            for topk in [1u32, experts.min(16)] {
                c.experts = experts;
                c.topk = topk;
                validate_experts(&c).unwrap();
            }
        }
        for field in ["hidden", "intermediate", "moe_intermediate", "shared_intermediate"] {
            c = Config::default();
            match field {
                "hidden" => c.hidden += 1,
                "intermediate" => c.intermediate += 1,
                "moe_intermediate" => c.moe_intermediate += 1,
                "shared_intermediate" => c.shared_intermediate += 1,
                _ => unreachable!(),
            }
            assert_eq!(validate_experts(&c), Err(Error::UnsupportedStep5Experts));
        }
        for value in ["1.5", "-0.5"] {
            let bytes = FIXTURE.replace("0.3333333333333333", value);
            assert_eq!(parse(&bytes), Err(Error::BadStep5Config));
        }
    }
}
