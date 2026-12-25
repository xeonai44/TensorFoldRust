//! Flint's shape from config.json: per-layer attention kind (sliding with RoPE,
//! full without), dense or routed MLP.
//!
//! Port of `zig/src/families/flint/config.zig` (164 lines).

use serde_json::{Map, Value};

pub const MAX_LAYERS: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Sliding,
    Full,
}

/// A layer's attention kind, whether it rotates q and k (sliding layers do,
/// full layers are NoPE), and its MLP.
///
/// Upstream: `config.zig:7  pub const Layer`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layer {
    pub kind: Kind,
    pub rope: bool,
    pub moe: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConfigError {
    BadFlintConfig,
    UnsupportedFlintExperts,
    UnsupportedFlintRouter,
    UnsupportedFlintAttention,
}

impl std::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            ConfigError::BadFlintConfig => "BadFlintConfig",
            ConfigError::UnsupportedFlintExperts => "UnsupportedFlintExperts",
            ConfigError::UnsupportedFlintRouter => "UnsupportedFlintRouter",
            ConfigError::UnsupportedFlintAttention => "UnsupportedFlintAttention",
        })
    }
}

impl std::error::Error for ConfigError {}

#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub hidden: u32,
    pub layers: u32,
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
    pub theta: f32,
    /// Keys a sliding row sees: itself and window - 1 before it.
    pub window: u32,
    pub context: u32,
    pub layer: Vec<Layer>,
}

impl Default for Config {
    fn default() -> Config {
        Config {
            hidden: 2048,
            layers: 49,
            vocab: 150144,
            eps: 1e-6,
            heads: 32,
            kv_heads: 4,
            head_dim: 128,
            intermediate: 6144,
            moe_intermediate: 512,
            shared_intermediate: 1024,
            experts: 256,
            topk: 6,
            theta: 10000.0,
            window: 513,
            context: 262144,
            layer: vec![Layer { kind: Kind::Sliding, rope: true, moe: true }; 49],
        }
    }
}

impl Config {
    /// Key and value width of one token in one layer.
    ///
    /// Upstream: `config.zig:37  pub fn kvWidth`.
    #[must_use]
    pub fn kv_width(&self) -> u32 {
        self.kv_heads * self.head_dim
    }
}

fn field<'a>(o: &'a Map<String, Value>, key: &str) -> Result<&'a Value, ConfigError> {
    o.get(key).ok_or(ConfigError::BadFlintConfig)
}

fn number(v: &Value) -> Result<f64, ConfigError> {
    match v {
        Value::Number(n) => n.as_f64().ok_or(ConfigError::BadFlintConfig),
        _ => Err(ConfigError::BadFlintConfig),
    }
}

fn int(o: &Map<String, Value>, key: &str) -> Result<u32, ConfigError> {
    let v = field(o, key)?;
    match v {
        Value::Number(n) => match n.as_i64() {
            Some(i) if i > 0 && i <= i64::from(u32::MAX) => Ok(i as u32),
            _ => Err(ConfigError::BadFlintConfig),
        },
        _ => Err(ConfigError::BadFlintConfig),
    }
}

/// Layer ids listed under `key`, as a set.
fn ids(o: &Map<String, Value>, key: &str) -> Result<[bool; MAX_LAYERS], ConfigError> {
    let mut out = [false; MAX_LAYERS];
    let v = field(o, key)?;
    let Value::Array(items) = v else {
        return Err(ConfigError::BadFlintConfig);
    };
    for x in items {
        let Some(i) = x.as_i64() else {
            return Err(ConfigError::BadFlintConfig);
        };
        if !(0..MAX_LAYERS as i64).contains(&i) {
            return Err(ConfigError::BadFlintConfig);
        }
        out[i as usize] = true;
    }
    Ok(out)
}

/// `key` names `want` where present (absent keys take the release's meaning).
fn says(o: &Map<String, Value>, key: &str, want: &str) -> bool {
    match o.get(key) {
        None => true,
        Some(Value::String(s)) => s == want,
        Some(_) => false,
    }
}

/// The router, indexed experts and shared scratch must all admit the same shape.
///
/// Upstream: `config.zig:83  pub fn validateExperts`.
///
/// # Errors
/// [`ConfigError::UnsupportedFlintExperts`] for an outside shape.
pub fn validate_experts(c: &Config) -> Result<(), ConfigError> {
    if c.hidden == 0
        || c.hidden % 1024 != 0
        || c.experts == 0
        || c.experts > 256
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
        return Err(ConfigError::UnsupportedFlintExperts);
    }
    Ok(())
}

/// Upstream: `config.zig:90  pub fn parse`.
///
/// # Errors
/// [`ConfigError`] naming the refusal.
pub fn parse(bytes: &str) -> Result<Config, ConfigError> {
    let doc: Value = serde_json::from_str(bytes).map_err(|_| ConfigError::BadFlintConfig)?;
    let Value::Object(t) = doc else {
        return Err(ConfigError::BadFlintConfig);
    };
    let mut c = Config {
        hidden: int(&t, "hidden_size")?,
        layers: int(&t, "num_hidden_layers")?,
        vocab: int(&t, "vocab_size")?,
        eps: number(field(&t, "rms_norm_eps")?)? as f32,
        heads: int(&t, "num_attention_heads")?,
        kv_heads: int(&t, "num_key_value_heads")?,
        head_dim: int(&t, "head_dim")?,
        intermediate: int(&t, "intermediate_size")?,
        moe_intermediate: int(&t, "moe_intermediate_size")?,
        shared_intermediate: int(&t, "shared_expert_intermediate_size")?,
        experts: int(&t, "num_experts")?,
        topk: int(&t, "num_experts_per_tok")?,
        window: int(&t, "sliding_window")?,
        context: int(&t, "max_position_embeddings")?,
        theta: number(field(&t, "rope_theta")?)? as f32,
        ..Config::default()
    };
    validate_experts(&c)?;
    // the attention kernels hold a head in four lanes' registers a simdgroup: at most 256 dims, 32 at a time
    if c.layers as usize > MAX_LAYERS
        || c.heads % c.kv_heads != 0
        || c.head_dim % 32 != 0
        || c.head_dim > 256
        || c.window < 2
    {
        return Err(ConfigError::BadFlintConfig);
    }
    // sigmoid scores, top-k renormalized to 1, no score correction bias: the release's router
    match field(&t, "norm_topk_prob")? {
        Value::Bool(true) => {}
        _ => return Err(ConfigError::UnsupportedFlintRouter),
    }
    if !says(&t, "router_score_function", "sigmoid") || !says(&t, "scoring_func", "sigmoid") {
        return Err(ConfigError::UnsupportedFlintRouter);
    }
    if let Some(v) = t.get("router_expert_bias") {
        if v != &Value::Bool(false) {
            return Err(ConfigError::UnsupportedFlintRouter);
        }
    }
    if !says(&t, "softmax_type", "learnable") {
        return Err(ConfigError::UnsupportedFlintAttention);
    }
    if let Some(v) = t.get("tie_word_embeddings") {
        if v != &Value::Bool(false) {
            return Err(ConfigError::BadFlintConfig);
        }
    }
    let kinds = field(&t, "layer_types")?;
    let Value::Array(kinds) = kinds else {
        return Err(ConfigError::BadFlintConfig);
    };
    if kinds.len() != c.layers as usize {
        return Err(ConfigError::BadFlintConfig);
    }
    let nope = ids(&t, "no_rope_layer_indices")?;
    let dense = ids(&t, "mlp_only_layers")?;
    c.layer.clear();
    for (i, k) in kinds.iter().enumerate() {
        let Some(s) = k.as_str() else {
            return Err(ConfigError::BadFlintConfig);
        };
        let kind = match s {
            "sliding_attention" => Kind::Sliding,
            "full_attention" => Kind::Full,
            _ => return Err(ConfigError::BadFlintConfig),
        };
        c.layer.push(Layer {
            kind,
            rope: !nope[i],
            moe: !dense[i],
        });
    }
    Ok(c)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `config.zig:134  test "flint config: the release's kinds, NoPE layers, dense layers and router"`.
    #[test]
    fn flint_config_the_releases_kinds_nope_layers_dense_layers_and_router() {
        let c = parse(include_str!("../fixtures/config_fixture.json")).unwrap();
        assert_eq!(c.layers, 49);
        assert_eq!(c.layer[0].kind, Kind::Full);
        assert!(!c.layer[0].rope && !c.layer[0].moe);
        assert!(c.layer[2].kind == Kind::Sliding && c.layer[2].rope && c.layer[2].moe);
        assert!(c.layer[48].kind == Kind::Full && !c.layer[48].rope);
        assert_eq!(c.window, 513);
        assert_eq!(c.kv_width(), 512);
        let mut full = 0usize;
        for l in &c.layer[..c.layers as usize] {
            full += usize::from(l.kind == Kind::Full);
        }
        assert_eq!(full, 14);
    }

    /// Upstream: `config.zig:148  test "flint config: a softmax router, a score bias or plain softmax attention is refused"`.
    #[test]
    fn flint_config_a_softmax_router_a_score_bias_or_plain_softmax_attention_is_refused() {
        let fixture = include_str!("../fixtures/config_fixture.json");
        let cases = [
            (
                "\"scoring_func\": \"sigmoid\"",
                "\"scoring_func\": \"softmax\"",
                ConfigError::UnsupportedFlintRouter,
            ),
            (
                "\"router_expert_bias\": false",
                "\"router_expert_bias\": true",
                ConfigError::UnsupportedFlintRouter,
            ),
            (
                "\"norm_topk_prob\": true",
                "\"norm_topk_prob\": false",
                ConfigError::UnsupportedFlintRouter,
            ),
            (
                "\"softmax_type\": \"learnable\"",
                "\"softmax_type\": \"vanilla\"",
                ConfigError::UnsupportedFlintAttention,
            ),
            (
                "\"num_experts_per_tok\": 6",
                "\"num_experts_per_tok\": 17",
                ConfigError::UnsupportedFlintExperts,
            ),
            (
                "\"head_dim\": 128",
                "\"head_dim\": 100",
                ConfigError::BadFlintConfig,
            ),
        ];
        for (from, to, err) in cases {
            assert!(fixture.contains(from), "missing fixture text {from}");
            let bytes = fixture.replace(from, to);
            assert_eq!(parse(&bytes), Err(err));
        }
    }

    /// Port-added: unknown attention kinds and wrong layer counts are refused.
    #[test]
    fn port_added_unknown_layer_kinds_and_layer_count_mismatch_are_refused() {
        let fixture = include_str!("../fixtures/config_fixture.json");
        let bad = fixture.replace("\"sliding_attention\"", "\"linear_attention\"");
        assert_eq!(parse(&bad), Err(ConfigError::BadFlintConfig));
        let short = fixture.replace("\"num_hidden_layers\": 49", "\"num_hidden_layers\": 48");
        assert_eq!(parse(&short), Err(ConfigError::BadFlintConfig));
    }
}
