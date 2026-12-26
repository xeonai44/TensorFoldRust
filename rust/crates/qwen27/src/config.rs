//! Dense Qwen text shapes, layer schedule, rotary metadata and ordered
//! checkpoint EOS ids.
//!
//! Port of `zig/src/families/qwen27/config.zig` (304 lines).

use serde_json::{Map, Value};

/// The layer kinds (upstream config.zig:5  Kind).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Linear,
    Attention,
}

pub const MAX_LAYERS: usize = 128;
pub const MAX_EOS: usize = 8;

/// Why a config refused (upstream's error set over config.zig).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    BadConfig,
    NotQwenDense,
    TiedEmbeddingHead,
    UnsupportedAttentionGate,
    UnsupportedActivation,
    UnsupportedMrope,
    UnsupportedLayer,
    BadEos,
    TooManyEos,
    MissingEos,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Error::BadConfig => "bad config",
            Error::NotQwenDense => "the model is not a dense Qwen text model",
            Error::TiedEmbeddingHead => "tied embedding heads are unsupported",
            Error::UnsupportedAttentionGate => "the attention gate is unsupported",
            Error::UnsupportedActivation => "the activation contract is unsupported",
            Error::UnsupportedMrope => "only interleaved mrope is supported",
            Error::UnsupportedLayer => "an unsupported layer type",
            Error::BadEos => "an EOS id past the vocabulary",
            Error::TooManyEos => "too many EOS ids",
            Error::MissingEos => "no EOS id",
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for Error {}

/// The text config (upstream config.zig:9  Config).
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub hidden: usize,
    pub intermediate: usize,
    pub layers: usize,
    pub vocab: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub k_heads: usize,
    pub v_heads: usize,
    pub dk: usize,
    pub dv: usize,
    pub conv_kernel: usize,
    pub eps: f32,
    pub rope_dims: usize,
    pub rope_theta: f64,
    pub mrope_section: [usize; 3],
    pub kinds: Vec<Kind>,
    pub eos: Vec<u32>,
    pub max_position: usize,
    pub mrope_interleaved: bool,
    /// Tensor-parallel rank and world (one Mac: 0/1).
    pub rank: u32,
    pub ranks: u32,
    pub split_attention: bool,
    pub looped: bool,
    /// Routed experts (MoE), their picks and width; 0: dense MLP.
    pub experts: usize,
    pub top_k: usize,
    pub moe_intermediate: usize,
    pub renorm: bool,
    /// The head is the embedding.
    pub tied_head: bool,
}

impl Default for Config {
    /// The 27B defaults (upstream config.zig's fields have no defaults; the
    /// GDN contract tests construct the target's own shape — the port names
    /// the construction).
    fn default() -> Config {
        Config {
            hidden: 5120,
            intermediate: 17408,
            layers: 64,
            vocab: 248320,
            heads: 24,
            kv_heads: 4,
            head_dim: 256,
            k_heads: 16,
            v_heads: 48,
            dk: 128,
            dv: 128,
            conv_kernel: 4,
            eps: 1e-6,
            rope_dims: 64,
            rope_theta: 1e7,
            mrope_section: [11, 11, 10],
            kinds: vec![Kind::Linear; MAX_LAYERS],
            eos: Vec::new(),
            max_position: 262_144,
            mrope_interleaved: true,
            rank: 0,
            ranks: 1,
            split_attention: false,
            looped: false,
            experts: 0,
            top_k: 0,
            moe_intermediate: 0,
            renorm: false,
            tied_head: false,
        }
    }
}

impl Config {
    /// The target's own defaults with the dims overridden (the GDN tests'
    /// construction).
    #[allow(clippy::too_many_arguments)]
    pub fn default_with(
        hidden: usize,
        intermediate: usize,
        layers: usize,
        vocab: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        k_heads: usize,
        v_heads: usize,
        dk: usize,
        dv: usize,
        conv_kernel: usize,
    ) -> Config {
        Config {
            hidden,
            intermediate,
            layers,
            vocab,
            heads,
            kv_heads,
            head_dim,
            k_heads,
            v_heads,
            dk,
            dv,
            conv_kernel,
            ..Default::default()
        }
    }

    pub fn kind(&self, layer: usize) -> Kind {
        self.kinds[layer]
    }

    /// 2 * heads * head_dim (upstream config.zig:34  qDim).
    pub fn q_dim(&self) -> usize {
        2 * self.heads * self.head_dim
    }

    /// kv_heads * head_dim (upstream config.zig:37  kvDim).
    pub fn kv_dim(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    /// v_heads * dv (upstream config.zig:40  gdnValueDim).
    pub fn gdn_value_dim(&self) -> usize {
        self.v_heads * self.dv
    }

    /// 2 * k_heads * dk + v_heads * dv (upstream config.zig:43  gdnQkvDim).
    pub fn gdn_qkv_dim(&self) -> usize {
        2 * self.k_heads * self.dk + self.gdn_value_dim()
    }

    pub fn is_eos(&self, token: u32) -> bool {
        self.eos.contains(&token)
    }
}

fn object(v: &Value) -> Result<&Map<String, Value>, Error> {
    v.as_object().ok_or(Error::BadConfig)
}

/// The object view the affine block rides (upstream reuses config.object).
pub fn object_of(v: &Value) -> Result<&Map<String, Value>, Error> {
    object(v)
}

fn integer(v: &Value, zero: bool) -> Result<usize, Error> {
    let Some(i) = v.as_i64() else {
        return Err(Error::BadConfig);
    };
    if i < 0 || (!zero && i == 0) || i > u32::MAX as i64 {
        return Err(Error::BadConfig);
    }
    Ok(i as usize)
}

fn required(o: &Map<String, Value>, key: &str) -> Result<usize, Error> {
    integer(o.get(key).ok_or(Error::BadConfig)?, false)
}

fn number(v: &Value) -> Result<f64, Error> {
    let n = if let Some(i) = v.as_i64() {
        i as f64
    } else if let Some(f) = v.as_f64() {
        f
    } else {
        return Err(Error::BadConfig);
    };
    if n.is_finite() {
        Ok(n)
    } else {
        Err(Error::BadConfig)
    }
}

fn optional(o: &Map<String, Value>, key: &str, fallback: f64) -> Result<f64, Error> {
    let Some(v) = o.get(key) else {
        return Ok(fallback);
    };
    if v.is_null() {
        return Ok(fallback);
    }
    number(v)
}

fn flag(v: Option<&Value>) -> Result<bool, Error> {
    let Some(v) = v else {
        return Ok(false);
    };
    v.as_bool().ok_or(Error::BadConfig)
}

/// The EOS ids in order, merged from config and generation_config
/// (upstream config.zig:110  eos).
fn push_eos(c: &mut Config, v: &Value) -> Result<(), Error> {
    if v.is_null() {
        return Ok(());
    }
    if let Some(a) = v.as_array() {
        for id in a {
            push_eos(c, id)?;
        }
        return Ok(());
    }
    let id = integer(v, true)? as u32;
    if id >= c.vocab as u32 {
        return Err(Error::BadEos);
    }
    if c.is_eos(id) {
        return Ok(());
    }
    if c.eos.len() == MAX_EOS {
        return Err(Error::TooManyEos);
    }
    c.eos.push(id);
    Ok(())
}

/// The shape products must not overflow (upstream config.zig:126
/// shapeProducts).
fn shape_products(c: &Config) -> Result<(), Error> {
    let q = c.heads.checked_mul(c.head_dim).ok_or(Error::BadConfig)?;
    q.checked_mul(2).ok_or(Error::BadConfig)?;
    c.kv_heads.checked_mul(c.head_dim).ok_or(Error::BadConfig)?;
    let k = c.k_heads.checked_mul(c.dk).ok_or(Error::BadConfig)?;
    let v = c.v_heads.checked_mul(c.dv).ok_or(Error::BadConfig)?;
    let conv = k
        .checked_mul(2)
        .and_then(|k| k.checked_add(v))
        .ok_or(Error::BadConfig)?;
    conv.checked_mul(c.conv_kernel).ok_or(Error::BadConfig)?;
    v.checked_mul(c.dk)
        .and_then(|v| v.checked_mul(4))
        .ok_or(Error::BadConfig)?;
    c.hidden.checked_mul(c.intermediate).ok_or(Error::BadConfig)?;
    c.hidden.checked_mul(c.vocab).ok_or(Error::BadConfig)?;
    Ok(())
}

/// The text config from config.json's text_config and generation.json's EOS
/// (upstream config.zig:141  parse; unknown or vision fields are ignored).
pub fn parse(json: &[u8], generation: Option<&[u8]>) -> Result<Config, Error> {
    let root: Value = serde_json::from_slice(json).map_err(|_| Error::BadConfig)?;
    let root = object(&root)?;
    let t = match root.get("text_config") {
        Some(v) => object(v)?,
        None => root,
    };
    let model = t
        .get("model_type")
        .or_else(|| root.get("model_type"))
        .ok_or(Error::BadConfig)?;
    let model = model.as_str().ok_or(Error::NotQwenDense)?;
    if model != "qwen3_5" && model != "qwen3_5_text" {
        return Err(Error::NotQwenDense);
    }
    if let Some(v) = t.get("num_experts") {
        if integer(v, true)? != 0 {
            return Err(Error::NotQwenDense);
        }
    }
    if flag(root.get("tie_word_embeddings"))? || flag(t.get("tie_word_embeddings"))? {
        return Err(Error::TiedEmbeddingHead);
    }
    if let Some(v) = t.get("attn_output_gate") {
        if v != &Value::Bool(true) {
            return Err(Error::UnsupportedAttentionGate);
        }
    }
    for (key, want) in [
        ("hidden_act", "silu"),
        ("output_gate_type", "swish"),
        ("linear_attn_state_dtype", "float32"),
    ] {
        if let Some(v) = t.get(key) {
            if v.as_str() != Some(want) {
                return Err(Error::UnsupportedActivation);
            }
        }
    }
    let heads = required(t, "num_attention_heads")?;
    let hidden = required(t, "hidden_size")?;
    let head_dim = match t.get("head_dim") {
        Some(v) if v.is_null() || v.as_i64() == Some(0) => hidden / heads,
        Some(v) => integer(v, false)?,
        None => hidden / heads,
    };
    let rope = match t.get("rope_parameters") {
        Some(v) if !v.is_null() => Some(object(v)?),
        _ => None,
    };
    let factor = match rope {
        Some(r) => optional(r, "partial_rotary_factor", optional(t, "partial_rotary_factor", 0.25)?)?,
        None => optional(t, "partial_rotary_factor", 0.25)?,
    };
    if factor <= 0.0 || factor > 1.0 {
        return Err(Error::BadConfig);
    }
    let mut c = Config {
        hidden,
        intermediate: required(t, "intermediate_size")?,
        layers: required(t, "num_hidden_layers")?,
        vocab: required(t, "vocab_size")?,
        heads,
        kv_heads: required(t, "num_key_value_heads")?,
        head_dim,
        k_heads: required(t, "linear_num_key_heads")?,
        v_heads: required(t, "linear_num_value_heads")?,
        dk: required(t, "linear_key_head_dim")?,
        dv: required(t, "linear_value_head_dim")?,
        conv_kernel: required(t, "linear_conv_kernel_dim")?,
        eps: optional(t, "rms_norm_eps", 1e-6)? as f32,
        rope_dims: (head_dim as f64 * factor) as usize,
        rope_theta: match rope {
            Some(r) => optional(r, "rope_theta", optional(t, "rope_theta", 10_000_000.0)?)?,
            None => optional(t, "rope_theta", 10_000_000.0)?,
        },
        mrope_section: [11, 11, 10],
        kinds: vec![Kind::Linear; MAX_LAYERS],
        eos: Vec::new(),
        max_position: 262_144,
        mrope_interleaved: true,
        rank: 0,
        ranks: 1,
        split_attention: false,
        looped: false,
        experts: 0,
        top_k: 0,
        moe_intermediate: 0,
        renorm: false,
        tied_head: false,
    };
    if let Some(v) = t.get("max_position_embeddings") {
        c.max_position = integer(v, false)?;
    }
    if let Some(r) = rope {
        if let Some(v) = r.get("mrope_interleaved") {
            if v != &Value::Bool(true) {
                return Err(Error::UnsupportedMrope);
            }
            c.mrope_interleaved = v.as_bool().unwrap_or(true);
        }
    }
    if c.layers > MAX_LAYERS || c.head_dim == 0 || c.heads % c.kv_heads != 0 || c.v_heads % c.k_heads != 0 {
        return Err(Error::BadConfig);
    }
    if !c.eps.is_finite() || c.eps <= 0.0 || c.rope_theta <= 0.0 || c.rope_dims == 0 || c.rope_dims % 2 != 0 {
        return Err(Error::BadConfig);
    }
    if let Some(r) = rope {
        if let Some(v) = r.get("mrope_section") {
            let Some(a) = v.as_array() else {
                return Err(Error::BadConfig);
            };
            if a.len() != 3 {
                return Err(Error::BadConfig);
            }
            for (i, x) in a.iter().enumerate() {
                c.mrope_section[i] = integer(x, true)?;
            }
        }
    }
    if let Some(v) = t.get("layer_types") {
        let Some(a) = v.as_array() else {
            return Err(Error::BadConfig);
        };
        if a.len() != c.layers {
            return Err(Error::BadConfig);
        }
        for (i, x) in a.iter().enumerate() {
            let Some(s) = x.as_str() else {
                return Err(Error::BadConfig);
            };
            c.kinds[i] = if s == "linear_attention" {
                Kind::Linear
            } else if s == "full_attention" {
                Kind::Attention
            } else {
                return Err(Error::UnsupportedLayer);
            };
        }
    } else {
        let interval = match t.get("full_attention_interval") {
            Some(v) => integer(v, false)?,
            None => 4,
        };
        for (i, k) in c.kinds.iter_mut().enumerate().take(c.layers) {
            *k = if (i + 1) % interval == 0 {
                Kind::Attention
            } else {
                Kind::Linear
            };
        }
    }
    if let Some(v) = root.get("eos_token_id").or_else(|| t.get("eos_token_id")) {
        push_eos(&mut c, v)?;
    }
    if let Some(g) = generation {
        let g: Value = serde_json::from_slice(g).map_err(|_| Error::BadConfig)?;
        if let Some(v) = object(&g)?.get("eos_token_id") {
            push_eos(&mut c, v)?;
        }
    }
    if c.eos.is_empty() {
        return Err(Error::MissingEos);
    }
    shape_products(&c)?;
    Ok(c)
}

/// The fixture the tests ride (upstream config.zig's `fixture`).
pub const FIXTURE: &str = r#"{"model_type":"qwen3_5","hidden_size":64,"intermediate_size":128,"num_hidden_layers":4,
"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"vocab_size":97,
"linear_num_key_heads":2,"linear_num_value_heads":4,"linear_key_head_dim":16,
"linear_value_head_dim":16,"linear_conv_kernel_dim":4,"eos_token_id":[2,11]}"#;

/// The fixture with one key replaced (upstream's `edit`).
#[cfg(test)]
pub(crate) fn edit(key: &str, value: &Value) -> String {
    let mut p: Value = serde_json::from_str(FIXTURE).unwrap();
    p.as_object_mut().unwrap().insert(key.to_string(), value.clone());
    p.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Flat config preserves dimensions and interval schedule (upstream's
    /// first test).
    #[test]
    fn the_flat_config_preserves_dimensions_and_interval() {
        let c = parse(FIXTURE.as_bytes(), None).unwrap();
        assert_eq!(128, c.q_dim());
        assert_eq!(32, c.kv_dim());
        assert_eq!(128, c.gdn_qkv_dim());
        assert_eq!(Kind::Linear, c.kind(0));
        assert_eq!(Kind::Attention, c.kind(3));
    }

    /// Nested config merges generation EOS in stable order (upstream's
    /// second test).
    #[test]
    fn the_nested_config_merges_generation_eos_in_order() {
        let text = format!(
            "{{\"model_type\":\"qwen3_5\",\"eos_token_id\":[11,2],\"text_config\":{}}}",
            FIXTURE
        );
        let c = parse(text.as_bytes(), Some(br#"{"eos_token_id":[2,3,11]}"#)).unwrap();
        assert_eq!(&[11u32, 2, 3], &c.eos[..]);
        assert!(c.is_eos(3) && !c.is_eos(4));
    }

    /// Explicit layer types preserve their order (upstream's third test).
    #[test]
    fn the_explicit_layer_types_preserve_their_order() {
        let json = edit(
            "layer_types",
            &Value::Array(vec![
                Value::String("full_attention".into()),
                Value::String("linear_attention".into()),
                Value::String("full_attention".into()),
                Value::String("linear_attention".into()),
            ]),
        );
        let c = parse(json.as_bytes(), None).unwrap();
        assert_eq!(
            &[Kind::Attention, Kind::Linear, Kind::Attention, Kind::Linear],
            &c.kinds[..4]
        );
    }

    /// Rope parameters preserve precision and section metadata (upstream's
    /// fourth test).
    #[test]
    fn the_rope_parameters_preserve_precision() {
        let rope = serde_json::json!({"rope_theta":1234567.25,"partial_rotary_factor":0.5,"mrope_section":[2,1,1]});
        let json = edit("rope_parameters", &rope);
        let c = parse(json.as_bytes(), None).unwrap();
        assert_eq!(1234567.25, c.rope_theta);
        assert_eq!(8, c.rope_dims);
        assert_eq!(&[2usize, 1, 1], &c.mrope_section);
    }

    /// Dense config refuses MoE and tied embedding heads (upstream's fifth
    /// test).
    #[test]
    fn the_dense_config_refuses_moe_and_tied_heads() {
        let moe = edit("num_experts", &serde_json::json!(8));
        assert!(matches!(parse(moe.as_bytes(), None), Err(Error::NotQwenDense)));
        let tied = edit("tie_word_embeddings", &Value::Bool(true));
        assert!(matches!(parse(tied.as_bytes(), None), Err(Error::TiedEmbeddingHead)));
    }

    /// Invalid scalar shapes and types fail without a cast trap (upstream's
    /// sixth test).
    #[test]
    fn the_invalid_scalars_refuse() {
        for v in [-1i64, 0, 4294967296] {
            let json = edit("hidden_size", &Value::Number(v.into()));
            assert!(matches!(parse(json.as_bytes(), None), Err(Error::BadConfig)), "{v}");
        }
        let json = edit("hidden_size", &Value::Bool(true));
        assert!(matches!(parse(json.as_bytes(), None), Err(Error::BadConfig)));
        let json = edit("num_hidden_layers", &Value::Number(129.into()));
        assert!(matches!(parse(json.as_bytes(), None), Err(Error::BadConfig)));
    }

    /// Missing and out of vocabulary EOS fail (upstream's seventh test).
    #[test]
    fn the_eos_rules_pin() {
        let missing = edit("eos_token_id", &Value::Null);
        assert!(matches!(parse(missing.as_bytes(), None), Err(Error::MissingEos)));
        let c = parse(missing.as_bytes(), Some(br#"{"eos_token_id":7}"#)).unwrap();
        assert!(c.is_eos(7));
        let wrong = edit("eos_token_id", &Value::Number(97.into()));
        assert!(matches!(parse(wrong.as_bytes(), None), Err(Error::BadEos)));
    }

    /// Malformed layer and rope metadata fail (upstream's eighth test).
    #[test]
    fn the_malformed_layer_and_rope_refuse() {
        let layers = edit("layer_types", &Value::Bool(true));
        assert!(matches!(parse(layers.as_bytes(), None), Err(Error::BadConfig)));
        let rope = edit("partial_rotary_factor", &serde_json::json!(2.0));
        assert!(matches!(parse(rope.as_bytes(), None), Err(Error::BadConfig)));
        assert!(matches!(parse(b"[]", None), Err(Error::BadConfig)));
    }

    /// Head grouping requires complete key and value groups (upstream's
    /// ninth test).
    #[test]
    fn the_head_grouping_requires_complete_groups() {
        let attention = edit("num_key_value_heads", &Value::Number(3.into()));
        assert!(matches!(parse(attention.as_bytes(), None), Err(Error::BadConfig)));
        let gdn = edit("linear_num_value_heads", &Value::Number(3.into()));
        assert!(matches!(parse(gdn.as_bytes(), None), Err(Error::BadConfig)));
    }

    /// Text execution refuses unsupported gates and activation contracts
    /// (upstream's tenth test).
    #[test]
    fn the_gates_and_activations_refuse() {
        let gate = edit("attn_output_gate", &Value::Bool(false));
        assert!(matches!(parse(gate.as_bytes(), None), Err(Error::UnsupportedAttentionGate)));
        let act = edit("output_gate_type", &Value::String("sigmoid".into()));
        assert!(matches!(parse(act.as_bytes(), None), Err(Error::UnsupportedActivation)));
    }
}
