//! Llama (model_type llama) admission: dense GQA, 128-wide heads, default
//! RoPE; `qualified` checkpoints only.
//!
//! Port of `zig/src/families/llama/config.zig` (538 lines).

use serde_json::{Map, Value};

pub const HEAD_DIM: usize = 128;
pub const MAX_LAYERS: usize = 128;
pub const MAX_EOS: usize = 4;
/// Query heads a key head at most: a decode attention threadgroup holds a
/// simdgroup each.
pub const MAX_GROUP: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadLlamaConfig,
    BadLlamaContext,
    BadLlamaEos,
    UnsupportedLlamaGeometry,
    UnsupportedLlamaRotary,
    UnsupportedLlamaPrecision,
    UnqualifiedLlamaCheckpoint,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadLlamaConfig => "BadLlamaConfig",
            Error::BadLlamaContext => "BadLlamaContext",
            Error::BadLlamaEos => "BadLlamaEos",
            Error::UnsupportedLlamaGeometry => "UnsupportedLlamaGeometry",
            Error::UnsupportedLlamaRotary => "UnsupportedLlamaRotary",
            Error::UnsupportedLlamaPrecision => "UnsupportedLlamaPrecision",
            Error::UnqualifiedLlamaCheckpoint => "UnqualifiedLlamaCheckpoint",
        })
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

/// What a qualified checkpoint was checked for: served on its own, or
/// drafting for a served one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Served,
    Drafter,
}

/// The projections' storage: bf16, compressed-tensors int4 g32, or TFQ5
/// (1.5..5.0 bpw Gaussian Trellis).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Weights {
    Bf16,
    Int4G32,
    Tfq5,
}

/// Smooth Llama-3 RoPE scaling parameters (HF `rope_type: "llama3"`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Llama3Rope {
    pub factor: f64,
    pub low_freq_factor: f64,
    pub high_freq_factor: f64,
    pub original_max_position_embeddings: f64,
}

/// Admission record for any geometry-validated TFQ5 dense Llama or Qwen2
/// checkpoint.
pub const TFQ5_QUALIFIED: Qualified = Qualified {
    name: "TFQ5-Dense",
    role: Role::Served,
    weights: Weights::Tfq5,
    drafted: false,
    hidden: 0,
    intermediate: 0,
    layers: 0,
    heads: 0,
    kv_heads: 0,
    vocab: 0,
    theta: 0.0,
    context: 0,
};

/// A checkpoint checked on the device, by the geometry and weights its config
/// names.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Qualified {
    pub name: &'static str,
    pub role: Role,
    pub weights: Weights,
    /// served with --drafter: its drafts were measured to pay on the device;
    /// otherwise refused by name
    pub drafted: bool,
    pub hidden: usize,
    pub intermediate: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub vocab: usize,
    pub theta: f64,
    pub context: usize,
}

/// The checkpoints the family serves; another `llama` checkpoint is refused
/// until it has been checked the same way.
pub const QUALIFIED: [Qualified; 3] = [
    Qualified {
        name: "Nanbeige4.3-33B",
        role: Role::Served,
        weights: Weights::Bf16,
        drafted: true,
        hidden: 7168,
        intermediate: 22016,
        layers: 52,
        heads: 56,
        kv_heads: 8,
        vocab: 166912,
        theta: 120000000.0,
        context: 524288,
    },
    Qualified {
        name: "Nanbeige4.3-33B-INT4",
        role: Role::Served,
        weights: Weights::Int4G32,
        drafted: false,
        hidden: 7168,
        intermediate: 22016,
        layers: 52,
        heads: 56,
        kv_heads: 8,
        vocab: 166912,
        theta: 120000000.0,
        context: 524288,
    },
    // its drafts are checked by the served model's windows, its own logits not
    // against HF
    Qualified {
        name: "Nanbeige4.1-3B",
        role: Role::Drafter,
        weights: Weights::Bf16,
        drafted: false,
        hidden: 2560,
        intermediate: 10496,
        layers: 32,
        heads: 20,
        kv_heads: 4,
        vocab: 166144,
        theta: 70000000.0,
        context: 262144,
    },
];

/// Weights a group of the int4 projections: one bf16 scale and one 4-bit zero
/// point each.
pub const INT4_GROUP: i64 = 32;

/// Attention's score scale, 1 / sqrt(head_dim).
#[must_use]
pub fn head_scale() -> f32 {
    1.0 / (HEAD_DIM as f32).sqrt()
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    pub hidden: usize,
    pub intermediate: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub vocab: usize,
    pub eps: f32,
    pub theta: f64,
    pub context: usize,
    pub weights: Weights,
    pub tie_word_embeddings: bool,
    pub attention_bias: bool,
    pub llama3_rope: Option<Llama3Rope>,
    pub eos: [u32; MAX_EOS],
    pub eos_count: usize,
}

impl Config {
    /// The qualified checkpoint this config names.
    ///
    /// # Errors
    /// [`Error::UnqualifiedLlamaCheckpoint`] when no qualified entry matches.
    pub fn qualification(&self) -> Result<&'static Qualified> {
        if self.weights == Weights::Tfq5 {
            return Ok(&TFQ5_QUALIFIED);
        }
        for q in &QUALIFIED {
            if self.weights == q.weights
                && self.hidden == q.hidden
                && self.intermediate == q.intermediate
                && self.layers == q.layers
                && self.heads == q.heads
                && self.kv_heads == q.kv_heads
                && self.vocab == q.vocab
                && self.theta == q.theta
                && self.context == q.context
            {
                return Ok(q);
            }
        }
        Err(Error::UnqualifiedLlamaCheckpoint)
    }

    #[must_use]
    pub fn query_width(&self) -> usize {
        self.heads * HEAD_DIM
    }

    #[must_use]
    pub fn kv_width(&self) -> usize {
        self.kv_heads * HEAD_DIM
    }

    /// The q, k and v projections' outputs side by side in a row.
    #[must_use]
    pub fn qkv_width(&self) -> usize {
        self.query_width() + 2 * self.kv_width()
    }

    /// Query heads a key head.
    #[must_use]
    pub fn group(&self) -> usize {
        self.heads / self.kv_heads
    }

    /// 1 / sqrt(head_dim), the attention scale.
    #[must_use]
    pub fn scale(&self) -> f32 {
        head_scale()
    }

    #[must_use]
    pub fn is_eos(&self, token: u32) -> bool {
        self.eos[..self.eos_count].contains(&token)
    }

    /// RoPE inverse frequencies [head_dim / 2] as fp32: HF's
    /// 1 / theta^(2i / head_dim), plus optional llama3 scaling.
    pub fn inverse_frequencies(&self, out: &mut [f32]) {
        for (i, f) in out.iter_mut().enumerate() {
            let e = (2 * i) as f64 / HEAD_DIM as f64;
            let inv_freq = 1.0 / self.theta.powf(e);
            *f = if let Some(r) = self.llama3_rope {
                let wavelen = 2.0 * std::f64::consts::PI / inv_freq;
                let high_wavelen = r.original_max_position_embeddings / r.high_freq_factor;
                let low_wavelen = r.original_max_position_embeddings / r.low_freq_factor;
                if wavelen < high_wavelen {
                    inv_freq as f32
                } else if wavelen > low_wavelen {
                    (inv_freq / r.factor) as f32
                } else {
                    let smooth = (r.original_max_position_embeddings / wavelen - r.low_freq_factor)
                        / (r.high_freq_factor - r.low_freq_factor);
                    ((1.0 - smooth) * inv_freq / r.factor + smooth * inv_freq) as f32
                }
            } else {
                inv_freq as f32
            };
        }
    }
}

fn object(v: &Value) -> Result<&Map<String, Value>> {
    v.as_object().ok_or(Error::BadLlamaConfig)
}

fn number(v: &Value) -> Result<f64> {
    match v {
        Value::Number(n) => n.as_f64().ok_or(Error::BadLlamaConfig),
        _ => Err(Error::BadLlamaConfig),
    }
}

fn integer(o: &Map<String, Value>, key: &str) -> Result<i64> {
    match o.get(key) {
        Some(Value::Number(n)) => n.as_i64().ok_or(Error::BadLlamaConfig),
        _ => Err(Error::BadLlamaConfig),
    }
}

/// `key`'s integer, or `default` when absent.
fn integer_or(o: &Map<String, Value>, key: &str, default: i64) -> Result<i64> {
    if !o.contains_key(key) {
        return Ok(default);
    }
    integer(o, key)
}

fn is_string(v: Option<&Value>, expected: &str) -> bool {
    matches!(v, Some(Value::String(s)) if s == expected)
}

/// `key` is true (absent: false).
fn is_true(o: &Map<String, Value>, key: &str) -> bool {
    matches!(o.get(key), Some(Value::Bool(true)))
}

/// A positive dimension.
fn size(o: &Map<String, Value>, key: &str) -> Result<usize> {
    let v = integer(o, key)?;
    if v > 0 {
        usize::try_from(v).map_err(|_| Error::UnsupportedLlamaGeometry)
    } else {
        Err(Error::UnsupportedLlamaGeometry)
    }
}

/// rope_scaling: absent, null, or the default type by either name.
fn rotary(o: &Map<String, Value>) -> Result<()> {
    let v = match o.get("rope_scaling") {
        None => return Ok(()),
        Some(v) => v,
    };
    if matches!(v, Value::Null) {
        return Ok(());
    }
    let r = object(v).map_err(|_| Error::UnsupportedLlamaRotary)?;
    let kind = match r.get("rope_type").or_else(|| r.get("type")) {
        Some(v) => v,
        None => return Err(Error::UnsupportedLlamaRotary),
    };
    if !is_string(Some(kind), "default") {
        return Err(Error::UnsupportedLlamaRotary);
    }
    Ok(())
}

fn eos_ids(v: &Value, c: &mut Config) -> Result<()> {
    match v {
        Value::Number(n) => {
            let Some(i) = n.as_i64() else {
                return Err(Error::BadLlamaEos);
            };
            if i < 0 || i >= c.vocab as i64 || c.eos_count == MAX_EOS {
                return Err(Error::BadLlamaEos);
            }
            c.eos[c.eos_count] = i as u32;
            c.eos_count += 1;
            Ok(())
        }
        Value::Array(items) => {
            for x in items {
                eos_ids(x, c)?;
            }
            Ok(())
        }
        _ => Err(Error::BadLlamaEos),
    }
}

/// `o[key]` is JSON null, or absent.
fn is_null(o: &Map<String, Value>, key: &str) -> bool {
    match o.get(key) {
        None => true,
        Some(Value::Null) => true,
        Some(_) => false,
    }
}

/// quantization_config: compressed-tensors' static asymmetric int4 g32 on
/// every Linear but the head and embedding.
fn pack_quantized(v: &Value) -> Result<Weights> {
    let bad = Error::UnsupportedLlamaPrecision;
    let q = object(v).map_err(|_| bad)?;
    if !is_string(q.get("quant_method"), "compressed-tensors")
        || !is_string(q.get("format"), "pack-quantized")
    {
        return Err(bad);
    }
    if !is_null(q, "kv_cache_scheme") {
        return Err(bad);
    }
    if let Some(s) = q.get("quantization_status") {
        if !is_string(Some(s), "compressed") {
            return Err(bad);
        }
    }
    let ignore = match q.get("ignore") {
        Some(Value::Array(items)) if items.len() == 2 => items,
        _ => return Err(bad),
    };
    let mut head = false;
    let mut embed = false;
    for x in ignore {
        if is_string(Some(x), "lm_head") {
            head = true;
        } else if is_string(Some(x), "model.embed_tokens") {
            embed = true;
        } else {
            return Err(bad);
        }
    }
    if !head || !embed {
        return Err(bad);
    }
    let groups = match q.get("config_groups") {
        Some(v) => object(v).map_err(|_| bad)?,
        None => return Err(bad),
    };
    if groups.len() != 1 {
        return Err(bad);
    }
    let g = object(groups.values().next().ok_or(bad)?).map_err(|_| bad)?;
    let targets = match g.get("targets") {
        Some(Value::Array(items)) if items.len() == 1 && is_string(items.first(), "Linear") => items,
        _ => return Err(bad),
    };
    let _ = targets;
    if !is_null(g, "input_activations") || !is_null(g, "output_activations") {
        return Err(bad);
    }
    let w = match g.get("weights") {
        Some(v) => object(v).map_err(|_| bad)?,
        None => return Err(bad),
    };
    let bits = integer(w, "num_bits").map_err(|_| bad)?;
    let group = integer(w, "group_size").map_err(|_| bad)?;
    if bits != 4
        || group != INT4_GROUP
        || !is_string(w.get("type"), "int")
        || !is_string(w.get("strategy"), "group")
    {
        return Err(bad);
    }
    match w.get("symmetric") {
        Some(Value::Bool(false)) => {}
        _ => return Err(bad),
    }
    if is_true(w, "dynamic") {
        return Err(bad);
    }
    if !is_null(w, "actorder") || !is_null(w, "block_structure") {
        return Err(bad);
    }
    if let Some(z) = w.get("zp_dtype") {
        if !is_string(Some(z), "torch.int8") {
            return Err(bad);
        }
    }
    Ok(Weights::Int4G32)
}

/// Parse a dense `llama` config.
///
/// # Errors
/// The parse or admission refusal.
pub fn parse(bytes: &[u8]) -> Result<Config> {
    let parsed: Value = serde_json::from_slice(bytes).map_err(|_| Error::BadLlamaConfig)?;
    let root = object(&parsed)?;
    if !is_string(root.get("model_type"), "llama") {
        return Err(Error::BadLlamaConfig);
    }
    if is_true(root, "attention_bias")
        || is_true(root, "mlp_bias")
        || is_true(root, "tie_word_embeddings")
    {
        return Err(Error::UnsupportedLlamaGeometry);
    }
    if let Some(act) = root.get("hidden_act") {
        if !is_string(Some(act), "silu") {
            return Err(Error::UnsupportedLlamaGeometry);
        }
    }
    for key in ["torch_dtype", "dtype"] {
        if let Some(d) = root.get(key) {
            if !is_string(Some(d), "bfloat16") {
                return Err(Error::UnsupportedLlamaPrecision);
            }
        }
    }
    if root.contains_key("quantization") {
        return Err(Error::UnsupportedLlamaPrecision);
    }
    let weights = if root.contains_key("quantization_config") {
        pack_quantized(root.get("quantization_config").ok_or(Error::UnsupportedLlamaPrecision)?)?
    } else {
        Weights::Bf16
    };
    let hidden = size(root, "hidden_size")?;
    let intermediate = size(root, "intermediate_size")?;
    let layers = size(root, "num_hidden_layers")?;
    let heads = size(root, "num_attention_heads")?;
    let vocab = size(root, "vocab_size")?;
    let eps = number(root.get("rms_norm_eps").ok_or(Error::BadLlamaConfig)?)? as f32;
    let theta = match root.get("rope_theta") {
        Some(v) => number(v)?,
        None => 10000.0,
    };
    let mut c = Config {
        hidden,
        intermediate,
        layers,
        heads,
        kv_heads: 0,
        vocab,
        eps,
        theta,
        context: 0,
        weights,
        tie_word_embeddings: false,
        attention_bias: false,
        llama3_rope: None,
        eos: [0; MAX_EOS],
        eos_count: 0,
    };
    let kv_heads = integer_or(root, "num_key_value_heads", c.heads as i64)?;
    if kv_heads < 1 || kv_heads > c.heads as i64 {
        return Err(Error::UnsupportedLlamaGeometry);
    }
    c.kv_heads = kv_heads as usize;
    if integer_or(root, "head_dim", (c.hidden / c.heads) as i64)? != HEAD_DIM as i64 {
        return Err(Error::UnsupportedLlamaGeometry);
    }
    if c.heads % c.kv_heads != 0 || c.group() > MAX_GROUP {
        return Err(Error::UnsupportedLlamaGeometry);
    }
    // the tensor-unit GEMM steps k by 256s; the row kernels read eight values a
    // lane over 256
    if c.hidden % 256 != 0 || c.intermediate % 256 != 0 || c.layers > MAX_LAYERS {
        return Err(Error::UnsupportedLlamaGeometry);
    }
    if c.eps.is_nan() || c.eps <= 0.0 || c.theta.is_nan() || c.theta <= 0.0 {
        return Err(Error::BadLlamaConfig);
    }
    rotary(root)?;
    let context = integer(root, "max_position_embeddings")?;
    if !(1..=(1 << 20)).contains(&context) {
        return Err(Error::BadLlamaContext);
    }
    c.context = context as usize;
    eos_ids(
        root.get("eos_token_id").ok_or(Error::BadLlamaEos)?,
        &mut c,
    )?;
    if c.eos_count == 0 {
        return Err(Error::BadLlamaEos);
    }
    Ok(c)
}

fn parse_tfq5_rotary(o: &Map<String, Value>) -> Result<Option<Llama3Rope>> {
    let v = match o.get("rope_scaling") {
        None => return Ok(None),
        Some(v) => v,
    };
    if matches!(v, Value::Null) {
        return Ok(None);
    }
    let r = object(v).map_err(|_| Error::UnsupportedLlamaRotary)?;
    let kind = match r.get("rope_type").or_else(|| r.get("type")) {
        Some(v) => v,
        None => return Err(Error::UnsupportedLlamaRotary),
    };
    if is_string(Some(kind), "default") {
        return Ok(None);
    }
    if !is_string(Some(kind), "llama3") {
        return Err(Error::UnsupportedLlamaRotary);
    }
    let factor = number(
        r.get("factor")
            .ok_or(Error::UnsupportedLlamaRotary)?,
    )?;
    let low_freq_factor = match r.get("low_freq_factor") {
        Some(v) => number(v)?,
        None => 1.0,
    };
    let high_freq_factor = match r.get("high_freq_factor") {
        Some(v) => number(v)?,
        None => 4.0,
    };
    let original_max_position_embeddings = match r.get("original_max_position_embeddings") {
        Some(v) => number(v)?,
        None => 8192.0,
    };
    Ok(Some(Llama3Rope {
        factor,
        low_freq_factor,
        high_freq_factor,
        original_max_position_embeddings,
    }))
}

/// Parses a dense TFQ5 `llama` or `qwen2` config (allowing llama3 RoPE, tied
/// embeddings, and QKV attention bias).
///
/// # Errors
/// The parse or admission refusal.
pub fn parse_tfq5(bytes: &[u8]) -> Result<Config> {
    let parsed: Value = serde_json::from_slice(bytes).map_err(|_| Error::BadLlamaConfig)?;
    let root = object(&parsed)?;
    let is_llama = is_string(root.get("model_type"), "llama");
    let is_qwen2 = is_string(root.get("model_type"), "qwen2");
    if !is_llama && !is_qwen2 {
        return Err(Error::BadLlamaConfig);
    }
    if is_true(root, "mlp_bias") {
        return Err(Error::UnsupportedLlamaGeometry);
    }
    if let Some(act) = root.get("hidden_act") {
        if !is_string(Some(act), "silu") {
            return Err(Error::UnsupportedLlamaGeometry);
        }
    }
    let attn_bias = match root.get("attention_bias") {
        Some(v) => matches!(v, Value::Bool(true)),
        None => is_qwen2,
    };
    let mut c = Config {
        hidden: size(root, "hidden_size")?,
        intermediate: size(root, "intermediate_size")?,
        layers: size(root, "num_hidden_layers")?,
        heads: size(root, "num_attention_heads")?,
        kv_heads: 0,
        vocab: size(root, "vocab_size")?,
        eps: number(root.get("rms_norm_eps").ok_or(Error::BadLlamaConfig)?)? as f32,
        theta: match root.get("rope_theta") {
            Some(v) => number(v)?,
            None => 10000.0,
        },
        context: 0,
        weights: Weights::Tfq5,
        tie_word_embeddings: is_true(root, "tie_word_embeddings"),
        attention_bias: attn_bias,
        llama3_rope: parse_tfq5_rotary(root)?,
        eos: [0; MAX_EOS],
        eos_count: 0,
    };
    let kv_heads = integer_or(root, "num_key_value_heads", c.heads as i64)?;
    if kv_heads < 1 || kv_heads > c.heads as i64 {
        return Err(Error::UnsupportedLlamaGeometry);
    }
    c.kv_heads = kv_heads as usize;
    if integer_or(root, "head_dim", (c.hidden / c.heads) as i64)? != HEAD_DIM as i64 {
        return Err(Error::UnsupportedLlamaGeometry);
    }
    if c.heads % c.kv_heads != 0 || c.group() > MAX_GROUP {
        return Err(Error::UnsupportedLlamaGeometry);
    }
    if c.hidden % 256 != 0 || c.intermediate % 128 != 0 || c.layers > MAX_LAYERS {
        return Err(Error::UnsupportedLlamaGeometry);
    }
    if c.eps.is_nan() || c.eps <= 0.0 || c.theta.is_nan() || c.theta <= 0.0 {
        return Err(Error::BadLlamaConfig);
    }
    let context = integer(root, "max_position_embeddings")?;
    if !(1..=(1 << 20)).contains(&context) {
        return Err(Error::BadLlamaContext);
    }
    c.context = context as usize;
    eos_ids(
        root.get("eos_token_id").ok_or(Error::BadLlamaEos)?,
        &mut c,
    )?;
    if c.eos_count == 0 {
        return Err(Error::BadLlamaEos);
    }
    Ok(c)
}

#[cfg(test)]
const FIXTURE: &str = include_str!("../fixtures/config.json");
#[cfg(test)]
const FIXTURE_INT4: &str = include_str!("../fixtures/config-int4.json");

#[cfg(test)]
mod tests {
    use super::*;

    fn replaced(fixture: &str, from: &str, to: &str) -> String {
        assert!(fixture.contains(from), "missing {from:?}");
        fixture.replace(from, to)
    }

    /// Mirrors config.zig:385: Nanbeige4.3-33B's config is admitted with its
    /// geometry, context and end token.
    #[test]
    fn nanbeige4333bs_config_is_admitted_with_its_geometry_context_and_end_token() {
        let c = parse(FIXTURE.as_bytes()).unwrap();
        assert_eq!(7168, c.hidden);
        assert_eq!(22016, c.intermediate);
        assert_eq!(52, c.layers);
        assert_eq!(56, c.heads);
        assert_eq!(8, c.kv_heads);
        assert_eq!(166912, c.vocab);
        assert_eq!(9216, c.qkv_width());
        assert_eq!(7, c.group());
        assert_eq!(1e-5, c.eps);
        assert_eq!(120000000.0, c.theta);
        assert_eq!(524288, c.context);
        assert_eq!(&[166101], &c.eos[..c.eos_count]);
        assert!(c.is_eos(166101) && !c.is_eos(166100));
    }

    /// Mirrors config.zig:402: only the qualified checkpoint is admitted: a
    /// llama of another geometry parses but is refused.
    #[test]
    fn only_the_qualified_checkpoint_is_admitted() {
        let c = parse(FIXTURE.as_bytes()).unwrap();
        assert_eq!("Nanbeige4.3-33B", c.qualification().unwrap().name);
        let cases = [
            ("\"hidden_size\": 7168", "\"hidden_size\": 4096"),
            ("\"num_hidden_layers\": 52", "\"num_hidden_layers\": 32"),
            ("\"num_key_value_heads\": 8", "\"num_key_value_heads\": 7"),
            ("\"rope_theta\": 120000000", "\"rope_theta\": 500000"),
            (
                "\"max_position_embeddings\": 524288",
                "\"max_position_embeddings\": 131072",
            ),
        ];
        for (from, to) in cases {
            let bytes = replaced(FIXTURE, from, to);
            assert_ne!(bytes, FIXTURE);
            let d = parse(bytes.as_bytes()).unwrap();
            assert_eq!(
                Err(Error::UnqualifiedLlamaCheckpoint),
                d.qualification()
            );
        }
    }

    /// Mirrors config.zig:422: Nanbeige4.1-3B's geometry is admitted as a
    /// drafter, not as a served model.
    #[test]
    fn nanbeige413bs_geometry_is_admitted_as_a_drafter_not_as_a_served_model() {
        let mut bytes = FIXTURE.to_string();
        let geometry = [
            ("\"hidden_size\": 7168", "\"hidden_size\": 2560"),
            ("\"intermediate_size\": 22016", "\"intermediate_size\": 10496"),
            ("\"num_hidden_layers\": 52", "\"num_hidden_layers\": 32"),
            ("\"num_attention_heads\": 56", "\"num_attention_heads\": 20"),
            ("\"num_key_value_heads\": 8", "\"num_key_value_heads\": 4"),
            ("\"vocab_size\": 166912", "\"vocab_size\": 166144"),
            ("\"rope_theta\": 120000000", "\"rope_theta\": 70000000"),
            (
                "\"max_position_embeddings\": 524288",
                "\"max_position_embeddings\": 262144",
            ),
        ];
        for (from, to) in geometry {
            let next = replaced(&bytes, from, to);
            bytes = next;
        }
        let parsed = parse(bytes.as_bytes()).unwrap();
        let q = parsed.qualification().unwrap();
        assert_eq!("Nanbeige4.1-3B", q.name);
        assert_eq!(Role::Drafter, q.role);
    }

    /// Mirrors config.zig:447: other layouts are refused by name.
    #[test]
    fn other_layouts_are_refused_by_name() {
        let cases = [
            (
                "\"hidden_act\": \"silu\"",
                "\"hidden_act\": \"gelu\"",
                Error::UnsupportedLlamaGeometry,
            ),
            (
                "\"head_dim\": 128",
                "\"head_dim\": 64",
                Error::UnsupportedLlamaGeometry,
            ),
            (
                "\"tie_word_embeddings\": false",
                "\"tie_word_embeddings\": true",
                Error::UnsupportedLlamaGeometry,
            ),
            (
                "\"attention_bias\": false",
                "\"attention_bias\": true",
                Error::UnsupportedLlamaGeometry,
            ),
            (
                "\"num_key_value_heads\": 8",
                "\"num_key_value_heads\": 3",
                Error::UnsupportedLlamaGeometry,
            ),
            (
                "\"num_key_value_heads\": 8",
                "\"num_key_value_heads\": -1",
                Error::UnsupportedLlamaGeometry,
            ),
            (
                "\"num_key_value_heads\": 8",
                "\"num_key_value_heads\": 112",
                Error::UnsupportedLlamaGeometry,
            ),
            (
                "\"eos_token_id\": 166101",
                "\"eos_token_id\": [166101, 166102, 166103, 166104, 166105]",
                Error::BadLlamaEos,
            ),
            (
                "\"rope_scaling\": null",
                "\"rope_scaling\": {\"rope_type\": \"llama3\", \"factor\": 8.0}",
                Error::UnsupportedLlamaRotary,
            ),
            (
                "\"torch_dtype\": \"bfloat16\"",
                "\"torch_dtype\": \"float16\"",
                Error::UnsupportedLlamaPrecision,
            ),
            (
                "\"torch_dtype\": \"bfloat16\"",
                "\"torch_dtype\": \"bfloat16\", \"quantization\": {\"bits\": 4, \"group_size\": 64}",
                Error::UnsupportedLlamaPrecision,
            ),
            (
                "\"model_type\": \"llama\"",
                "\"model_type\": \"mistral\"",
                Error::BadLlamaConfig,
            ),
            (
                "\"max_position_embeddings\": 524288",
                "\"max_position_embeddings\": 0",
                Error::BadLlamaContext,
            ),
        ];
        for (from, to, err) in cases {
            let bytes = replaced(FIXTURE, from, to);
            assert_ne!(bytes, FIXTURE);
            assert_eq!(Err(err), parse(bytes.as_bytes()));
        }
    }

    /// Mirrors config.zig:474: Nanbeige4.3-33B-INT4's pack-quantized config
    /// is admitted as int4 groups of 32, the bf16 release as bf16.
    #[test]
    fn nanbeige4333bint4s_pack_quantized_config_is_admitted_as_int4_groups_of_32() {
        let c = parse(FIXTURE_INT4.as_bytes()).unwrap();
        assert_eq!(Weights::Int4G32, c.weights);
        assert_eq!(
            "Nanbeige4.3-33B-INT4",
            c.qualification().unwrap().name
        );
        let r = parse(FIXTURE.as_bytes()).unwrap();
        assert_eq!(Weights::Bf16, r.weights);
        // the release's geometry with int4 weights is not the bf16 release, and
        // the reverse
        let mut swapped = r;
        swapped.weights = Weights::Int4G32;
        assert_eq!(
            "Nanbeige4.3-33B-INT4",
            swapped.qualification().unwrap().name
        );
        swapped.weights = Weights::Bf16;
        swapped.hidden = 4096;
        assert_eq!(
            Err(Error::UnqualifiedLlamaCheckpoint),
            swapped.qualification()
        );
    }

    /// Mirrors config.zig:490: other compressed-tensors schemes are refused by
    /// name.
    #[test]
    fn other_compressed_tensors_schemes_are_refused_by_name() {
        let cases = [
            ("\"group_size\": 32", "\"group_size\": 128"),
            ("\"num_bits\": 4", "\"num_bits\": 8"),
            ("\"symmetric\": false", "\"symmetric\": true"),
            ("\"dynamic\": false", "\"dynamic\": true"),
            ("\"strategy\": \"group\"", "\"strategy\": \"channel\""),
            ("\"type\": \"int\"", "\"type\": \"float\""),
            ("\"actorder\": null", "\"actorder\": \"group\""),
            (
                "\"format\": \"pack-quantized\"",
                "\"format\": \"int-quantized\"",
            ),
            (
                "\"quant_method\": \"compressed-tensors\"",
                "\"quant_method\": \"gptq\"",
            ),
            (
                "\"kv_cache_scheme\": null",
                "\"kv_cache_scheme\": {\"num_bits\": 8}",
            ),
            (
                "\"input_activations\": null",
                "\"input_activations\": {\"num_bits\": 8}",
            ),
            (
                "\"lm_head\",",
                "\"lm_head\", \"model.layers.0.mlp.down_proj\",",
            ),
            ("\"lm_head\",", ""),
            (
                "\"quantization_status\": \"compressed\"",
                "\"quantization_status\": \"frozen\"",
            ),
        ];
        for (from, to) in cases {
            let bytes = replaced(FIXTURE_INT4, from, to);
            assert_ne!(bytes, FIXTURE_INT4);
            assert_eq!(
                Err(Error::UnsupportedLlamaPrecision),
                parse(bytes.as_bytes())
            );
        }
    }

    /// Mirrors config.zig:516: absent fields take HF's defaults: head_dim from
    /// the hidden size, every head its own key head, default rope.
    #[test]
    fn absent_fields_take_hfs_defaults() {
        let bare = replaced(FIXTURE, "  \"head_dim\": 128,\n", "");
        let c = parse(bare.as_bytes()).unwrap();
        assert_eq!(56, c.heads);
        let every = replaced(&bare, "  \"num_key_value_heads\": 8,\n", "");
        let d = parse(every.as_bytes()).unwrap();
        assert_eq!(56, d.kv_heads);
        let typed = replaced(
            &bare,
            "\"rope_scaling\": null",
            "\"rope_scaling\": {\"type\": \"default\"}",
        );
        let _ = parse(typed.as_bytes()).unwrap();
    }

    /// Mirrors config.zig:531: RoPE's inverse frequencies: 1 at the first
    /// pair, falling to theta^-(1 - 1/64).
    #[test]
    fn ropes_inverse_frequencies() {
        let c = parse(FIXTURE.as_bytes()).unwrap();
        let mut f = [0.0f32; HEAD_DIM / 2];
        c.inverse_frequencies(&mut f);
        assert_eq!(1.0, f[0]);
        assert!(f[1] < 1.0 && f[63] > 0.0 && f[63] < f[62]);
        let want = (120000000.0f64.powf(-126.0 / 128.0)) as f32;
        assert!((f[63] - want).abs() / want.abs() < 1e-6);
    }
}
