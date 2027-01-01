//! FlashNext text dimensions and quantization declarations are checked
//! before weight or cache allocation.
//!
//! Port of `zig/src/families/flashnext/config.zig` (369 lines).

use crate::affine::{self, Spec};
use serde_json::Value;
use tensorfold_core::rope_config;

/// Upstream: config.zig:3  Kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    LinearAttention,
    SparseAttention,
}

/// Upstream: config.zig:4  Gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gate {
    Sigmoid,
    Silu,
}

/// Upstream: config.zig:5  max_layers.
pub const MAX_LAYERS: usize = 512;

/// Upstream: config.zig:6  Mtp.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mtp {
    pub layers: usize,
    pub kinds: [Kind; 16],
    pub hybrid: bool,
    pub dedicated_embeddings: bool,
    pub source_layer: Option<usize>,
    pub rope_theta: f64,
}

impl Default for Mtp {
    fn default() -> Mtp {
        Mtp {
            layers: 0,
            kinds: [Kind::SparseAttention; 16],
            hybrid: false,
            dedicated_embeddings: false,
            source_layer: None,
            rope_theta: 10_000_000.0,
        }
    }
}

/// Upstream: config.zig:7  Config — the parsed tree kept alive beside the
/// fields the parse read (the port's owned `Value`).
pub struct Config {
    pub parsed: Value,
    /// the text config's object (the root's, when there is no text_config)
    pub text: serde_json::Map<String, Value>,
    /// the quantization block
    pub quant: serde_json::Map<String, Value>,
    pub hidden: usize,
    pub vocab: usize,
    pub max_pos: usize,
    pub layers: usize,
    pub kinds: [Kind; MAX_LAYERS],
    pub eps: f32,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub rope_theta: f64,
    pub key_heads: usize,
    pub value_heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    pub conv: usize,
    pub gate: Gate,
    pub experts: usize,
    pub topk: usize,
    pub expert_width: usize,
    pub shared_width: usize,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub index_heads: usize,
    pub index_kv_heads: usize,
    pub index_dim: usize,
    pub index_budget: usize,
    pub index_ratio: usize,
    pub ple: [bool; MAX_LAYERS],
    pub ple_count: usize,
    pub ple_dim: usize,
    pub ple_conv: usize,
    pub ngram: usize,
    pub ngram_heads: usize,
    pub ngram_vocab: usize,
    pub ngram_divisor: usize,
    pub ngram_shards: usize,
    pub seed: u64,
    pub mtp: Mtp,
    pub mrope_interleaved: bool,
    pub mrope_section: [usize; 3],
    pub eos: [u32; 16],
    pub eos_count: usize,
    pub global_affine: Spec,
}

/// Why a config refused.
#[derive(Debug, PartialEq)]
pub enum Error {
    InvalidFlashConfig,
    InvalidFlashInteger,
    MissingFlashField,
    InvalidFlashNumber,
    InvalidFlashFlag,
    InvalidFlashMtp,
    InvalidFlashShape,
    InvalidFlashLayers,
    InvalidFlashNgram,
    InvalidFlashEos,
    UnsupportedFlashRope,
    UnsupportedFlashGate,
    UnsupportedAffineMode,
    MissingAffineBits,
    MissingAffineConfig,
    NotFlashNext,
    LayerOutOfBounds,
    UnsupportedFlashPleRef,
    MissingFlashTensor,
    IncompleteFlashAffine,
    UnsupportedQuantization,
    Affine(affine::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Error::InvalidFlashConfig => "invalid flash config",
            Error::InvalidFlashInteger => "invalid flash integer",
            Error::MissingFlashField => "a flash field is missing",
            Error::InvalidFlashNumber => "invalid flash number",
            Error::InvalidFlashFlag => "invalid flash flag",
            Error::InvalidFlashMtp => "invalid flash mtp",
            Error::InvalidFlashShape => "invalid flash shape",
            Error::InvalidFlashLayers => "invalid flash layers",
            Error::InvalidFlashNgram => "invalid flash ngram",
            Error::InvalidFlashEos => "invalid flash eos",
            Error::UnsupportedFlashRope => "unsupported flash rope",
            Error::UnsupportedFlashGate => "unsupported flash gate",
            Error::UnsupportedAffineMode => "unsupported affine mode",
            Error::MissingAffineBits => "the affine bits are missing",
            Error::MissingAffineConfig => "the affine config is missing",
            Error::NotFlashNext => "not flashnext",
            Error::LayerOutOfBounds => "the layer is out of bounds",
            Error::UnsupportedFlashPleRef => "the PLE reference is unsupported",
            Error::MissingFlashTensor => "MissingFlashTensor",
            Error::IncompleteFlashAffine => "IncompleteFlashAffine",
            Error::UnsupportedQuantization => "UnsupportedQuantization",
            Error::Affine(e) => return write!(f, "{e}"),
        };
        write!(f, "{text}")
    }
}

impl std::error::Error for Error {}

impl From<affine::Error> for Error {
    fn from(e: affine::Error) -> Error {
        Error::Affine(e)
    }
}

impl Config {
    /// Upstream: config.zig:65  read.
    pub fn read(directory: &str) -> Result<Config, Error> {
        let bytes = std::fs::read(format!("{directory}/config.json"))
            .map_err(|_| Error::InvalidFlashConfig)?;
        parse(&bytes)
    }

    /// The config from its bytes (the pinned-fixture tests; the same
    /// parse `read` rides).
    pub fn read_bytes(bytes: &[u8]) -> Result<Config, Error> {
        parse(bytes)
    }

    /// Upstream: config.zig:69  wide — hidden * hc_count.
    pub fn wide(&self) -> Result<usize, Error> {
        self.hidden
            .checked_mul(self.hc_count)
            .ok_or(Error::InvalidFlashShape)
    }

    /// Upstream: config.zig:73  keyWidth.
    pub fn key_width(&self) -> Result<usize, Error> {
        self.key_heads
            .checked_mul(self.key_dim)
            .ok_or(Error::InvalidFlashShape)
    }

    /// Upstream: config.zig:77  valueWidth.
    pub fn value_width(&self) -> Result<usize, Error> {
        self.value_heads
            .checked_mul(self.value_dim)
            .ok_or(Error::InvalidFlashShape)
    }

    /// Upstream: config.zig:81  convWidth — 2 * keyWidth + valueWidth.
    pub fn conv_width(&self) -> Result<usize, Error> {
        let k = self.key_width()?.checked_mul(2).ok_or(Error::InvalidFlashShape)?;
        k.checked_add(self.value_width()?).ok_or(Error::InvalidFlashShape)
    }

    /// Upstream: config.zig:86  ngramHeadCount.
    pub fn ngram_head_count(&self) -> Result<usize, Error> {
        (self.ngram - 1)
            .checked_mul(self.ngram_heads)
            .ok_or(Error::InvalidFlashShape)
    }

    /// Upstream: config.zig:90  kind.
    pub fn kind(&self, i: usize) -> Result<Kind, Error> {
        if i >= self.layers {
            return Err(Error::LayerOutOfBounds);
        }
        Ok(self.kinds[i])
    }

    /// Upstream: config.zig:94  quantization — the affine spec a path's
    /// tensor names read, through every alias; conflicting aliases refused.
    pub fn quantization(&self, path: &str) -> Result<Option<Spec>, Error> {
        let wanted = canonical(path);
        let mut found = false;
        let mut answer: Option<Spec> = Some(self.global_affine);
        for (key, value) in &self.quant {
            if canonical(key) != wanted {
                continue;
            }
            let candidate: Option<Spec> = match value {
                Value::Bool(enabled) => {
                    if *enabled {
                        Some(self.global_affine)
                    } else {
                        None
                    }
                }
                Value::Object(o) => {
                    if o.is_empty() {
                        None
                    } else {
                        Some(spec(o, Some(4))?)
                    }
                }
                _ => return Err(Error::UnsupportedAffineMode),
            };
            if found && !same(&answer, &candidate) {
                return Err(Error::UnsupportedAffineMode);
            }
            answer = candidate;
            found = true;
        }
        Ok(answer)
    }
}

/// Upstream: config.zig:118  canonical — the tensor name's suffix and the
/// known prefixes stripped.
fn canonical(value: &str) -> &str {
    let mut path = value.strip_suffix(".weight").unwrap_or(value);
    for prefix in ["model.language_model.", "language_model.", "text_model.", "model."] {
        if let Some(rest) = path.strip_prefix(prefix) {
            path = rest;
        }
    }
    path
}

/// Upstream: config.zig:127  same.
fn same(a: &Option<Spec>, b: &Option<Spec>) -> bool {
    match (a, b) {
        (Some(x), Some(y)) => x.bits == y.bits && x.group == y.group,
        (None, None) => true,
        _ => false,
    }
}

/// Upstream: config.zig:134  object.
fn object(v: &Value) -> Result<&serde_json::Map<String, Value>, Error> {
    v.as_object().ok_or(Error::InvalidFlashConfig)
}

/// Upstream: config.zig:138  integer.
fn integer(v: &Value) -> Result<usize, Error> {
    let i = v.as_i64().filter(|x| *x >= 0).ok_or(Error::InvalidFlashInteger)?;
    usize::try_from(i).map_err(|_| Error::InvalidFlashInteger)
}

/// Upstream: config.zig:143  required.
fn required(o: &serde_json::Map<String, Value>, name: &str) -> Result<usize, Error> {
    let value = integer(o.get(name).ok_or(Error::MissingFlashField)?)?;
    if value == 0 {
        return Err(Error::InvalidFlashInteger);
    }
    Ok(value)
}

/// Upstream: config.zig:149  optional.
fn optional(o: &serde_json::Map<String, Value>, name: &str, default: usize) -> Result<usize, Error> {
    match o.get(name) {
        Some(v) => integer(v),
        None => Ok(default),
    }
}

/// Upstream: config.zig:153  number.
fn number(v: &Value) -> Result<f64, Error> {
    let value: f64 = match v {
        Value::Number(n) => n.as_f64().ok_or(Error::InvalidFlashNumber)?,
        _ => return Err(Error::InvalidFlashNumber),
    };
    if !value.is_finite() {
        return Err(Error::InvalidFlashNumber);
    }
    Ok(value)
}

/// Upstream: config.zig:162  boolean.
fn boolean(o: &serde_json::Map<String, Value>, name: &str, fallback: bool) -> Result<bool, Error> {
    match o.get(name) {
        None => Ok(fallback),
        Some(v) => v.as_bool().ok_or(Error::InvalidFlashFlag),
    }
}

/// Upstream: config.zig:169  mtpConfig.
fn mtp_config(text: &serde_json::Map<String, Value>) -> Result<Mtp, Error> {
    let empty = serde_json::Map::new();
    let o = match text.get("mtp") {
        Some(v) if v.is_object() => object(v)?,
        _ => &empty,
    };
    let mut m = Mtp {
        layers: optional(
            o,
            "num_hidden_layers",
            optional(text, "mtp_num_hidden_layers", 0)?,
        )?,
        kinds: [Kind::SparseAttention; 16],
        hybrid: boolean(o, "hybrid", false)?,
        dedicated_embeddings: boolean(text, "mtp_use_dedicated_embeddings", false)?,
        source_layer: None,
        rope_theta: number(o.get("rope_theta").unwrap_or(&Value::from(10_000_000.0)))?,
    };
    if m.layers > m.kinds.len() || m.rope_theta <= 0.0 {
        return Err(Error::InvalidFlashMtp);
    }
    if let Some(v) = o.get("mtp_use_hidden_state_from_layer") {
        if !v.is_null() {
            m.source_layer = Some(integer(v)?);
        }
    }
    if m.layers > 0 {
        let types = o.get("layer_types").ok_or(Error::InvalidFlashMtp)?;
        let items = types.as_array().ok_or(Error::InvalidFlashMtp)?;
        if items.len() != m.layers {
            return Err(Error::InvalidFlashMtp);
        }
        for (i, v) in items.iter().enumerate() {
            let s = v.as_str().ok_or(Error::InvalidFlashMtp)?;
            m.kinds[i] = if s == "linear_attention" {
                Kind::LinearAttention
            } else if s == "full_attention" || s == "sparse_attention" {
                Kind::SparseAttention
            } else {
                return Err(Error::InvalidFlashMtp);
            };
        }
    }
    Ok(m)
}

/// Upstream: config.zig:196  spec.
fn spec(o: &serde_json::Map<String, Value>, default_bits: Option<usize>) -> Result<Spec, Error> {
    let bits = match o.get("bits") {
        Some(v) => integer(v)?,
        None => default_bits.ok_or(Error::MissingAffineBits)?,
    };
    if let Some(v) = o.get("mode") {
        let bad = !v.is_null()
            && match v.as_str() {
                Some(s) => !s.is_empty() && s != "affine",
                None => true,
            };
        if bad {
            return Err(Error::UnsupportedAffineMode);
        }
    }
    Ok(Spec::init(bits, optional(o, "group_size", 64)?)?)
}

/// Upstream: config.zig:208  quantBlock.
fn quant_block(
    root: &serde_json::Map<String, Value>,
    text: &serde_json::Map<String, Value>,
) -> Result<serde_json::Map<String, Value>, Error> {
    for source in [root, text] {
        for key in ["quantization", "quantization_config"] {
            if let Some(v) = source.get(key) {
                if let Some(o) = v.as_object() {
                    if !o.is_empty() {
                        return Ok(o.clone());
                    }
                }
            }
        }
    }
    Err(Error::MissingAffineConfig)
}

/// Upstream: config.zig:221  parse.
pub fn parse(bytes: &[u8]) -> Result<Config, Error> {
    let parsed: Value = serde_json::from_slice(bytes).map_err(|_| Error::InvalidFlashConfig)?;
    let root_obj = object(&parsed)?;
    let text = match root_obj.get("text_config") {
        Some(v) if v.as_object().map(|o| !o.is_empty()).unwrap_or(false) => object(v)?,
        _ => root_obj,
    };
    let tag = root_obj
        .get("model_type")
        .or_else(|| text.get("model_type"))
        .ok_or(Error::MissingFlashField)?;
    // Upstream config.zig:202-205: transformers renamed qwen4_exp to
    // qwen4_moe without changing the classes or weight names.
    if !matches!(tag.as_str(), Some("qwen4_exp" | "qwen4_moe")) {
        return Err(Error::NotFlashNext);
    }
    let quant = quant_block(root_obj, text)?;
    if let Some(v) = quant.get("quant_method") {
        let bad = !v.is_null()
            && match v.as_str() {
                Some(s) => s != "mlx" && s != "affine",
                None => true,
            };
        if bad {
            return Err(Error::UnsupportedAffineMode);
        }
    }
    let empty = serde_json::Map::new();
    let rope = rope_config::params(text)
        .map_err(|_| Error::InvalidFlashConfig)?
        .unwrap_or(&empty);
    // `--context` sets Metal's YaRN factor, never the config (config.zig:209):
    // both `rope_parameters`' type and a legacy `rope_scaling` ask for scaled RoPE.
    if rope_config::scaled(text, Some(rope)).is_some() {
        return Err(Error::UnsupportedFlashRope);
    }
    let hidden = required(text, "hidden_size")?;
    let heads = required(text, "num_attention_heads")?;
    let head_dim = match text.get("head_dim") {
        Some(v) if v.is_null() => hidden / heads,
        Some(v) => {
            if v.as_i64() == Some(0) {
                hidden / heads
            } else {
                integer(v)?
            }
        }
        None => hidden / heads,
    };
    let partial = number(
        rope.get("partial_rotary_factor")
            .or_else(|| text.get("partial_rotary_factor"))
            .unwrap_or(&Value::from(0.25)),
    )?;
    if !(0.0..=1.0).contains(&partial) || head_dim == 0 {
        return Err(Error::UnsupportedFlashRope);
    }
    let gate_value = text
        .get("output_gate_type")
        .cloned()
        .unwrap_or(Value::String("sigmoid".into()));
    let gate_str = gate_value.as_str().ok_or(Error::UnsupportedFlashGate)?;
    let gate = match gate_str {
        "sigmoid" => Gate::Sigmoid,
        "silu" => Gate::Silu,
        _ => return Err(Error::UnsupportedFlashGate),
    };
    let mrope_section = [11usize, 11, 10];
    // the fields collect into locals: the reads below borrow text/rope
    // (pointing into the parsed tree), and the Config builds at the end
    let c_vocab = required(text, "vocab_size")?;
    let c_max_pos = optional(text, "max_position_embeddings", 262_144)?;
    let c_layers = required(text, "num_hidden_layers")?;
    let c_eps = number(text.get("rms_norm_eps").ok_or(Error::MissingFlashField)?)? as f32;
    let c_kv_heads = required(text, "num_key_value_heads")?;
    let c_key_heads = required(text, "linear_num_key_heads")?;
    let c_value_heads = required(text, "linear_num_value_heads")?;
    let c_key_dim = required(text, "linear_key_head_dim")?;
    let c_value_dim = required(text, "linear_value_head_dim")?;
    let c_conv = required(text, "linear_conv_kernel_dim")?;
    let c_experts = required(text, "num_experts")?;
    let c_topk = required(text, "num_experts_per_tok")?;
    let c_expert_width = required(text, "moe_intermediate_size")?;
    let c_shared_width = required(text, "shared_expert_intermediate_size")?;
    let c_hc_count = optional(text, "hc_count", 4)?;
    let c_hc_lowrank = optional(text, "hc_lowrank", 320)?;
    let c_index_heads = optional(text, "indexer_n_heads", 4)?;
    let c_index_kv_heads = optional(text, "indexer_kv_heads", 1)?;
    let c_index_dim = optional(text, "indexer_head_dim", 128)?;
    let c_index_budget = optional(text, "indexer_budget", 2048)?;
    let c_index_ratio = optional(text, "indexer_compress_ratio", 4)?;
    let c_ple_dim = optional(text, "ple_embed_dim", hidden)?;
    let c_ple_conv = optional(text, "ple_conv_kernel_size", 4)?;
    let c_ngram = optional(text, "ngram_size", 3)?;
    let c_ngram_heads = optional(text, "heads_per_ngram", 8)?;
    let c_ngram_vocab = optional(text, "ngram_vocab_size_base", 20_000_000)?;
    let c_ngram_divisor = optional(text, "make_ngram_vocab_size_divisible_by", 128)?;
    let c_ngram_shards = optional(text, "split_ngram_parts", 128)?;
    let c_seed = optional(text, "seed", 1234)? as u64;
    let c_mtp = mtp_config(text)?;
    let c_mrope_interleaved = boolean(rope, "mrope_interleaved", true)?;
    let c_global_affine = spec(&quant, None)?;
    let c_rope_theta = number(rope.get("rope_theta").unwrap_or(&Value::from(10_000_000.0)))?;
    let c_rotary_dim = (head_dim as f64 * partial) as usize;
    if c_max_pos == 0
        || c_layers > MAX_LAYERS
        || heads % c_kv_heads != 0
        || c_value_heads % c_key_heads != 0
        || c_topk > c_experts
    {
        return Err(Error::InvalidFlashShape);
    }
    if c_conv < 2
        || c_hc_count == 0
        || c_hc_lowrank == 0
        || c_index_ratio == 0
        || c_index_heads == 0
        || c_index_kv_heads == 0
        || c_index_heads % c_index_kv_heads != 0
        || c_index_dim == 0
        || c_index_budget == 0
        || c_index_budget % c_index_ratio != 0
    {
        return Err(Error::InvalidFlashShape);
    }
    if let Some(i) = c_mtp.source_layer {
        if i >= c_layers {
            return Err(Error::InvalidFlashMtp);
        }
    }
    let mut c_mrope_section = mrope_section;
    if let Some(v) = rope.get("mrope_section") {
        let items = v.as_array().ok_or(Error::UnsupportedFlashRope)?;
        if items.len() != 3 {
            return Err(Error::UnsupportedFlashRope);
        }
        for (i, section) in items.iter().enumerate() {
            c_mrope_section[i] = integer(section)?;
        }
    }
    let sections = c_mrope_section[0] + c_mrope_section[1] + c_mrope_section[2];
    if c_rotary_dim > 0
        && sections.checked_mul(2) != Some(c_rotary_dim)
        && rope.get("mrope_section").is_some()
    {
        return Err(Error::UnsupportedFlashRope);
    }
    if c_eps <= 0.0
        || !c_eps.is_finite()
        || c_rope_theta <= 0.0
        || c_rotary_dim % 2 != 0
        || c_rotary_dim > head_dim
        || c_rotary_dim > c_index_dim
    {
        return Err(Error::UnsupportedFlashRope);
    }
    if c_ngram < 2
        || c_ngram_heads == 0
        || c_ngram_vocab == 0
        || c_ngram_divisor == 0
        || c_ngram_shards == 0
        || c_ple_conv < 2
    {
        return Err(Error::InvalidFlashNgram);
    }
    let table_heads = (c_ngram - 1).checked_mul(c_ngram_heads).ok_or(Error::InvalidFlashShape)?;
    if c_ple_dim == 0 || c_ple_dim % table_heads != 0 {
        return Err(Error::InvalidFlashNgram);
    }
    let _ = hidden.checked_mul(c_hc_count).ok_or(Error::InvalidFlashShape)?;
    let _ = c_key_heads
        .checked_mul(c_key_dim)
        .and_then(|k| k.checked_mul(2))
        .and_then(|k| k.checked_add(c_value_heads.checked_mul(c_value_dim)?))
        .ok_or(Error::InvalidFlashShape)?;
    let kinds = text.get("layer_types").ok_or(Error::MissingFlashField)?;
    let items = kinds.as_array().ok_or(Error::InvalidFlashLayers)?;
    if items.len() != c_layers {
        return Err(Error::InvalidFlashLayers);
    }
    let mut c_kinds = [Kind::SparseAttention; MAX_LAYERS];
    for (i, v) in items.iter().enumerate() {
        let s = v.as_str().ok_or(Error::InvalidFlashLayers)?;
        c_kinds[i] = if s == "linear_attention" {
            Kind::LinearAttention
        } else if s == "sparse_attention" || s == "full_attention" {
            Kind::SparseAttention
        } else {
            return Err(Error::InvalidFlashLayers);
        };
    }
    let mut c_ple = [false; MAX_LAYERS];
    let mut c_ple_count = 0usize;
    if let Some(v) = text.get("ple_layer_ids") {
        if !v.is_null() {
            let ids = v.as_array().ok_or(Error::InvalidFlashNgram)?;
            for item in ids {
                let index = integer(item)?;
                if index == 0 || index > c_layers {
                    return Err(Error::InvalidFlashNgram);
                }
                if !c_ple[index - 1] {
                    c_ple_count += 1;
                }
                c_ple[index - 1] = true;
            }
        }
    }
    let mut c_eos = [0u32; 16];
    let mut c_eos_count = 0usize;
    if let Some(v) = root_obj.get("eos_token_id").or_else(|| text.get("eos_token_id")) {
        if !v.is_null() {
            let ids: Vec<&Value> = match v {
                Value::Array(a) => a.iter().collect(),
                other => vec![other],
            };
            if ids.len() > c_eos.len() {
                return Err(Error::InvalidFlashEos);
            }
            for id in ids {
                let value = integer(id)?;
                if value >= c_vocab || value > u32::MAX as usize {
                    return Err(Error::InvalidFlashEos);
                }
                c_eos[c_eos_count] = value as u32;
                c_eos_count += 1;
            }
        }
    }
    // the reads above borrowed text/rope/root_obj (pointing into the parsed
    // tree): the maps clone first (ending those borrows), then the tree
    // moves in
    let text_map = text.clone();
    let quant_map = quant;
    let c = Config {
        parsed,
        text: text_map,
        quant: quant_map,
        hidden,
        vocab: c_vocab,
        max_pos: c_max_pos,
        layers: c_layers,
        kinds: c_kinds,
        eps: c_eps,
        heads,
        kv_heads: c_kv_heads,
        head_dim,
        rotary_dim: c_rotary_dim,
        rope_theta: c_rope_theta,
        key_heads: c_key_heads,
        value_heads: c_value_heads,
        key_dim: c_key_dim,
        value_dim: c_value_dim,
        conv: c_conv,
        gate,
        experts: c_experts,
        topk: c_topk,
        expert_width: c_expert_width,
        shared_width: c_shared_width,
        hc_count: c_hc_count,
        hc_lowrank: c_hc_lowrank,
        index_heads: c_index_heads,
        index_kv_heads: c_index_kv_heads,
        index_dim: c_index_dim,
        index_budget: c_index_budget,
        index_ratio: c_index_ratio,
        ple: c_ple,
        ple_count: c_ple_count,
        ple_dim: c_ple_dim,
        ple_conv: c_ple_conv,
        ngram: c_ngram,
        ngram_heads: c_ngram_heads,
        ngram_vocab: c_ngram_vocab,
        ngram_divisor: c_ngram_divisor,
        ngram_shards: c_ngram_shards,
        seed: c_seed,
        mtp: c_mtp,
        mrope_interleaved: c_mrope_interleaved,
        mrope_section: c_mrope_section,
        eos: c_eos,
        eos_count: c_eos_count,
        global_affine: c_global_affine,
    };
    Ok(c)
}

/// The served PLE reference is eos, 16 prime table sizes with offsets, and 3
/// hash multipliers.
///
/// Upstream: config.zig:338  PleRef.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PleRef {
    pub eos: i64,
    pub multipliers: [i64; 3],
    pub sizes: [i64; 16],
    pub offsets: [i64; 16],
}

const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;
const MIX1: u64 = 0xBF58_476D_1CE4_E5B9;
const MIX2: u64 = 0x94D0_49BB_1331_11EB;

/// Upstream: config.zig:350  splitmix64.
fn splitmix64(value: u64) -> u64 {
    let mut v = value.wrapping_add(GOLDEN);
    v = (v ^ (v >> 30)).wrapping_mul(MIX1);
    v = (v ^ (v >> 27)).wrapping_mul(MIX2);
    v ^ (v >> 31)
}

/// Upstream: config.zig:357  isPrime.
fn is_prime(value: u64) -> bool {
    if value < 2 {
        return false;
    }
    if value % 2 == 0 {
        return value == 2;
    }
    let mut divisor: u64 = 3;
    while divisor * divisor <= value {
        if value % divisor == 0 {
            return false;
        }
        divisor += 2;
    }
    true
}

/// Upstream: config.zig:366  nthPrimeAfter.
fn nth_prime_after(start: u64, count: u64) -> u64 {
    let mut prime = start;
    let mut left = count;
    while left > 0 {
        prime += 1;
        while !is_prime(prime) {
            prime += 1;
        }
        left -= 1;
    }
    prime
}

/// PLE reference derived from the config: 16 prime table sizes with
/// offsets, and the seed-splitmix multipliers.
///
/// Upstream: config.zig:376  pleRef.
pub fn ple_ref(c: &Config) -> Result<PleRef, Error> {
    let heads = c.ngram_head_count()?;
    if heads != 16 || c.ngram != 3 {
        return Err(Error::UnsupportedFlashPleRef); // the engine's arrays are 16 and 3
    }
    let mut sizes = [0i64; 16];
    let mut offsets = [0i64; 16];
    let mut total: u64 = 0;
    for head in 0..16usize {
        let size = nth_prime_after(c.ngram_vocab as u64 - 1, head as u64 + 1);
        sizes[head] = size as i64;
        offsets[head] = total as i64;
        total += size;
    }
    let half = ((((1u64 << 63) - 1) / c.vocab.max(1) as u64) / 2).max(1);
    let mut multipliers = [0i64; 3];
    for (i, m) in multipliers.iter_mut().enumerate() {
        // upstream's +% on the golden constant: it wraps
        *m = (2u64
            .wrapping_mul(splitmix64(c.seed.wrapping_add(GOLDEN.wrapping_mul(i as u64 + 1))) % half)
            + 1) as i64;
    }
    // the PLE layer's eos is the text config's eos_token_id
    // (model_layers.py), not the root generation one
    let eos: i64 = match c.text.get("eos_token_id") {
        None => 0,
        Some(v) => match v {
            Value::Array(a) => {
                if a.is_empty() {
                    0
                } else {
                    integer(&a[0])? as i64
                }
            }
            Value::Number(_) => integer(v)? as i64,
            _ => 0,
        },
    };
    Ok(PleRef { eos, multipliers, sizes, offsets })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream `rope_refusal_test.zig:5`: the Metal/HIP reader refuses a
    /// config that asks for scaled RoPE; plain configs keep theta and rotary
    /// dims. `zig/src/families/flashnext/fixtures/config.json` is copied
    /// byte-identically to `fixtures/config.json` (`cmp`).
    #[test]
    fn scaled_rope_is_refused_in_either_form_plain_and_null_rope_scaling_keep_theta_and_rotary_dims() {
        let bytes = include_str!("../fixtures/config.json");
        let plain = "\"rope_parameters\": {";
        let keep = bytes.replace(plain, "\"rope_scaling\": null, \"rope_parameters\": {");
        for accepted in [bytes, keep.as_str()] {
            let c = parse(accepted.as_bytes()).unwrap();
            assert_eq!(c.rope_theta, 10_000_000.0);
            assert_eq!(c.rotary_dim, 64);
        }
        let yarn = "{\"rope_type\": \"yarn\", \"factor\": 4.0, \"original_max_position_embeddings\": 262144}";
        let direct = bytes.replace(
            "\"type\": \"default\"",
            "\"rope_type\": \"yarn\", \"factor\": 4.0, \"original_max_position_embeddings\": 262144",
        );
        let legacy = bytes.replace(
            plain,
            &format!("\"rope_scaling\": {yarn}, \"rope_parameters\": {{"),
        );
        for changed in [direct, legacy] {
            assert_ne!(changed, bytes);
            assert!(matches!(
                parse(changed.as_bytes()),
                Err(Error::UnsupportedFlashRope)
            ));
        }
    }
}
