//! Qwen4 dense admission. Kernel observations never supply missing
//! checkpoint dimensions.
//!
//! Port of `zig/src/families/qwen4/config.zig` (316 lines): the checkpoint's
//! config.json admitted by name into one typed `Config`, every unsupported
//! semantic refused through [`Problem`], every dimension product checked
//! before any runtime-sized allocation.

use crate::fields::{self, Object, Problem, UnsupportedQwen4};
use crate::moe_geometry;
use crate::quant;

/// The admission's refusal: the named problem (read through [`Problem`]) or
/// a malformed JSON document.
#[derive(Debug)]
pub enum ConfigError {
    Unsupported,
    Json(serde_json::Error),
}

impl std::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ConfigError::Unsupported => f.write_str("UnsupportedQwen4"),
            ConfigError::Json(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for ConfigError {}

impl From<UnsupportedQwen4> for ConfigError {
    fn from(_: UnsupportedQwen4) -> Self {
        ConfigError::Unsupported
    }
}

/// A layer's attention kind (upstream config.zig:6 Kind).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Kind {
    #[default]
    LinearAttention,
    IndexedAttention,
}

/// The output gate's function (upstream config.zig:7 Gate).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gate {
    Sigmoid,
    Silu,
}

/// Whether the norm weights are HF's gamma or a pre-scaled value (upstream
/// config.zig:8 NormWeights).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NormWeights {
    #[default]
    HfGamma,
    Scale,
}

/// The layer ceiling (upstream config.zig:9 max_layers).
pub const MAX_LAYERS: usize = 512;

/// The admitted checkpoint (upstream config.zig:10 Config). The document's
/// root and text objects are owned copies; nothing borrows the input bytes.
#[derive(Debug)]
pub struct Config {
    pub root: Object,
    pub text: Object,
    pub hidden: usize,
    pub vocab: usize,
    pub layers: usize,
    pub intermediate: usize,
    pub experts: usize,
    pub top_k: usize,
    pub context: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rotary: usize,
    pub theta: f64,
    pub key_heads: usize,
    pub value_heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    pub conv: usize,
    pub streams: usize,
    pub lowrank: usize,
    pub eps: f32,
    pub gate: Gate,
    pub norm_weights: NormWeights,
    pub norm_explicit: bool,
    pub index_heads: usize,
    pub index_dim: usize,
    pub index_budget: usize,
    pub index_ratio: usize,
    pub kinds: [Kind; MAX_LAYERS],
    pub ple: [bool; MAX_LAYERS],
    pub ple_count: usize,
    pub ple_dim: usize,
    pub ple_conv: usize,
    pub ngram: usize,
    pub ngram_heads: usize,
    pub ngram_vocab: usize,
    pub ngram_parts: usize,
    pub ngram_divisor: usize,
    pub seed: u64,
    /// A vision tower sits beside the text model (`model.visual.*`); text
    /// serving leaves it unread.
    pub vision: bool,
    /// MTP draft layers the checkpoint carries (`mtp.*`); plain decoding
    /// leaves them unread.
    pub mtp_layers: usize,
    pub eos: [u32; 16],
    pub eos_count: usize,
    pub ple_eos: u32,
    pub tie_embeddings: bool,
    pub quant: quant::Config,
}

impl Config {
    /// The hidden width over every stream.
    pub fn wide(&self) -> usize {
        self.hidden * self.streams
    }

    pub fn key_width(&self) -> usize {
        self.key_heads * self.key_dim
    }

    pub fn value_width(&self) -> usize {
        self.value_heads * self.value_dim
    }

    pub fn conv_width(&self) -> usize {
        2 * self.key_width() + self.value_width()
    }
}

/// Admit a config.json document (upstream config.zig:80 parse). `p`'s name
/// carries the offending field on every refusal.
pub fn parse(bytes: &[u8], p: &mut Problem) -> Result<Config, ConfigError> {
    let value: serde_json::Value = serde_json::from_slice(bytes).map_err(ConfigError::Json)?;
    let root = fields::object(&value, "config.json", p)?;
    let text = match root.get("text_config") {
        Some(v) => fields::object(v, "text_config", p)?,
        None => root.clone(),
    };
    let Some(tag) = root.get("model_type") else {
        return Err(p.reject("model_type").into());
    };
    let moe = fields::word(tag, "qwen4_moe");
    if !moe && !fields::word(tag, "qwen4") && !fields::word(tag, "qwen4_text") {
        return Err(p.reject("model_type").into());
    }
    if root.get("text_config").is_some() {
        let Some(t) = text.get("model_type") else {
            return Err(p.reject("text_config.model_type").into());
        };
        if !fields::word(t, if moe { "qwen4_moe_text" } else { "qwen4_text" }) {
            return Err(p.reject("text_config.model_type").into());
        }
    }
    // Official Qwen4 checkpoints carry a vision tower; text serving never
    // reads it, like the reference text model.
    let wrapped = root.get("text_config").is_some();
    let vision = if wrapped {
        root.get("vision_config").unwrap_or(&serde_json::Value::Null)
    } else {
        &serde_json::Value::Null
    };
    if !vision.is_null() && !vision.is_object() {
        return Err(p.reject("vision_config").into());
    }
    let stray = if wrapped {
        text.get("vision_config")
    } else {
        root.get("vision_config")
    };
    if stray.is_some_and(|v| !v.is_null()) {
        return Err(p.reject("vision_config").into());
    }
    if wrapped {
        fields::known(
            &root,
            &[
                "model_type",
                "text_config",
                "vision_config",
                "architectures",
                "torch_dtype",
                "dtype",
                "transformers_version",
                "_name_or_path",
                "_commit_hash",
                "quantization",
                "quantization_config",
                "eos_token_id",
                "bos_token_id",
                "pad_token_id",
                "tie_word_embeddings",
                "image_token_id",
                "video_token_id",
                "vision_start_token_id",
                "vision_end_token_id",
                "language_model_only",
            ],
            p,
        )?;
    }
    fields::known(
        &text,
        &[
            "model_type",
            "architectures",
            "torch_dtype",
            "dtype",
            "transformers_version",
            "_name_or_path",
            "_commit_hash",
            "hidden_size",
            "vocab_size",
            "num_hidden_layers",
            "intermediate_size",
            "max_position_embeddings",
            "rms_norm_eps",
            "hidden_act",
            "attention_bias",
            "attention_dropout",
            "attn_output_gate",
            "use_cache",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "rope_parameters",
            "rope_scaling",
            "linear_num_key_heads",
            "linear_num_value_heads",
            "linear_key_head_dim",
            "linear_value_head_dim",
            "linear_conv_kernel_dim",
            "mamba_ssm_dtype",
            "hc_count",
            "hc_lowrank",
            "indexer_n_heads",
            "indexer_kv_heads",
            "indexer_head_dim",
            "indexer_budget",
            "indexer_compress_ratio",
            "output_gate_type",
            "layer_types",
            "full_attention_interval",
            "ple_layer_ids",
            "ple_embed_dim",
            "ple_conv_kernel_size",
            "ngram_size",
            "heads_per_ngram",
            "ngram_vocab_size_base",
            "make_ngram_vocab_size_divisible_by",
            "split_ngram_parts",
            "seed",
            "eos_token_id",
            "bos_token_id",
            "pad_token_id",
            "tie_word_embeddings",
            "initializer_range",
            "num_experts",
            "num_experts_per_tok",
            "moe_intermediate_size",
            "shared_expert_intermediate_size",
            "decoder_sparse_step",
            "mlp_only_layers",
            "mlp_layer_types",
            "mtp_num_hidden_layers",
            "mtp",
            "quantization",
            "norm_topk_prob",
            "mtp_use_dedicated_embeddings",
            "partial_rotary_factor",
            "router_aux_loss_coef",
            "output_router_logits",
            "quantization_config",
            "vision_config",
            "norm_weight_mode",
        ],
        p,
    )?;
    let router_fields = [
        "num_experts",
        "num_experts_per_tok",
        "moe_intermediate_size",
        "shared_expert_intermediate_size",
    ];
    let intermediate = fields::int(&text, if moe { "moe_intermediate_size" } else { "intermediate_size" }, p)?;
    if moe {
        // Both routed kernels implement eight normalized choices from 256 experts.
        if fields::int(&text, "num_experts", p)? != moe_geometry::EXPERTS {
            return Err(p.reject("num_experts").into());
        }
        if fields::int(&text, "num_experts_per_tok", p)? != moe_geometry::TOP {
            return Err(p.reject("num_experts_per_tok").into());
        }
        if intermediate != moe_geometry::INTERMEDIATE {
            return Err(p.reject("moe_intermediate_size").into());
        }
        if fields::int(&text, "shared_expert_intermediate_size", p)? != intermediate {
            return Err(p.reject("shared_expert_intermediate_size").into());
        }
        fields::fixed(
            &text,
            "norm_topk_prob",
            &serde_json::Value::Bool(true),
            p,
        )?;
    } else {
        for name in router_fields {
            if text.get(name).is_some_and(|v| !v.is_null()) {
                return Err(p.reject(name).into());
            }
        }
        for name in [
            "norm_topk_prob",
            "mtp_use_dedicated_embeddings",
            "partial_rotary_factor",
            "router_aux_loss_coef",
            "output_router_logits",
        ] {
            if text.contains_key(name) {
                return Err(p.reject(name).into());
            }
        }
        if root.contains_key("language_model_only") {
            return Err(p.reject("language_model_only").into());
        }
    }
    for name in ["decoder_sparse_step", "mlp_only_layers", "rope_scaling"] {
        if text.get(name).is_some_and(|v| !v.is_null()) {
            return Err(p.reject(name).into());
        }
    }
    // MTP layers only draft; the reference text model ignores `mtp.*`, so
    // plain decoding leaves them unread.
    let mtp_layers = fields::natural(&text, "mtp_num_hidden_layers", 0, p)?;
    if let Some(v) = text.get("mtp") {
        if !v.is_null() && (!moe || !v.is_object()) {
            return Err(p.reject("mtp").into());
        }
    }
    fields::fixed(&text, "hidden_act", &serde_json::Value::String("silu".into()), p)?;
    fields::fixed(&text, "attention_bias", &serde_json::Value::Bool(false), p)?;
    fields::fixed(&text, "attn_output_gate", &serde_json::Value::Bool(true), p)?;
    fields::fixed(
        &text,
        "mamba_ssm_dtype",
        &serde_json::Value::String("float32".into()),
        p,
    )?;
    if let Some(v) = text.get("attention_dropout") {
        if fields::number(v, "attention_dropout", p)? != 0.0 {
            return Err(p.reject("attention_dropout").into());
        }
    }
    let h = fields::int(&text, "hidden_size", p)?;
    let nh = fields::int(&text, "num_attention_heads", p)?;
    let nkv = fields::int(&text, "num_key_value_heads", p)?;
    let hd = fields::int(&text, "head_dim", p)?;
    let Some(rope_v) = text.get("rope_parameters") else {
        return Err(p.reject("rope_parameters").into());
    };
    let rope = fields::object(rope_v, "rope_parameters", p)?;
    fields::known(
        &rope,
        &[
            "rope_type",
            "type",
            "factor",
            "partial_rotary_factor",
            "rope_theta",
            "mrope_section",
            "mrope_interleaved",
        ],
        p,
    )?;
    fields::fixed(&rope, "rope_type", &serde_json::Value::String("default".into()), p)?;
    fields::fixed(&rope, "type", &serde_json::Value::String("default".into()), p)?;
    if let Some(v) = rope.get("factor") {
        if fields::number(v, "rope_parameters.factor", p)? != 1.0 {
            return Err(p.reject("rope_parameters.factor").into());
        }
    }
    let interleaved = rope.get("mrope_interleaved").unwrap_or(&serde_json::Value::Null);
    if !interleaved.is_null() && !interleaved.is_boolean() {
        return Err(p.reject("rope_parameters.mrope_interleaved").into());
    }
    let Some(v) = rope.get("partial_rotary_factor") else {
        return Err(p.reject("partial_rotary_factor").into());
    };
    let part = fields::number(v, "partial_rotary_factor", p)?;
    let Some(v) = rope.get("rope_theta") else {
        return Err(p.reject("rope_theta").into());
    };
    let theta = fields::number(v, "rope_theta", p)?;
    if !(0.0..=1.0).contains(&part) || theta <= 0.0 {
        return Err(p.reject("rope_parameters").into());
    }
    let rd = hd as f64 * part;
    if rd != rd.floor() || rd > u32::MAX as f64 {
        return Err(p.reject("partial_rotary_factor").into());
    }
    let rotary = rd as usize;
    // Text tokens carry one position on all three axes, so any section
    // split gives plain RoPE's angles exactly.
    if let Some(v) = rope.get("mrope_section") {
        if !v.is_null() {
            section(v, p)?;
        }
    }
    let Some(v) = text.get("rms_norm_eps") else {
        return Err(p.reject("rms_norm_eps").into());
    };
    let eps = fields::number(v, "rms_norm_eps", p)?;
    if eps <= 0.0 || eps > f32::MAX as f64 || (eps as f32) == 0.0 {
        return Err(p.reject("rms_norm_eps").into());
    }
    let gate = text.get("output_gate_type").unwrap_or(&serde_json::Value::Null);
    let norm_weights = text.get("norm_weight_mode");
    // The released Qwen4 schema has no per-layer lexical embeddings; the
    // earlier one declares them all.
    let lexical_schema = text.get("ple_layer_ids").is_some();
    let root_tied = fields::flag(&root, "tie_word_embeddings", false, p)?;
    let tied = fields::flag(&text, "tie_word_embeddings", root_tied, p)?;
    if text.get("tie_word_embeddings").is_some()
        && root.get("tie_word_embeddings").is_some()
        && tied != root_tied
    {
        return Err(p.reject("tie_word_embeddings").into());
    }
    let gate = if gate.is_null() || fields::word(gate, "silu") {
        Gate::Silu
    } else if fields::word(gate, "sigmoid") {
        Gate::Sigmoid
    } else {
        return Err(p.reject("output_gate_type").into());
    };
    let norm_weights = match norm_weights {
        Some(v) => {
            if fields::word(v, "hf_gamma") {
                NormWeights::HfGamma
            } else if fields::word(v, "scale") {
                NormWeights::Scale
            } else {
                return Err(p.reject("norm_weight_mode").into());
            }
        }
        None => NormWeights::HfGamma,
    };
    let mut c = Config {
        hidden: h,
        vocab: fields::int(&text, "vocab_size", p)?,
        layers: fields::int(&text, "num_hidden_layers", p)?,
        intermediate,
        experts: if moe { fields::int(&text, "num_experts", p)? } else { 0 },
        top_k: if moe { fields::int(&text, "num_experts_per_tok", p)? } else { 0 },
        context: fields::int(&text, "max_position_embeddings", p)?,
        heads: nh,
        kv_heads: nkv,
        head_dim: hd,
        rotary,
        theta,
        eps: eps as f32,
        key_heads: fields::int(&text, "linear_num_key_heads", p)?,
        value_heads: fields::int(&text, "linear_num_value_heads", p)?,
        key_dim: fields::int(&text, "linear_key_head_dim", p)?,
        value_dim: fields::int(&text, "linear_value_head_dim", p)?,
        conv: fields::int(&text, "linear_conv_kernel_dim", p)?,
        streams: fields::int(&text, "hc_count", p)?,
        lowrank: fields::int(&text, "hc_lowrank", p)?,
        index_heads: fields::int(&text, "indexer_n_heads", p)?,
        index_dim: fields::int(&text, "indexer_head_dim", p)?,
        index_budget: fields::int(&text, "indexer_budget", p)?,
        index_ratio: fields::int(&text, "indexer_compress_ratio", p)?,
        gate,
        norm_weights,
        norm_explicit: text.get("norm_weight_mode").is_some(),
        ple_dim: lexical_field(&text, "ple_embed_dim", lexical_schema, p)?,
        ple_conv: lexical_field(&text, "ple_conv_kernel_size", lexical_schema, p)?,
        ngram: lexical_field(&text, "ngram_size", lexical_schema, p)?,
        ngram_heads: lexical_field(&text, "heads_per_ngram", lexical_schema, p)?,
        ngram_vocab: lexical_field(&text, "ngram_vocab_size_base", lexical_schema, p)?,
        ngram_parts: lexical_field(&text, "split_ngram_parts", lexical_schema, p)?,
        ngram_divisor: lexical_field(
            &text,
            "make_ngram_vocab_size_divisible_by",
            lexical_schema,
            p,
        )?,
        seed: fields::natural(&text, "seed", 1234, p)? as u64,
        vision: !vision.is_null(),
        mtp_layers,
        eos: [0; 16],
        eos_count: 0,
        ple_eos: 0,
        tie_embeddings: tied,
        kinds: [Kind::default(); MAX_LAYERS],
        ple: [false; MAX_LAYERS],
        ple_count: 0,
        quant: if wrapped {
            quant::parse(&root, &text, p)?
        } else {
            quant::parse(&root, &root, p)?
        },
        root,
        text,
    };
    if c.layers > MAX_LAYERS {
        return Err(p.reject("num_hidden_layers").into());
    }
    if nh % nkv != 0 {
        return Err(p.reject("num_key_value_heads").into());
    }
    if c.value_heads % c.key_heads != 0 {
        return Err(p.reject("linear_num_value_heads").into());
    }
    if c.streams <= 1 {
        return Err(p.reject("hc_count").into());
    }
    if c.conv < 2 {
        return Err(p.reject("linear_conv_kernel_dim").into());
    }
    if fields::int(&c.text.clone(), "indexer_kv_heads", p)? != 1 {
        return Err(p.reject("indexer_kv_heads").into());
    }
    if c.index_budget % c.index_ratio != 0 {
        return Err(p.reject("indexer_budget").into());
    }
    if rotary % 2 != 0 || rotary > hd || rotary > c.index_dim {
        return Err(p.reject("partial_rotary_factor").into());
    }
    // Check all products before any runtime-sized state or tensor allocation.
    for pair in [
        (h, c.streams),
        (c.key_heads, c.key_dim),
        (c.value_heads, c.value_dim),
        (nh, hd),
        (nkv, hd),
        (c.intermediate, h),
        (c.vocab, h),
        (c.layers, c.context),
    ] {
        if pair.0.checked_mul(pair.1).is_none() {
            return Err(p.reject("dimensions").into());
        }
    }
    {
        let keys = 2usize
            .checked_mul(c.key_width())
            .ok_or_else(|| p.reject("linear_key_head_dim"))?;
        if c.value_width().checked_add(keys).is_none() {
            return Err(p.reject("linear_value_head_dim").into());
        }
    }
    let signed_max = i32::MAX as usize;
    if c.wide() > signed_max
        || c.conv_width() > signed_max
        || (nh * hd) > signed_max / 2
        || c.context > signed_max
        || c.layers > signed_max
    {
        return Err(p.reject("dimensions").into());
    }
    let index_width = (c.index_heads + 1)
        .checked_mul(c.index_dim)
        .ok_or_else(|| p.reject("indexer_head_dim"))?;
    if index_width > signed_max
        || c.lowrank > signed_max
        || c.intermediate > signed_max
        || c.vocab > signed_max
    {
        return Err(p.reject("dimensions").into());
    }
    if c.wide().checked_mul(c.lowrank).is_none() {
        return Err(p.reject("hc_lowrank").into());
    }
    if c.wide().checked_mul(c.context).is_none() {
        return Err(p.reject("max_position_embeddings").into());
    }
    let Some(kinds) = c.text.get("layer_types") else {
        return Err(p.reject("layer_types").into());
    };
    let Some(kinds) = kinds.as_array().filter(|a| a.len() == c.layers) else {
        return Err(p.reject("layer_types").into());
    };
    for (i, v) in kinds.iter().enumerate() {
        c.kinds[i] = if fields::word(v, "linear_attention") {
            Kind::LinearAttention
        } else if fields::word(v, "indexed_attention") || fields::word(v, "full_attention") {
            Kind::IndexedAttention
        } else {
            return Err(p.reject("layer_types").into());
        };
    }
    if c.text.get("full_attention_interval").is_some() {
        let interval = fields::int(&c.text.clone(), "full_attention_interval", p)?;
        for (i, kind) in c.kinds[..c.layers].iter().enumerate() {
            if (*kind == Kind::IndexedAttention) != ((i + 1) % interval == 0) {
                return Err(p.reject("full_attention_interval").into());
            }
        }
    }
    if let Some(v) = c.text.get("mlp_layer_types") {
        let Some(list) = v.as_array().filter(|a| a.len() == c.layers) else {
            return Err(p.reject("mlp_layer_types").into());
        };
        for kind in list {
            if !fields::word(kind, "dense") {
                return Err(p.reject("mlp_layer_types").into());
            }
        }
    }
    if let Some(ple) = c.text.get("ple_layer_ids") {
        let Some(list) = ple.as_array() else {
            return Err(p.reject("ple_layer_ids").into());
        };
        for v in list {
            let Some(id) = v.as_i64().filter(|n| *n > 0 && *n as usize <= c.layers) else {
                return Err(p.reject("ple_layer_ids").into());
            };
            let i = id as usize - 1;
            if c.kinds[i] != Kind::LinearAttention || c.ple[i] {
                return Err(p.reject("ple_layer_ids").into());
            }
            c.ple[i] = true;
            c.ple_count += 1;
        }
    }
    if lexical_schema {
        lexical_checks(&c, p)?;
    }
    {
        let mut eos = c.eos;
        let mut count = c.eos_count;
        let source = c
            .root
            .get("eos_token_id")
            .or_else(|| c.text.get("eos_token_id"))
            .cloned();
        read_eos(source.as_ref(), c.vocab, &mut eos, &mut count, p, "eos_token_id")?;
        c.eos = eos;
        c.eos_count = count;
    }
    let mut lexical = [0u32; 16];
    let mut lexical_count = 0usize;
    let lexical_name: &str = if c.root.get("text_config").is_some() {
        "text_config.eos_token_id"
    } else {
        "eos_token_id"
    };
    read_eos(
        c.text.get("eos_token_id"),
        c.vocab,
        &mut lexical,
        &mut lexical_count,
        p,
        lexical_name,
    )?;
    if c.ple_count > 0 && lexical_count == 0 {
        return Err(p.reject(lexical_name).into());
    }
    if lexical_count > 0 {
        c.ple_eos = lexical[0];
    }
    Ok(c)
}

/// The lexical schema's own rules (upstream config.zig:285 lexicalChecks).
fn lexical_checks(c: &Config, p: &mut Problem) -> Result<(), UnsupportedQwen4> {
    if c.ngram < 2 || c.ple_conv < 2 {
        return Err(p.reject("ngram_size"));
    }
    if c.ngram > 16 {
        return Err(p.reject("ngram_size"));
    }
    if c.ngram_heads > 16 {
        return Err(p.reject("heads_per_ngram"));
    }
    if c.ngram_vocab > u32::MAX as usize {
        return Err(p.reject("ngram_vocab_size_base"));
    }
    if c.ngram_parts > 65536 || c.ngram_divisor > 65536 {
        return Err(p.reject("ngram_vocab_size_base"));
    }
    let ng = (c.ngram - 1)
        .checked_mul(c.ngram_heads)
        .ok_or_else(|| p.reject("heads_per_ngram"))?;
    if c.ple_dim % ng != 0 {
        return Err(p.reject("ple_embed_dim"));
    }
    Ok(())
}

/// Required under the earlier lexical schema; zero and never read under
/// the released one (upstream config.zig:296 lexicalField).
fn lexical_field(
    text: &Object,
    field: &str,
    required: bool,
    p: &mut Problem,
) -> Result<usize, UnsupportedQwen4> {
    if required {
        fields::int(text, field, p)
    } else {
        Ok(0)
    }
}

/// `mrope_section`: three axis widths. Text positions make every split
/// plain RoPE, so only the form is checked (upstream config.zig:301
/// section).
fn section(v: &serde_json::Value, p: &mut Problem) -> Result<(), UnsupportedQwen4> {
    let Some(list) = v.as_array().filter(|a| a.len() == 3) else {
        return Err(p.reject("rope_parameters.mrope_section"));
    };
    for w in list {
        if w.as_i64().is_none_or(|n| n < 0) {
            return Err(p.reject("rope_parameters.mrope_section"));
        }
    }
    Ok(())
}

/// The eos ids: a scalar or an array, each a non-negative integer under the vocab
/// (upstream config.zig:306 readEos).
fn read_eos(
    value: Option<&serde_json::Value>,
    vocab: usize,
    out: &mut [u32; 16],
    count: &mut usize,
    p: &mut Problem,
    field: &str,
) -> Result<(), UnsupportedQwen4> {
    let Some(v) = value else {
        return Ok(());
    };
    if v.is_null() {
        return Ok(());
    }
    let ids: Vec<&serde_json::Value> = match v {
        serde_json::Value::Array(items) => items.iter().collect(),
        other => vec![other],
    };
    if ids.len() > out.len() {
        return Err(p.reject(field));
    }
    for id in ids {
        let Some(n) = id.as_i64().filter(|n| *n >= 0 && *n < vocab as i64 && *n <= u32::MAX as i64) else {
            return Err(p.reject(field));
        };
        out[*count] = n as u32;
        *count += 1;
    }
    Ok(())
}
