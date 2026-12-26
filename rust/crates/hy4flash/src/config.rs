//! Hy4-flash text config schema, numeric parsing and architecture validation.
//!
//! Port of `zig/src/families/hy4_flash/config.zig` (313 lines), reading
//! numeric text like `config_number.zig` (62 lines). The old decoder
//! comparison in the upstream test (stringifying a `std.json` struct) is
//! mirrored as structural equality between the baseline fixture parse and
//! each numeric variant; a port-added test pins the same fields.

use std::collections::BTreeMap;

use serde_json::{Map, Value};

/// Upstream: `config.zig:4  pub const Attention`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Attention {
    SlidingAttention,
    DeepseekSparseAttention,
}

/// Upstream: `config.zig:5  pub const FeedForward`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FeedForward {
    Dense,
    Sparse,
}

/// Upstream: `config.zig:7  pub const HeadShape`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeadShape {
    pub heads: u32,
    pub non_rotary: u32,
    pub rotary: u32,
    pub value: u32,
}

impl HeadShape {
    /// Upstream: `config.zig:13  HeadShape.queryRows`.
    #[must_use]
    pub fn query_rows(self) -> u32 {
        self.heads * (self.non_rotary + self.rotary)
    }

    /// Upstream: `config.zig:17  HeadShape.kvRows`.
    #[must_use]
    pub fn kv_rows(self) -> u32 {
        self.heads * (self.non_rotary + self.value)
    }
}

/// The config's refusals (upstream's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    WrongFamily,
    BadArchitecture,
    BadExpertGeometry,
    BadSparseGeometry,
    BadEngramGeometry,
    BadDraftGeometry,
    BadConfig,
    MissingField,
    LengthMismatch,
    UnexpectedToken,
    InvalidEnumTag,
    UnsupportedHy4Rotary,
    InvalidCharacter,
    InvalidNumber,
    Overflow,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::WrongFamily => "WrongFamily",
            Error::BadArchitecture => "BadArchitecture",
            Error::BadExpertGeometry => "BadExpertGeometry",
            Error::BadSparseGeometry => "BadSparseGeometry",
            Error::BadEngramGeometry => "BadEngramGeometry",
            Error::BadDraftGeometry => "BadDraftGeometry",
            Error::BadConfig => "BadConfig",
            Error::MissingField => "MissingField",
            Error::LengthMismatch => "LengthMismatch",
            Error::UnexpectedToken => "UnexpectedToken",
            Error::InvalidEnumTag => "InvalidEnumTag",
            Error::UnsupportedHy4Rotary => "UnsupportedHy4Rotary",
            Error::InvalidCharacter => "InvalidCharacter",
            Error::InvalidNumber => "InvalidNumber",
            Error::Overflow => "Overflow",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// A JSON number or numeric string's text (`config_number.zig:3 numberText`).
fn number_text(v: &Value) -> Result<String, Error> {
    match v {
        Value::Number(n) => Ok(n.to_string()),
        Value::String(s) => Ok(s.clone()),
        _ => Err(Error::UnexpectedToken),
    }
}

/// Python-int conversion with zero-only fractions and exponent
/// (`config_number.zig:8 unsigned`).
fn unsigned<T: TryFrom<u64>>(v: &Value) -> Result<T, Error> {
    let text = number_text(v)?;
    if let Ok(n) = text.parse::<u64>() {
        return T::try_from(n).map_err(|_| Error::Overflow);
    }
    let bytes = text.as_bytes();
    if bytes.is_empty() {
        return Err(Error::UnexpectedToken);
    }
    let negative = bytes[0] == b'-';
    let start = usize::from(negative || bytes[0] == b'+');
    let exp_pos = text[start..]
        .find(['e', 'E'])
        .map(|i| i + start)
        .unwrap_or(text.len());
    let exponent: i64 = if exp_pos < text.len() {
        text[exp_pos + 1..]
            .parse::<i32>()
            .map_err(|_| Error::InvalidCharacter)?
            .into()
    } else {
        0
    };
    let mut digits = 0usize;
    let mut frac = 0usize;
    let mut dot = false;
    let mut nonzero = false;
    for ch in text[start..exp_pos].bytes() {
        if ch == b'.' && !dot {
            dot = true;
            continue;
        }
        if !ch.is_ascii_digit() {
            return Err(Error::InvalidCharacter);
        }
        digits += 1;
        if dot {
            frac += 1;
        }
        nonzero = nonzero || ch != b'0';
    }
    if digits == 0 {
        return Err(Error::InvalidCharacter);
    }
    if !nonzero {
        return T::try_from(0u64).map_err(|_| Error::Overflow);
    }
    if negative {
        return Err(Error::Overflow);
    }
    let scale = exponent - frac as i64;
    let discarded: usize = if scale < 0 { (-scale) as usize } else { 0 };
    if discarded >= digits {
        return Err(Error::InvalidNumber);
    }
    let kept = digits - discarded;
    let mut n: u64 = 0;
    let mut index: usize = 0;
    for ch in text[start..exp_pos].bytes() {
        if ch == b'.' {
            continue;
        }
        if index < kept {
            n = n
                .checked_mul(10)
                .and_then(|x| x.checked_add(u64::from(ch - b'0')))
                .ok_or(Error::Overflow)?;
        } else if ch != b'0' {
            return Err(Error::InvalidNumber);
        }
        index += 1;
    }
    if scale > 20 {
        return Err(Error::Overflow);
    }
    let mut shift: i64 = 0;
    while shift < scale {
        n = n.checked_mul(10).ok_or(Error::Overflow)?;
        shift += 1;
    }
    T::try_from(n).map_err(|_| Error::Overflow)
}

fn parse_uint<T: TryFrom<u64>>(v: &Value) -> Result<T, Error> {
    unsigned(v).map_err(|e| match e {
        Error::Overflow => Error::Overflow,
        _ => Error::UnexpectedToken,
    })
}

fn parse_float<T: std::str::FromStr>(v: &Value) -> Result<T, Error> {
    number_text(v)?.parse::<T>().map_err(|_| Error::UnexpectedToken)
}

fn parse_bool(v: &Value) -> Result<bool, Error> {
    v.as_bool().ok_or(Error::UnexpectedToken)
}

fn parse_string(v: &Value) -> Result<String, Error> {
    v.as_str().map(str::to_owned).ok_or(Error::UnexpectedToken)
}

fn object(v: &Value) -> Result<&Map<String, Value>, Error> {
    v.as_object().ok_or(Error::UnexpectedToken)
}

fn field<'a>(obj: &'a Map<String, Value>, name: &str) -> Result<&'a Value, Error> {
    obj.get(name).ok_or(Error::MissingField)
}

fn parse_enum<T: Copy>(v: &Value, variants: &[(&str, T)]) -> Result<T, Error> {
    let text = number_text(v)?;
    if let Some((_, tag)) = variants.iter().find(|(n, _)| *n == text) {
        return Ok(*tag);
    }
    if text.contains('.') || text.contains(['e', 'E']) && text.parse::<i64>().is_err() {
        return Err(Error::InvalidEnumTag);
    }
    let n = text.parse::<i64>().map_err(|_| Error::InvalidEnumTag)?;
    let index = usize::try_from(n).map_err(|_| Error::InvalidEnumTag)?;
    variants
        .get(index)
        .map(|(_, t)| *t)
        .ok_or(Error::InvalidEnumTag)
}

fn parse_layer_types(v: &Value) -> Result<Vec<Attention>, Error> {
    let items = v.as_array().ok_or(Error::UnexpectedToken)?;
    items
        .iter()
        .map(|x| {
            parse_enum(
                x,
                &[
                    ("sliding_attention", Attention::SlidingAttention),
                    ("deepseek_sparse_attention", Attention::DeepseekSparseAttention),
                ],
            )
        })
        .collect()
}

fn parse_feed_forward(v: &Value) -> Result<Vec<FeedForward>, Error> {
    let items = v.as_array().ok_or(Error::UnexpectedToken)?;
    items
        .iter()
        .map(|x| {
            parse_enum(
                x,
                &[("dense", FeedForward::Dense), ("sparse", FeedForward::Sparse)],
            )
        })
        .collect()
}

fn parse_u32_list(v: &Value) -> Result<Vec<u32>, Error> {
    let items = v.as_array().ok_or(Error::UnexpectedToken)?;
    items.iter().map(parse_uint::<u32>).collect()
}

fn parse_engram_vocab(v: &Value) -> Result<BTreeMap<String, Vec<Vec<u32>>>, Error> {
    let obj = object(v)?;
    let mut out = BTreeMap::new();
    for (key, value) in obj {
        let orders = value.as_array().ok_or(Error::UnexpectedToken)?;
        let mut parsed = Vec::with_capacity(orders.len());
        for order in orders {
            parsed.push(parse_u32_list(order)?);
        }
        out.insert(key.clone(), parsed);
    }
    Ok(out)
}

/// Upstream: `config.zig:34  pub const Text`.
#[derive(Clone, Debug, PartialEq)]
pub struct Text {
    pub hidden_size: u32,
    pub intermediate_size: u32,
    pub moe_intermediate_size: u32,
    pub routed_expert_hidden_size: u32,
    pub num_hidden_layers: u32,
    pub vocab_size: u32,
    pub max_position_embeddings: u32,
    pub q_lora_rank: u32,
    pub kv_lora_rank: u32,
    pub num_attention_heads: u32,
    pub qk_nope_head_dim: u32,
    pub qk_rope_head_dim: u32,
    pub v_head_dim: u32,
    pub swa_num_attention_heads: u32,
    pub swa_qk_nope_head_dim: u32,
    pub swa_qk_rope_head_dim: u32,
    pub swa_v_head_dim: u32,
    pub sliding_window: u32,
    pub compressed_indexer_compress_ratio: u32,
    pub compressed_indexer_num_attention_heads: u32,
    pub compressed_indexer_head_dim: u32,
    pub compressed_indexer_group_topk: u32,
    pub compressed_indexer_candidate_topk: u32,
    pub n_routed_experts: u32,
    pub num_experts_per_tok: u32,
    pub n_shared_experts: u32,
    pub n_group: u32,
    pub topk_group: u32,
    pub norm_topk_prob: bool,
    pub swiglu_limit: f32,
    pub routed_scaling_factor: f32,
    pub enable_ihc: bool,
    pub hc_mult: u32,
    pub hc_eps: f32,
    pub hc_magnitude: f32,
    pub rms_norm_eps: f32,
    pub rope_parameters: RopeParameters,
    pub layer_types: Vec<Attention>,
    pub mlp_layer_types: Vec<FeedForward>,
    pub engram_layer_ids: Vec<u32>,
    pub engram_max_ngram_size: u32,
    pub engram_n_head_per_ngram: u32,
    pub engram_n_embed_per_ngram: u32,
    pub engram_pad_id: u32,
    pub engram_seed: u64,
    pub engram_fp8_embedding: bool,
    pub engram_lookup_table_size: u32,
    pub engram_layer_head_vocab_sizes: BTreeMap<String, Vec<Vec<u32>>>,
}

/// Upstream: `config.zig:76  rope_parameters`.
#[derive(Clone, Debug, PartialEq)]
pub struct RopeParameters {
    pub sliding_attention: crate::rope::Config,
    pub deepseek_sparse_attention: crate::rope::Config,
}

impl Text {
    /// Upstream: `config.zig:78  Text.rotary`.
    ///
    /// # Errors
    /// [`Error::UnsupportedHy4Rotary`] for a width or mRoPE config the kernel
    /// cannot run.
    pub fn rotary(&self, attention: Attention) -> Result<crate::rope::Parameters, Error> {
        match attention {
            Attention::SlidingAttention => self
                .rope_parameters
                .sliding_attention
                .parameters(self.swa_qk_rope_head_dim)
                .map_err(|_| Error::UnsupportedHy4Rotary),
            Attention::DeepseekSparseAttention => self
                .rope_parameters
                .deepseek_sparse_attention
                .parameters(self.qk_rope_head_dim)
                .map_err(|_| Error::UnsupportedHy4Rotary),
        }
    }

    /// Upstream: `config.zig:85  Text.headShape`.
    #[must_use]
    pub fn head_shape(&self, layer: u32) -> HeadShape {
        match self.layer_types[layer as usize] {
            Attention::SlidingAttention => HeadShape {
                heads: self.swa_num_attention_heads,
                non_rotary: self.swa_qk_nope_head_dim,
                rotary: self.swa_qk_rope_head_dim,
                value: self.swa_v_head_dim,
            },
            Attention::DeepseekSparseAttention => HeadShape {
                heads: self.num_attention_heads,
                non_rotary: self.qk_nope_head_dim,
                rotary: self.qk_rope_head_dim,
                value: self.v_head_dim,
            },
        }
    }

    /// Upstream: `config.zig:101  Text.engramRows`.
    ///
    /// # Errors
    /// [`Error::BadEngramGeometry`] for a missing layer, wrong order
    /// count/head count, or a prime under two; [`Error::Overflow`] past
    /// `usize`.
    pub fn engram_rows(&self, layer: u32) -> Result<usize, Error> {
        let orders = self
            .engram_layer_head_vocab_sizes
            .get(&layer.to_string())
            .ok_or(Error::BadEngramGeometry)?;
        if self.engram_max_ngram_size < 2
            || orders.len() != (self.engram_max_ngram_size - 1) as usize
        {
            return Err(Error::BadEngramGeometry);
        }
        let mut rows: usize = 0;
        for heads in orders {
            if heads.len() != self.engram_n_head_per_ngram as usize {
                return Err(Error::BadEngramGeometry);
            }
            for &prime in heads {
                if prime < 2 {
                    return Err(Error::BadEngramGeometry);
                }
                rows = rows.checked_add(prime as usize).ok_or(Error::Overflow)?;
            }
        }
        Ok(rows)
    }
}

/// Upstream: `config.zig:123  quantization`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Quantization {
    pub bits: u8,
    pub group_size: u16,
    pub mode: String,
}

/// Upstream: `config.zig:142  vision_config`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Vision {
    pub hidden_size: u32,
    pub num_hidden_layers: u32,
    pub num_attention_heads: u32,
    pub out_hidden_size: u32,
    pub patch_size: u32,
    pub spatial_merge_size: u32,
}

/// Upstream: `config.zig:150  speculative_config`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Speculative {
    pub method: String,
    pub num_speculative_tokens: u32,
}

/// Upstream: `config.zig:138  pub const Model`.
#[derive(Clone, Debug, PartialEq)]
pub struct Model {
    pub model_type: String,
    pub quantization: Option<Quantization>,
    pub text_config: Text,
    pub vision_config: Vision,
    pub speculative_config: Speculative,
    pub dfly_num_hidden_layers: u32,
    pub dfly_intermediate_size: Option<u32>,
    pub dfly_target_index_topk: u32,
    pub dfly_target_index_layer: Vec<u32>,
    pub dfly_target_kv_layers: Vec<u32>,
    pub dfly_enable_hidden_correction: bool,
    pub dfly_mask_token_id: u32,
    pub dfly_mtp_fusion: String,
}

impl Model {
    /// Upstream: `config.zig:162  Model.validate`.
    ///
    /// # Errors
    /// The first family, architecture, expert, sparse-index, Engram or
    /// draft-geometry refusal.
    pub fn validate(&self) -> Result<(), Error> {
        if self.model_type != "hy_v4_flash" {
            return Err(Error::WrongFamily);
        }
        let t = &self.text_config;
        t.rotary(Attention::SlidingAttention)?;
        t.rotary(Attention::DeepseekSparseAttention)?;
        if t.layer_types.is_empty()
            || t.layer_types.len() != t.num_hidden_layers as usize
            || t.mlp_layer_types.len() != t.num_hidden_layers as usize
            || t.hidden_size == 0
            || t.q_lora_rank == 0
            || t.kv_lora_rank == 0
            || t.sliding_window == 0
            || !t.enable_ihc
            || t.hc_mult == 0
            || self.vision_config.out_hidden_size != t.hidden_size
        {
            return Err(Error::BadArchitecture);
        }
        if t.num_experts_per_tok == 0
            || t.num_experts_per_tok > t.n_routed_experts
            || t.routed_expert_hidden_size == 0
            || t.moe_intermediate_size == 0
            || t.n_group != 1
            || t.topk_group != 1
            || !t.norm_topk_prob
            || !t.swiglu_limit.is_finite()
            || t.swiglu_limit <= 0.0
            || !t.routed_scaling_factor.is_finite()
            || t.routed_scaling_factor <= 0.0
        {
            return Err(Error::BadExpertGeometry);
        }
        if t.compressed_indexer_compress_ratio == 0
            || t.compressed_indexer_group_topk == 0
            || u64::from(t.compressed_indexer_compress_ratio)
                * u64::from(t.compressed_indexer_group_topk)
                != u64::from(t.compressed_indexer_candidate_topk)
        {
            return Err(Error::BadSparseGeometry);
        }
        if t.engram_max_ngram_size < 2
            || t.engram_n_head_per_ngram == 0
            || t.engram_n_embed_per_ngram == 0
            || t.engram_n_embed_per_ngram % t.engram_n_head_per_ngram != 0
            || t.engram_pad_id >= t.vocab_size
        {
            return Err(Error::BadEngramGeometry);
        }
        let mut previous: u32 = 0;
        for &n in &t.engram_layer_ids {
            if n <= previous || n > t.num_hidden_layers {
                return Err(Error::BadEngramGeometry);
            }
            let _ = t.engram_rows(n)?;
            previous = n;
        }
        if self.speculative_config.method != "dfly"
            || self.dfly_mtp_fusion != "slot0"
            || !self.dfly_enable_hidden_correction
            || self.dfly_num_hidden_layers == 0
            || self.speculative_config.num_speculative_tokens == 0
            || self.dfly_target_kv_layers.len() != self.dfly_num_hidden_layers as usize
            || self.dfly_target_index_layer.len() != self.dfly_num_hidden_layers as usize
            || self.dfly_target_index_topk != t.compressed_indexer_candidate_topk
            || self.dfly_mask_token_id >= t.vocab_size
        {
            return Err(Error::BadDraftGeometry);
        }
        for (&index, &kv) in self
            .dfly_target_index_layer
            .iter()
            .zip(&self.dfly_target_kv_layers)
        {
            if index >= t.num_hidden_layers
                || kv >= t.num_hidden_layers
                || t.layer_types[index as usize] != Attention::DeepseekSparseAttention
            {
                return Err(Error::BadDraftGeometry);
            }
        }
        Ok(())
    }
}

fn read_rope(v: &Value) -> Result<crate::rope::Config, Error> {
    let o = object(v)?;
    let sec = field(o, "mrope_section")?
        .as_array()
        .ok_or(Error::UnexpectedToken)?;
    if sec.len() != 3 {
        return Err(Error::LengthMismatch);
    }
    Ok(crate::rope::Config {
        rope_type: parse_string(field(o, "rope_type")?)?,
        rope_theta: parse_float(field(o, "rope_theta")?)?,
        mrope_interleaved: parse_bool(field(o, "mrope_interleaved")?)?,
        mrope_section: [
            parse_uint(&sec[0])?,
            parse_uint(&sec[1])?,
            parse_uint(&sec[2])?,
        ],
    })
}

fn read_text(v: &Value) -> Result<Text, Error> {
    let o = object(v)?;
    let rp = object(field(o, "rope_parameters")?)?;
    let engram_lookup_table_size = match o.get("engram_lookup_table_size") {
        Some(x) => parse_uint(x)?,
        None => 120_818,
    };
    Ok(Text {
        hidden_size: parse_uint(field(o, "hidden_size")?)?,
        intermediate_size: parse_uint(field(o, "intermediate_size")?)?,
        moe_intermediate_size: parse_uint(field(o, "moe_intermediate_size")?)?,
        routed_expert_hidden_size: parse_uint(field(o, "routed_expert_hidden_size")?)?,
        num_hidden_layers: parse_uint(field(o, "num_hidden_layers")?)?,
        vocab_size: parse_uint(field(o, "vocab_size")?)?,
        max_position_embeddings: parse_uint(field(o, "max_position_embeddings")?)?,
        q_lora_rank: parse_uint(field(o, "q_lora_rank")?)?,
        kv_lora_rank: parse_uint(field(o, "kv_lora_rank")?)?,
        num_attention_heads: parse_uint(field(o, "num_attention_heads")?)?,
        qk_nope_head_dim: parse_uint(field(o, "qk_nope_head_dim")?)?,
        qk_rope_head_dim: parse_uint(field(o, "qk_rope_head_dim")?)?,
        v_head_dim: parse_uint(field(o, "v_head_dim")?)?,
        swa_num_attention_heads: parse_uint(field(o, "swa_num_attention_heads")?)?,
        swa_qk_nope_head_dim: parse_uint(field(o, "swa_qk_nope_head_dim")?)?,
        swa_qk_rope_head_dim: parse_uint(field(o, "swa_qk_rope_head_dim")?)?,
        swa_v_head_dim: parse_uint(field(o, "swa_v_head_dim")?)?,
        sliding_window: parse_uint(field(o, "sliding_window")?)?,
        compressed_indexer_compress_ratio: parse_uint(field(
            o,
            "compressed_indexer_compress_ratio",
        )?)?,
        compressed_indexer_num_attention_heads: parse_uint(field(
            o,
            "compressed_indexer_num_attention_heads",
        )?)?,
        compressed_indexer_head_dim: parse_uint(field(o, "compressed_indexer_head_dim")?)?,
        compressed_indexer_group_topk: parse_uint(field(o, "compressed_indexer_group_topk")?)?,
        compressed_indexer_candidate_topk: parse_uint(field(
            o,
            "compressed_indexer_candidate_topk",
        )?)?,
        n_routed_experts: parse_uint(field(o, "n_routed_experts")?)?,
        num_experts_per_tok: parse_uint(field(o, "num_experts_per_tok")?)?,
        n_shared_experts: parse_uint(field(o, "n_shared_experts")?)?,
        n_group: parse_uint(field(o, "n_group")?)?,
        topk_group: parse_uint(field(o, "topk_group")?)?,
        norm_topk_prob: parse_bool(field(o, "norm_topk_prob")?)?,
        swiglu_limit: parse_float(field(o, "swiglu_limit")?)?,
        routed_scaling_factor: parse_float(field(o, "routed_scaling_factor")?)?,
        enable_ihc: parse_bool(field(o, "enable_ihc")?)?,
        hc_mult: parse_uint(field(o, "hc_mult")?)?,
        hc_eps: parse_float(field(o, "hc_eps")?)?,
        hc_magnitude: parse_float(field(o, "hc_magnitude")?)?,
        rms_norm_eps: parse_float(field(o, "rms_norm_eps")?)?,
        rope_parameters: RopeParameters {
            sliding_attention: read_rope(field(rp, "sliding_attention")?)?,
            deepseek_sparse_attention: read_rope(field(rp, "deepseek_sparse_attention")?)?,
        },
        layer_types: parse_layer_types(field(o, "layer_types")?)?,
        mlp_layer_types: parse_feed_forward(field(o, "mlp_layer_types")?)?,
        engram_layer_ids: parse_u32_list(field(o, "engram_layer_ids")?)?,
        engram_max_ngram_size: parse_uint(field(o, "engram_max_ngram_size")?)?,
        engram_n_head_per_ngram: parse_uint(field(o, "engram_n_head_per_ngram")?)?,
        engram_n_embed_per_ngram: parse_uint(field(o, "engram_n_embed_per_ngram")?)?,
        engram_pad_id: parse_uint(field(o, "engram_pad_id")?)?,
        engram_seed: parse_uint(field(o, "engram_seed")?)?,
        engram_fp8_embedding: parse_bool(field(o, "engram_fp8_embedding")?)?,
        engram_lookup_table_size,
        engram_layer_head_vocab_sizes: parse_engram_vocab(field(
            o,
            "engram_layer_head_vocab_sizes",
        )?)?,
    })
}

fn read_model(v: &Value) -> Result<Model, Error> {
    let o = object(v)?;
    let quantization = match o.get("quantization") {
        None | Some(Value::Null) => None,
        Some(q) => {
            let qo = object(q)?;
            let mode = match qo.get("mode") {
                Some(m) => parse_string(m)?,
                None => "affine".to_owned(),
            };
            Some(Quantization {
                bits: parse_uint(field(qo, "bits")?)?,
                group_size: parse_uint(field(qo, "group_size")?)?,
                mode,
            })
        }
    };
    let vo = object(field(o, "vision_config")?)?;
    let so = object(field(o, "speculative_config")?)?;
    let dfly_intermediate_size = match o.get("dfly_intermediate_size") {
        None | Some(Value::Null) => None,
        Some(x) => Some(parse_uint(x)?),
    };
    Ok(Model {
        model_type: parse_string(field(o, "model_type")?)?,
        quantization,
        text_config: read_text(field(o, "text_config")?)?,
        vision_config: Vision {
            hidden_size: parse_uint(field(vo, "hidden_size")?)?,
            num_hidden_layers: parse_uint(field(vo, "num_hidden_layers")?)?,
            num_attention_heads: parse_uint(field(vo, "num_attention_heads")?)?,
            out_hidden_size: parse_uint(field(vo, "out_hidden_size")?)?,
            patch_size: parse_uint(field(vo, "patch_size")?)?,
            spatial_merge_size: parse_uint(field(vo, "spatial_merge_size")?)?,
        },
        speculative_config: Speculative {
            method: parse_string(field(so, "method")?)?,
            num_speculative_tokens: parse_uint(field(so, "num_speculative_tokens")?)?,
        },
        dfly_num_hidden_layers: parse_uint(field(o, "dfly_num_hidden_layers")?)?,
        dfly_intermediate_size,
        dfly_target_index_topk: parse_uint(field(o, "dfly_target_index_topk")?)?,
        dfly_target_index_layer: parse_u32_list(field(o, "dfly_target_index_layer")?)?,
        dfly_target_kv_layers: parse_u32_list(field(o, "dfly_target_kv_layers")?)?,
        dfly_enable_hidden_correction: parse_bool(field(o, "dfly_enable_hidden_correction")?)?,
        dfly_mask_token_id: parse_uint(field(o, "dfly_mask_token_id")?)?,
        dfly_mtp_fusion: parse_string(field(o, "dfly_mtp_fusion")?)?,
    })
}

/// Parses JSON while keeping every number token's exact source text as a
/// string value (upstream reads config numbers as text, `config_number.zig`).
/// Using `serde_json`'s `arbitrary_precision` feature would change the shared
/// workspace `serde_json` build for every crate, so the tiny parser lives
/// here and only this crate needs the raw number spelling.
fn parse_json_preserving_numbers(bytes: &[u8]) -> Result<Value, Error> {
    struct P<'a> {
        b: &'a [u8],
        i: usize,
    }
    impl P<'_> {
        fn ws(&mut self) {
            while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\t' | b'\r' | b'\n') {
                self.i += 1;
            }
        }
        fn value(&mut self) -> Result<Value, Error> {
            self.ws();
            let Some(&c) = self.b.get(self.i) else {
                return Err(Error::UnexpectedToken);
            };
            match c {
                b'{' => self.object(),
                b'[' => self.array(),
                b'"' => self.string().map(Value::String),
                b't' => self.literal(b"true", Value::Bool(true)),
                b'f' => self.literal(b"false", Value::Bool(false)),
                b'n' => self.literal(b"null", Value::Null),
                b'-' | b'0'..=b'9' => self.number(),
                _ => Err(Error::UnexpectedToken),
            }
        }
        fn literal(&mut self, word: &[u8], v: Value) -> Result<Value, Error> {
            if self.b[self.i..].starts_with(word) {
                self.i += word.len();
                Ok(v)
            } else {
                Err(Error::UnexpectedToken)
            }
        }
        fn string(&mut self) -> Result<String, Error> {
            let start = self.i;
            self.i += 1;
            let mut escaped = false;
            while self.i < self.b.len() {
                let c = self.b[self.i];
                self.i += 1;
                if escaped {
                    escaped = false;
                } else if c == b'\\' {
                    escaped = true;
                } else if c == b'"' {
                    let text = std::str::from_utf8(&self.b[start..self.i])
                        .map_err(|_| Error::UnexpectedToken)?;
                    return serde_json::from_str::<String>(text)
                        .map_err(|_| Error::UnexpectedToken);
                } else if c < 0x20 {
                    return Err(Error::UnexpectedToken);
                }
            }
            Err(Error::UnexpectedToken)
        }
        fn number(&mut self) -> Result<Value, Error> {
            let start = self.i;
            while self.i < self.b.len() {
                let c = self.b[self.i];
                if c.is_ascii_digit() || matches!(c, b'-' | b'+' | b'.' | b'e' | b'E') {
                    self.i += 1;
                } else {
                    break;
                }
            }
            let text = std::str::from_utf8(&self.b[start..self.i])
                .map_err(|_| Error::UnexpectedToken)?
                .to_owned();
            if text.is_empty() {
                return Err(Error::UnexpectedToken);
            }
            Ok(Value::String(text))
        }
        fn array(&mut self) -> Result<Value, Error> {
            self.i += 1;
            let mut out = Vec::new();
            self.ws();
            if self.b.get(self.i) == Some(&b']') {
                self.i += 1;
                return Ok(Value::Array(out));
            }
            loop {
                out.push(self.value()?);
                self.ws();
                match self.b.get(self.i) {
                    Some(b',') => self.i += 1,
                    Some(b']') => {
                        self.i += 1;
                        return Ok(Value::Array(out));
                    }
                    _ => return Err(Error::UnexpectedToken),
                }
            }
        }
        fn object(&mut self) -> Result<Value, Error> {
            self.i += 1;
            let mut out = Map::new();
            self.ws();
            if self.b.get(self.i) == Some(&b'}') {
                self.i += 1;
                return Ok(Value::Object(out));
            }
            loop {
                self.ws();
                if self.b.get(self.i) != Some(&b'"') {
                    return Err(Error::UnexpectedToken);
                }
                let key = self.string()?;
                self.ws();
                if self.b.get(self.i) != Some(&b':') {
                    return Err(Error::UnexpectedToken);
                }
                self.i += 1;
                let val = self.value()?;
                out.insert(key, val);
                self.ws();
                match self.b.get(self.i) {
                    Some(b',') => self.i += 1,
                    Some(b'}') => {
                        self.i += 1;
                        return Ok(Value::Object(out));
                    }
                    _ => return Err(Error::UnexpectedToken),
                }
            }
        }
    }
    let mut p = P { b: bytes, i: 0 };
    let v = p.value()?;
    p.ws();
    if p.i != bytes.len() {
        return Err(Error::UnexpectedToken);
    }
    Ok(v)
}

/// Upstream: `config.zig:236  pub fn parse`.
///
/// # Errors
/// A malformed schema, numeric text, or failed [`Model::validate`].
pub fn parse(bytes: &[u8]) -> Result<Model, Error> {
    let value = parse_json_preserving_numbers(bytes)?;
    let model = read_model(&value)?;
    model.validate()?;
    Ok(model)
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURE: &str = include_str!("../fixtures/config_fixture.json");

    fn expect_equivalent(bytes: &[u8], baseline: &Model) {
        let got = parse(bytes).expect("variant parses");
        assert_eq!(&got, baseline);
    }

    /// Upstream: config.zig:277 "Hy4 config matches the previous decoder
    /// for the checkpoint and numeric variants". The upstream walk compares
    /// Zig's `std.json` struct stringification against `parse`; here each
    /// numeric variant must parse to the baseline fixture's model.
    #[test]
    fn hy4_config_matches_previous_decoder_for_checkpoint_and_numeric_variants() {
        let baseline = parse(FIXTURE.as_bytes()).expect("fixture parses");
        expect_equivalent(FIXTURE.as_bytes(), &baseline);
        let modified = FIXTURE.replace(
            "\"compressed_indexer_candidate_topk\": 2048",
            "\"compressed_indexer_candidate_topk\": \"2.048e3\"",
        );
        assert_ne!(modified, FIXTURE);
        expect_equivalent(modified.as_bytes(), &baseline);
        let seeded = modified.replace(
            "\"engram_seed\": 0",
            "\"engram_seed\": 18446744073709551615.0",
        );
        assert_ne!(seeded, modified);
        let mut seeded_expected = baseline.clone();
        seeded_expected.text_config.engram_seed = u64::MAX;
        expect_equivalent(seeded.as_bytes(), &seeded_expected);
        let quantized = format!(
            "{{\"quantization\": {{\"bits\": 4, \"group_size\": 64}}, \"dfly_intermediate_size\": 8192,{}",
            &seeded[1..]
        );
        let got = parse(quantized.as_bytes()).expect("quantized parses");
        assert_eq!(got.quantization, Some(Quantization {
            bits: 4,
            group_size: 64,
            mode: "affine".to_owned(),
        }));
        assert_eq!(got.dfly_intermediate_size, Some(8192));
        assert_eq!(got.text_config, seeded_expected.text_config);
        assert_eq!(got.dfly_target_index_layer, baseline.dfly_target_index_layer);
    }

    /// Upstream: config.zig:291 "released Hy4-flash geometry".
    #[test]
    fn released_hy4_flash_geometry() {
        let m = parse(FIXTURE.as_bytes()).expect("fixture parses");
        let t = &m.text_config;
        assert_eq!(t.head_shape(0).query_rows(), 8192);
        assert_eq!(t.head_shape(2).query_rows(), 16384);
        assert_eq!(t.head_shape(0).kv_rows(), 14336);
        assert_eq!(t.head_shape(2).kv_rows(), 28672);
        assert_eq!(t.engram_layer_ids, vec![2, 12, 22, 32]);
        assert_eq!(t.engram_rows(32).unwrap(), 165_008_942);
        assert_eq!(m.dfly_target_kv_layers, vec![25, 29, 33, 37, 41]);
        assert_eq!(m.speculative_config.num_speculative_tokens, 5);
        assert_eq!(t.n_routed_experts, 512);
    }

    /// Upstream: config.zig:307 "DFly2 fails closed on a sliding index source".
    #[test]
    fn dfly2_fails_closed_on_sliding_index_source() {
        let mut broken = parse(FIXTURE.as_bytes()).expect("fixture parses");
        broken.dfly_target_index_layer = vec![2, 29, 33, 37, 41];
        assert_eq!(broken.validate(), Err(Error::BadDraftGeometry));
    }

    /// Port-added: malformed numeric text and a non-`hy_v4_flash` family
    /// are refused with an explicit error.
    #[test]
    fn port_added_config_refuses_bad_number_and_family() {
        let bad = FIXTURE.replace(
            "\"engram_seed\": 0",
            "\"engram_seed\": \"not-a-number\"",
        );
        assert_eq!(parse(bad.as_bytes()), Err(Error::UnexpectedToken));
        let wrong = FIXTURE.replace("\"hy_v4_flash\"", "\"other_family\"");
        assert_eq!(parse(wrong.as_bytes()), Err(Error::WrongFamily));
    }
}
