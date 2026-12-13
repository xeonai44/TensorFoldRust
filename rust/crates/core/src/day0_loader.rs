//! Unwired helper: Hugging Face config.json architecture parser and exact
//! GGUF Q8_0/Q4_0 block dequantizers.
//!
//! Port of `zig/src/core/day0_loader.zig` (265 lines).

use serde_json::Value;

/// A model architecture named by a config.
///
/// Upstream: `day0_loader.zig:5  pub const Architecture`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Architecture {
    Llama,
    Qwen2,
    Qwen3,
    Qwen3Moe,
    Mistral,
    Gemma2,
    Gemma3,
    DeepseekV3,
    Glm4,
    Mamba2,
    HybridMoe,
    #[default]
    Unknown,
}

impl Architecture {
    /// The architecture a `model_type` or `architectures` entry names.
    ///
    /// Upstream: `day0_loader.zig:19  pub fn fromName`.
    pub fn from_name(raw: &[u8]) -> Architecture {
        let eq = |s: &[u8]| raw.eq_ignore_ascii_case(s);
        if eq(b"llama") || eq(b"LlamaForCausalLM") {
            return Architecture::Llama;
        }
        if eq(b"qwen2") || eq(b"Qwen2ForCausalLM") {
            return Architecture::Qwen2;
        }
        if eq(b"qwen3") || eq(b"Qwen3ForCausalLM") {
            return Architecture::Qwen3;
        }
        if eq(b"qwen3_moe") || eq(b"Qwen3MoeForCausalLM") {
            return Architecture::Qwen3Moe;
        }
        if eq(b"mistral") || eq(b"MistralForCausalLM") {
            return Architecture::Mistral;
        }
        if eq(b"gemma2") || eq(b"Gemma2ForCausalLM") {
            return Architecture::Gemma2;
        }
        if eq(b"gemma3") || eq(b"Gemma3ForCausalLM") {
            return Architecture::Gemma3;
        }
        if eq(b"deepseek_v3") || eq(b"DeepseekV3ForCausalLM") {
            return Architecture::DeepseekV3;
        }
        if eq(b"glm4") || eq(b"Glm4ForCausalLM") {
            return Architecture::Glm4;
        }
        if eq(b"mamba2") || eq(b"Mamba2ForCausalLM") {
            return Architecture::Mamba2;
        }
        if eq(b"hybrid_moe") {
            return Architecture::HybridMoe;
        }
        Architecture::Unknown
    }
}

/// The block a layer runs.
///
/// Upstream: `day0_loader.zig:35  pub const BlockKind`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BlockKind {
    #[default]
    DenseSwiglu,
    MoeSwiglu,
    SlidingWindowGqa,
    MlaMoe,
    SsmMamba2,
}

/// The shape a config describes.
///
/// Upstream: `day0_loader.zig:37  pub const ModelBlueprint`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModelBlueprint {
    pub arch: Architecture,
    pub block_kind: BlockKind,
    pub num_layers: u32,
    pub hidden_size: u32,
    pub intermediate_size: u32,
    pub num_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub vocab_size: u32,
    pub max_position_embeddings: u32,
    pub rope_theta: f64,
    pub rms_norm_eps: f64,
    pub num_experts: u32,
    pub num_experts_per_tok: u32,
    pub sliding_window: u32,
    pub bits_per_weight: f32,
}

impl Default for ModelBlueprint {
    /// Upstream's field defaults; the required fields start at zero.
    fn default() -> ModelBlueprint {
        ModelBlueprint {
            arch: Architecture::Unknown,
            block_kind: BlockKind::DenseSwiglu,
            num_layers: 0,
            hidden_size: 0,
            intermediate_size: 0,
            num_heads: 0,
            num_kv_heads: 0,
            head_dim: 0,
            vocab_size: 0,
            max_position_embeddings: 32768,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-6,
            num_experts: 0,
            num_experts_per_tok: 0,
            sliding_window: 0,
            bits_per_weight: 16.0,
        }
    }
}

impl ModelBlueprint {
    /// Estimates the parameter byte footprint using exact Q/O
    /// (`num_heads * head_dim`) and K/V (`num_kv_heads * head_dim`).
    ///
    /// Upstream: `day0_loader.zig:56  pub fn estimatedWeightBytes`.
    pub fn estimated_weight_bytes(self) -> u64 {
        let d = u128::from(self.hidden_size);
        let q_dim = u128::from(self.num_heads) * u128::from(self.head_dim);
        let kv_dim = u128::from(self.num_kv_heads) * u128::from(self.head_dim);
        let inter = u128::from(self.intermediate_size);
        let layers = u128::from(self.num_layers);
        let vocab = u128::from(self.vocab_size);
        let attn_params = 2 * d * q_dim + 2 * d * kv_dim;
        let ffn_single = 3 * d * inter;
        let ffn_params = if self.num_experts > 0 {
            ffn_single * u128::from(self.num_experts)
        } else {
            ffn_single
        };
        let total_params = (attn_params + ffn_params) * layers + 2 * vocab * d;
        let bytes = total_params as f64 * (f64::from(self.bits_per_weight) / 8.0);
        if !bytes.is_finite() || bytes <= 0.0 {
            return 0;
        }
        if bytes >= u64::MAX as f64 {
            return u64::MAX;
        }
        bytes as u64
    }

    /// The K/V bytes one token takes at `kv_bytes_per_elem`.
    ///
    /// Upstream: `day0_loader.zig:73  pub fn kvBytesPerToken`.
    pub fn kv_bytes_per_token(self, kv_bytes_per_elem: u64) -> u64 {
        let prod: u128 = 2
            * u128::from(self.num_layers)
            * u128::from(self.num_kv_heads)
            * u128::from(self.head_dim)
            * u128::from(kv_bytes_per_elem);
        prod.min(u128::from(u64::MAX)) as u64
    }
}

/// Why a config is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConfigError {
    /// The bytes are not JSON.
    InvalidJson,
    /// The document is not an object, or a required size is zero.
    InvalidConfig,
    /// A required field is absent.
    MissingField,
    /// A field has the wrong type or is out of range.
    InvalidField,
}

impl std::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            ConfigError::InvalidJson => "invalid json",
            ConfigError::InvalidConfig => "invalid config",
            ConfigError::MissingField => "missing field",
            ConfigError::InvalidField => "invalid field",
        })
    }
}

impl std::error::Error for ConfigError {}

/// Parses a Hugging Face config.json into a [`ModelBlueprint`], refusing
/// negative or out-of-range integer fields.
///
/// Upstream: `day0_loader.zig:80  pub fn parseHfConfig`.
///
/// # Errors
/// [`ConfigError`] naming the first bad document, missing field or bad value.
pub fn parse_hf_config(json_bytes: &[u8]) -> Result<ModelBlueprint, ConfigError> {
    let parsed: Value = serde_json::from_slice(json_bytes).map_err(|_| ConfigError::InvalidJson)?;
    let obj = parsed.as_object().ok_or(ConfigError::InvalidConfig)?;

    let mut arch = Architecture::Unknown;
    if let Some(mt) = obj.get("model_type").and_then(Value::as_str) {
        arch = Architecture::from_name(mt.as_bytes());
    }
    if arch == Architecture::Unknown {
        if let Some(first) = obj
            .get("architectures")
            .and_then(Value::as_array)
            .and_then(|a| a.first())
            .and_then(Value::as_str)
        {
            arch = Architecture::from_name(first.as_bytes());
        }
    }

    let num_layers = read_u32(obj, "num_hidden_layers")?.ok_or(ConfigError::MissingField)?;
    let hidden = read_u32(obj, "hidden_size")?.ok_or(ConfigError::MissingField)?;
    let heads = read_u32(obj, "num_attention_heads")?.ok_or(ConfigError::MissingField)?;
    if num_layers == 0 || hidden == 0 || heads == 0 {
        return Err(ConfigError::InvalidConfig);
    }
    let inter = match read_u32(obj, "intermediate_size")? {
        Some(v) => v,
        None => hidden.checked_mul(4).ok_or(ConfigError::InvalidField)?,
    };
    let kv_heads = read_u32(obj, "num_key_value_heads")?.unwrap_or(heads);
    let head_dim = read_u32(obj, "head_dim")?.unwrap_or(hidden / heads);
    if head_dim == 0 {
        return Err(ConfigError::InvalidConfig);
    }
    let vocab = read_u32(obj, "vocab_size")?.unwrap_or(32000);
    let max_pos = read_u32(obj, "max_position_embeddings")?.unwrap_or(32768);
    let rope_theta = read_f64(obj, "rope_theta")?.unwrap_or(10000.0);
    let norm_eps = read_f64(obj, "rms_norm_eps")?.unwrap_or(1e-6);
    let experts = match read_u32(obj, "num_experts")? {
        Some(v) => v,
        None => read_u32(obj, "n_routed_experts")?.unwrap_or(0),
    };
    let top_k = read_u32(obj, "num_experts_per_tok")?.unwrap_or(0);
    let sw = read_u32(obj, "sliding_window")?.unwrap_or(0);

    let kind = match arch {
        Architecture::Mamba2 => BlockKind::SsmMamba2,
        Architecture::DeepseekV3 => BlockKind::MlaMoe,
        Architecture::Qwen3Moe | Architecture::HybridMoe => BlockKind::MoeSwiglu,
        Architecture::Gemma2 | Architecture::Gemma3 => {
            if sw > 0 {
                BlockKind::SlidingWindowGqa
            } else {
                BlockKind::DenseSwiglu
            }
        }
        _ => {
            if experts > 0 {
                BlockKind::MoeSwiglu
            } else if sw > 0 {
                BlockKind::SlidingWindowGqa
            } else {
                BlockKind::DenseSwiglu
            }
        }
    };

    Ok(ModelBlueprint {
        arch,
        block_kind: kind,
        num_layers,
        hidden_size: hidden,
        intermediate_size: inter,
        num_heads: heads,
        num_kv_heads: kv_heads,
        head_dim,
        vocab_size: vocab,
        max_position_embeddings: max_pos,
        rope_theta,
        rms_norm_eps: norm_eps,
        num_experts: experts,
        num_experts_per_tok: top_k,
        sliding_window: sw,
        ..ModelBlueprint::default()
    })
}

/// A GGUF tensor's quantization.
///
/// Upstream: `day0_loader.zig:137  pub const GgufQuant`.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GgufQuant {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q8_0 = 8,
    Bf16 = 30,
}

impl GgufQuant {
    /// The elements one block holds.
    ///
    /// Upstream: `day0_loader.zig:144  pub fn blockElements`.
    pub fn block_elements(self) -> u32 {
        match self {
            GgufQuant::F32 | GgufQuant::F16 | GgufQuant::Bf16 => 1,
            GgufQuant::Q4_0 | GgufQuant::Q8_0 => 32,
        }
    }

    /// The bytes one block holds.
    ///
    /// Upstream: `day0_loader.zig:151  pub fn blockBytes`.
    pub fn block_bytes(self) -> u32 {
        match self {
            GgufQuant::F32 => 4,
            GgufQuant::F16 | GgufQuant::Bf16 => 2,
            GgufQuant::Q4_0 => 18,
            GgufQuant::Q8_0 => 34,
        }
    }

    /// The average bits a weight takes.
    ///
    /// Upstream: `day0_loader.zig:160  pub fn avgBitsPerWeight`.
    pub fn avg_bits_per_weight(self) -> f32 {
        (self.block_bytes() as f32 * 8.0) / self.block_elements() as f32
    }
}

/// Exact IEEE-754 binary16 to binary32 conversion (zero precision loss); the
/// f16 primitive is unstable on the pinned toolchain, so the bits are decoded
/// here.
///
/// Upstream: `day0_loader.zig:166  pub fn f16ToF32`.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0f32 } else { 1.0 };
    let exp = (bits >> 10) & 0x1f;
    let frac = f32::from(bits & 0x3ff);
    if exp == 0x1f {
        return if frac == 0.0 {
            sign * f32::INFINITY
        } else {
            f32::NAN
        };
    }
    if exp == 0 {
        return sign * frac * 2f32.powi(-24);
    }
    sign * (1.0 + frac / 1024.0) * 2f32.powi(i32::from(exp) - 15)
}

/// Exact BF16 to binary32 bit widening (zero precision loss).
///
/// Upstream: `day0_loader.zig:171  pub fn bf16ToF32`.
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Exact dequantization of one GGUF Q8_0 block (2B f16 scale + 32 x i8
/// quants) to 32 f32 values.
///
/// Upstream: `day0_loader.zig:176  pub fn dequantQ8_0Block`.
pub fn dequant_q8_0_block(block: &[u8; 34], out: &mut [f32; 32]) {
    let scale = f16_to_f32(u16::from_le_bytes(block[..2].try_into().expect("a scale")));
    for (i, o) in out.iter_mut().enumerate() {
        let q = block[2 + i] as i8;
        *o = scale * f32::from(q);
    }
}

/// Exact dequantization of one GGUF Q4_0 block (2B f16 scale + 16 packed
/// nibbles) to 32 f32 values.
///
/// Upstream: `day0_loader.zig:186  pub fn dequantQ4_0Block`.
pub fn dequant_q4_0_block(block: &[u8; 18], out: &mut [f32; 32]) {
    let scale = f16_to_f32(u16::from_le_bytes(block[..2].try_into().expect("a scale")));
    for i in 0..16 {
        let packed_byte = block[2 + i];
        let lo = i32::from(packed_byte & 0x0F) - 8;
        let hi = i32::from(packed_byte >> 4) - 8;
        out[i] = scale * lo as f32;
        out[i + 16] = scale * hi as f32;
    }
}

fn read_u32(obj: &serde_json::Map<String, Value>, key: &str) -> Result<Option<u32>, ConfigError> {
    let Some(val) = obj.get(key) else {
        return Ok(None);
    };
    val.as_u64()
        .and_then(|v| u32::try_from(v).ok())
        .map(Some)
        .ok_or(ConfigError::InvalidField)
}

fn read_f64(obj: &serde_json::Map<String, Value>, key: &str) -> Result<Option<f64>, ConfigError> {
    let Some(val) = obj.get(key) else {
        return Ok(None);
    };
    match val {
        Value::Number(n) => match n.as_f64() {
            Some(f) if f.is_finite() => Ok(Some(f)),
            _ => Err(ConfigError::InvalidField),
        },
        _ => Err(ConfigError::InvalidField),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors day0_loader.zig:214: parses HF configs, uses num_heads*head_dim
    /// for Q/O width, and rejects untrusted overflows.
    #[test]
    fn parses_hf_configs_and_rejects_untrusted_overflows() {
        let qwen_moe = br#"{"model_type":"qwen3_moe","num_hidden_layers":48,"hidden_size":2048,"intermediate_size":768,"num_attention_heads":32,"num_key_value_heads":4,"head_dim":128,"vocab_size":151936,"num_experts":128,"num_experts_per_tok":8,"rope_theta":1000000}"#;
        let bp = parse_hf_config(qwen_moe).expect("qwen");
        assert_eq!(bp.arch, Architecture::Qwen3Moe);
        assert_eq!(bp.block_kind, BlockKind::MoeSwiglu);
        assert_eq!(bp.head_dim, 128);

        let gemma = br#"{"architectures":["Gemma3ForCausalLM"],"num_hidden_layers":1,"hidden_size":2560,"intermediate_size":1024,"num_attention_heads":8,"num_key_value_heads":4,"head_dim":256,"vocab_size":1000,"sliding_window":1024}"#;
        let gbp = parse_hf_config(gemma).expect("gemma");
        assert_eq!(gbp.arch, Architecture::Gemma3);
        assert_eq!(gbp.block_kind, BlockKind::SlidingWindowGqa);
        let expected_params: u64 =
            (2 * 2560 * 2048 + 2 * 2560 * 1024) + (3 * 2560 * 1024) + (2 * 1000 * 2560);
        assert_eq!(gbp.estimated_weight_bytes(), expected_params * 2);

        let overflow_cfg = br#"{"model_type":"llama","num_hidden_layers":5000000000,"hidden_size":2048,"num_attention_heads":16}"#;
        assert_eq!(
            parse_hf_config(overflow_cfg),
            Err(ConfigError::InvalidField)
        );

        let neg_cfg = br#"{"model_type":"llama","num_hidden_layers":-2,"hidden_size":2048,"num_attention_heads":16}"#;
        assert_eq!(parse_hf_config(neg_cfg), Err(ConfigError::InvalidField));
    }

    /// Mirrors day0_loader.zig:243: Q8_0, Q4_0 and BF16 block dequant match
    /// exact IEEE-754 arithmetic.
    #[test]
    fn q8_q4_and_bf16_dequant_matches_exact_ieee_arithmetic() {
        let mut q8_blk = [0u8; 34];
        // f16 0.5.
        q8_blk[..2].copy_from_slice(&0x3800u16.to_le_bytes());
        q8_blk[2] = 4i8 as u8;
        q8_blk[3] = (-6i8) as u8;
        let mut out = [0f32; 32];
        dequant_q8_0_block(&q8_blk, &mut out);
        assert_eq!(out[0], 2.0);
        assert_eq!(out[1], -3.0);

        let mut q4_blk = [0u8; 18];
        // f16 1.0.
        q4_blk[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        q4_blk[2] = (10 << 4) | 6;
        dequant_q4_0_block(&q4_blk, &mut out);
        assert_eq!(out[0], -2.0);
        assert_eq!(out[16], 2.0);

        assert_eq!(GgufQuant::Q4_0.avg_bits_per_weight(), 4.5);
        assert_eq!(GgufQuant::Q8_0.avg_bits_per_weight(), 8.5);
        assert_eq!(bf16_to_f32(0x3FC0), 1.5);
    }
}
