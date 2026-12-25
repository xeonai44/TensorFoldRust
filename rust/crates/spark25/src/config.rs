//! Spark-X2.5/2.6 (spark2_5) admission: the 4B's geometry exactly, MLX affine widths,
//! its RoPE per layer kind.
//!
//! Port of `zig/src/families/spark25/config.zig` (270 lines).

use serde_json::{Map, Value};
use tensorfold_core::rope_freq;

pub const VOCAB: usize = 131072;
pub const HEAD_DIM: usize = 256;
pub const WINDOW: usize = 512;
pub const GROUP: usize = 64;
pub const EPS: f32 = 1e-6;
pub const SLIDING_THETA: f64 = 10_000.0;
pub const FULL_THETA: f64 = 5_000_000.0;
/// Dims a full layer rotates: partial_rotary_factor 0.25 of 256, the first 64 (pairs d, d + 32).
pub const FULL_ROTATED: usize = 64;
/// 1 / sqrt(head_dim).
pub const SCALE: f32 = 0.0625;

/// The bits the affine kernels read, every linear and the tied embedding at one width.
pub const BIT_WIDTHS: [u8; 6] = [2, 3, 4, 5, 6, 8];
/// `bits` of the release as published: bf16 weights, no quantization table (Metal serves
/// them; CUDA refuses).
pub const BF16: u8 = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub hidden: usize,
    pub layers: usize,
    pub intermediate: usize,
    pub query_heads: usize,
    pub kv_heads: usize,
}

impl Geometry {
    #[must_use]
    pub fn query_width(self) -> usize {
        self.query_heads * HEAD_DIM
    }

    #[must_use]
    pub fn kv_width(self) -> usize {
        self.kv_heads * HEAD_DIM
    }

    /// The fused projection's outputs: q, k, v, then a gate a query head.
    #[must_use]
    pub fn qkvg_width(self) -> usize {
        self.query_width() + 2 * self.kv_width() + self.query_heads
    }
}

/// Spark-X2.6-4B (and 2.5-4B, the same architecture).
pub const SPARK4B: Geometry = Geometry {
    hidden: 2560,
    layers: 36,
    intermediate: 10240,
    query_heads: 16,
    kv_heads: 4,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadSparkConfig,
    BadSparkContext,
    BadSparkEos,
    UnsupportedSparkGeometry,
    UnsupportedSparkRotary,
    UnsupportedSparkQuantization,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::BadSparkConfig => "BadSparkConfig",
            Error::BadSparkContext => "BadSparkContext",
            Error::BadSparkEos => "BadSparkEos",
            Error::UnsupportedSparkGeometry => "UnsupportedSparkGeometry",
            Error::UnsupportedSparkRotary => "UnsupportedSparkRotary",
            Error::UnsupportedSparkQuantization => "UnsupportedSparkQuantization",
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
    pub geo: Geometry,
    pub bits: u8,
    pub context: usize,
    pub eos: [u32; 4],
    pub eos_count: usize,
}

/// Whether layer `index` is a full attention layer: every fourth.
#[must_use]
pub fn full(index: usize) -> bool {
    index % 4 == 3
}

/// RoPE inverse frequencies `[head_dim / 2]` as fp32, HF's `1 / theta^(2i / rot)` over
/// the rotated dims; 0 past them.
/// Upstream: `config.zig:81  pub fn inverseFrequencies`.
pub fn inverse_frequencies(is_full: bool, out: &mut [f32]) {
    let rot = if is_full { FULL_ROTATED } else { HEAD_DIM };
    let theta = if is_full { FULL_THETA } else { SLIDING_THETA };
    rope_freq::proportional(theta, rot, rot / 2, out);
}

fn object(v: &Value) -> Result<&Map<String, Value>> {
    v.as_object().ok_or(Error::BadSparkConfig)
}

fn field<'a>(o: &'a Map<String, Value>, key: &str) -> Result<&'a Value> {
    o.get(key).ok_or(Error::BadSparkConfig)
}

fn number(v: &Value) -> Result<f64> {
    v.as_f64().ok_or(Error::BadSparkConfig)
}

fn integer(o: &Map<String, Value>, key: &str) -> Result<i64> {
    let v = field(o, key)?;
    v.as_i64().ok_or(Error::BadSparkConfig)
}

fn is_string(v: Option<&Value>, expected: &str) -> bool {
    v.and_then(Value::as_str) == Some(expected)
}

fn is_true(o: &Map<String, Value>, key: &str) -> bool {
    matches!(o.get(key), Some(Value::Bool(true)))
}

/// One uniform MLX affine table: bits the kernels read, groups of 64, no per-module
/// entries.
fn width(v: Option<&Value>) -> Result<u8> {
    let q = object(v.ok_or(Error::UnsupportedSparkQuantization)?)?;
    for k in q.keys() {
        if k != "bits" && k != "group_size" && k != "mode" {
            return Err(Error::UnsupportedSparkQuantization);
        }
    }
    if let Some(m) = q.get("mode") {
        if !is_string(Some(m), "affine") {
            return Err(Error::UnsupportedSparkQuantization);
        }
    }
    if integer(q, "group_size")? != GROUP as i64 {
        return Err(Error::UnsupportedSparkQuantization);
    }
    let bits = integer(q, "bits")?;
    for b in BIT_WIDTHS {
        if bits == i64::from(b) {
            return Ok(b);
        }
    }
    Err(Error::UnsupportedSparkQuantization)
}

fn rope(o: &Map<String, Value>, kind: &str, theta: f64, partial: f64) -> Result<()> {
    let r = object(field(o, kind)?)?;
    if let Some(t) = r.get("rope_type") {
        if !is_string(Some(t), "default") {
            return Err(Error::UnsupportedSparkRotary);
        }
    }
    if number(field(r, "rope_theta")?)? != theta {
        return Err(Error::UnsupportedSparkRotary);
    }
    if number(field(r, "partial_rotary_factor")?)? != partial {
        return Err(Error::UnsupportedSparkRotary);
    }
    Ok(())
}

fn eos_ids(v: &Value, c: &mut Config) -> Result<()> {
    match v {
        Value::Number(n) => {
            let i = n.as_i64().ok_or(Error::BadSparkEos)?;
            if i < 0 || i >= VOCAB as i64 {
                return Err(Error::BadSparkEos);
            }
            if c.eos_count < c.eos.len() {
                c.eos[c.eos_count] = i as u32;
                c.eos_count += 1;
            }
            Ok(())
        }
        Value::Array(a) => {
            for x in a {
                eos_ids(x, c)?;
            }
            Ok(())
        }
        _ => Err(Error::BadSparkEos),
    }
}

/// Upstream: `config.zig:138  pub fn parse`.
pub fn parse(bytes: &str) -> Result<Config> {
    let parsed: Value = serde_json::from_str(bytes).map_err(|_| Error::BadSparkConfig)?;
    let root = object(&parsed)?;
    if !is_string(root.get("model_type"), "spark2_5") {
        return Err(Error::BadSparkConfig);
    }
    let geo = SPARK4B;
    if is_true(root, "attention_bias") || is_true(root, "mlp_bias") {
        return Err(Error::UnsupportedSparkGeometry);
    }
    if !is_true(root, "headwise_attn_output_gate")
        || !is_string(root.get("gate_attn_act_mode"), "sigmoid")
    {
        return Err(Error::UnsupportedSparkGeometry);
    }
    if !is_string(root.get("hidden_act"), "gelu") || !is_true(root, "tie_word_embeddings") {
        return Err(Error::UnsupportedSparkGeometry);
    }
    let dims = [
        ("hidden_size", geo.hidden),
        ("vocab_size", VOCAB),
        ("num_hidden_layers", geo.layers),
        ("intermediate_size", geo.intermediate),
        ("num_attention_heads", geo.query_heads),
        ("num_key_value_heads", geo.kv_heads),
        ("head_dim", HEAD_DIM),
        ("sliding_window", WINDOW),
    ];
    for (key, want) in dims {
        if integer(root, key)? != want as i64 {
            return Err(Error::UnsupportedSparkGeometry);
        }
    }
    if number(field(root, "rms_norm_eps")?)? != 1e-6 {
        return Err(Error::UnsupportedSparkGeometry);
    }
    let types = field(root, "layer_types")?
        .as_array()
        .filter(|a| a.len() == geo.layers)
        .ok_or(Error::UnsupportedSparkGeometry)?;
    for (i, kind) in types.iter().enumerate() {
        let want = if full(i) {
            "full_attention"
        } else {
            "sliding_attention"
        };
        if !is_string(Some(kind), want) {
            return Err(Error::UnsupportedSparkGeometry);
        }
    }
    let ropes = object(field(root, "rope_parameters")?)?;
    rope(ropes, "sliding_attention", SLIDING_THETA, 1.0)?;
    rope(ropes, "full_attention", FULL_THETA, 0.25)?;
    let bits = match root.get("quantization") {
        Some(q) => width(Some(q))?,
        None => BF16,
    };
    if let Some(q) = root.get("quantization_config") {
        if width(Some(q))? != bits {
            return Err(Error::UnsupportedSparkQuantization);
        }
    }
    let context = integer(root, "max_position_embeddings")?;
    if !(1..=1 << 20).contains(&context) {
        return Err(Error::BadSparkContext);
    }
    let mut c = Config {
        geo,
        bits,
        context: context as usize,
        eos: [0; 4],
        eos_count: 0,
    };
    eos_ids(field(root, "eos_token_id")?, &mut c)?;
    if c.eos_count == 0 {
        return Err(Error::BadSparkEos);
    }
    Ok(c)
}

pub const FIXTURE: &str = include_str!("../fixtures/config.json");

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors config.zig:186 "the 8-bit 4B's config is admitted with its context and end token".
    #[test]
    fn the_8_bit_4b_config_is_admitted() {
        let c = parse(FIXTURE).unwrap();
        assert_eq!(c.geo, SPARK4B);
        assert_eq!(c.bits, 8);
        assert_eq!(c.context, 1 << 20);
        assert_eq!(&c.eos[..c.eos_count], &[1]);
    }

    /// Mirrors config.zig:194 "the release's config, no quantization table, is admitted as bf16".
    #[test]
    fn the_release_config_without_quantization_is_bf16() {
        let tables = ",\n  \"quantization\": {\n    \"group_size\": 64,\n    \"bits\": 8,\n    \"mode\": \"affine\"\n  },\n  \"quantization_config\": {\n    \"group_size\": 64,\n    \"bits\": 8,\n    \"mode\": \"affine\"\n  }\n}\n";
        assert!(FIXTURE.trim_end().ends_with(tables.trim_end()));
        let stripped = FIXTURE.replacen(tables, "\n}\n", 1);
        let c = parse(&stripped).unwrap();
        assert_eq!(c.bits, BF16);
        let one = "  \"quantization\": {\n    \"group_size\": 64,\n    \"bits\": 8,\n    \"mode\": \"affine\"\n  },\n";
        let lone = FIXTURE.replacen(one, "", 1);
        assert_ne!(lone, FIXTURE);
        assert_eq!(parse(&lone), Err(Error::UnsupportedSparkQuantization));
    }

    /// Mirrors config.zig:223 "other layouts are refused by name".
    #[test]
    fn other_layouts_are_refused_by_name() {
        let cases: [(&str, &str, Error); 6] = [
            ("\"sliding_window\": 512", "\"sliding_window\": 1024", Error::UnsupportedSparkGeometry),
            ("\"hidden_act\": \"gelu\"", "\"hidden_act\": \"silu\"", Error::UnsupportedSparkGeometry),
            ("\"headwise_attn_output_gate\": true", "\"headwise_attn_output_gate\": false", Error::UnsupportedSparkGeometry),
            ("\"partial_rotary_factor\": 0.25", "\"partial_rotary_factor\": 0.5", Error::UnsupportedSparkRotary),
            ("\"bits\": 8", "\"bits\": 7", Error::UnsupportedSparkQuantization),
            ("\"model_type\": \"spark2_5\"", "\"model_type\": \"spark3\"", Error::BadSparkConfig),
        ];
        for (from, to, want) in cases {
            let bytes = FIXTURE.replace(from, to);
            assert_ne!(bytes, FIXTURE);
            assert_eq!(parse(&bytes), Err(want), "{from}");
        }
    }

    /// Mirrors config.zig:241 "the RoPE table is transformers' fp32 words, 0 past the
    /// rotated dims".
    #[test]
    fn rope_table_is_transformers_words_zero_past_rotated_dims() {
        for is_full in [false, true] {
            let mut out = [0f32; HEAD_DIM / 2];
            inverse_frequencies(is_full, &mut out);
            let rot = if is_full { FULL_ROTATED } else { HEAD_DIM };
            let theta = if is_full { FULL_THETA } else { SLIDING_THETA };
            for (i, &got) in out.iter().enumerate() {
                let want = if 2 * i >= rot {
                    0.0f32
                } else {
                    let e: f32 = (2 * i) as f32 / rot as f32;
                    let p = theta.powf(f64::from(e)) as f32;
                    1.0 / p
                };
                assert_eq!(got.to_bits(), want.to_bits(), "full={is_full} i={i}");
            }
        }
    }

    /// Mirrors config.zig:261 "layer kinds and RoPE tables".
    #[test]
    fn layer_kinds_and_rope_tables() {
        assert!(!full(0) && full(3) && full(35) && !full(34));
        let mut f = [0f32; HEAD_DIM / 2];
        inverse_frequencies(true, &mut f);
        assert_eq!(f[0], 1.0);
        assert!(f[31] > 0.0 && f[32] == 0.0 && f[127] == 0.0);
        let mut s = [0f32; HEAD_DIM / 2];
        inverse_frequencies(false, &mut s);
        assert!(s[127] > 0.0 && s[127] < s[1]);
    }
}
