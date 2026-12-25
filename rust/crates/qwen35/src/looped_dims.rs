//! The base layer widths the adapter's shapes derive from, read from the base
//! checkpoint's config.json.
//!
//! Port of `zig/src/families/qwen3_5/looped_dims.zig` (81 lines).

use crate::looped_config::{self, BASE_LAYERS, CORE_END, CORE_START};
use serde_json::Value;

/// The base layer widths the adapter's shapes derive from.
///
/// Upstream: `looped_dims.zig:4  pub const Dims`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dims {
    pub hidden: usize,
    pub intermediate: usize,
    /// Query projection rows: heads * head_dim, doubled by the output gate.
    pub q_out: usize,
    pub kv_out: usize,
    /// `o_proj` input: query heads * head_dim.
    pub attn_in: usize,
    /// GatedDeltaNet `out_proj` input: value heads * value head dim.
    pub lin_in: usize,
    pub qkv_out: usize,
    /// GatedDeltaNet `in_proj_a` and `in_proj_b` rows: one per value head.
    pub gate_out: usize,
    /// Rows of every `pass_delta`, `rem_delta` and `*_pass`/`*_rem` table; the
    /// adapter's, not the base's.
    pub pass_rows: usize,
}

impl Default for Dims {
    fn default() -> Self {
        Dims {
            hidden: 0,
            intermediate: 0,
            q_out: 0,
            kv_out: 0,
            attn_in: 0,
            lin_in: 0,
            qkv_out: 0,
            gate_out: 0,
            pass_rows: 7,
        }
    }
}

/// The base config refusals (upstream's `error.BadBaseConfig` plus the layout
/// refusal from `looped_config.zig`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadBaseConfig,
    UnsupportedAdapterLayout,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadBaseConfig => "BadBaseConfig",
            Error::UnsupportedAdapterLayout => "UnsupportedAdapterLayout",
        })
    }
}

impl std::error::Error for Error {}

fn uint(o: &serde_json::Map<String, Value>, key: &str) -> Result<usize, Error> {
    let Some(x) = o.get(key) else {
        looped_config::say(&format!(
            "the base config.json text_config.{key} is missing"
        ));
        return Err(Error::BadBaseConfig);
    };
    let value = match x {
        Value::Number(n) => n.as_u64().filter(|n| *n >= 1),
        _ => None,
    };
    let Some(value) = value else {
        looped_config::say(&format!(
            "the base config.json text_config.{key} is {x}; it must be a positive integer"
        ));
        return Err(Error::BadBaseConfig);
    };
    usize::try_from(value).map_err(|_| Error::BadBaseConfig)
}

fn overflow(what: &str) -> Error {
    looped_config::say(&format!(
        "the base config.json text_config {what} overflows"
    ));
    Error::BadBaseConfig
}

fn mul(a: usize, b: usize, what: &str) -> Result<usize, Error> {
    a.checked_mul(b).ok_or_else(|| overflow(what))
}

/// Read a Qwen3.5 text config (`root` is config.json parsed) and refuse a
/// base that is not 64 layers.
///
/// Upstream: `looped_dims.zig:51  pub fn fromConfig`.
///
/// # Errors
/// [`Error::BadBaseConfig`] for a malformed base config,
/// [`Error::UnsupportedAdapterLayout`] for a base that is not 64 layers.
pub fn from_config(root: &Value) -> Result<Dims, Error> {
    let text = match root {
        Value::Object(o) => match o.get("text_config") {
            Some(Value::Object(t)) => t,
            _ => {
                looped_config::say("the base config.json has no text_config object");
                return Err(Error::BadBaseConfig);
            }
        },
        _ => {
            looped_config::say("the base config.json has no text_config object");
            return Err(Error::BadBaseConfig);
        }
    };
    let layers = uint(text, "num_hidden_layers")?;
    if layers != BASE_LAYERS {
        looped_config::say(&format!(
            "the base config.json has {layers} layers; the adapter's {CORE_START}..{CORE_END} core is for {BASE_LAYERS}"
        ));
        return Err(Error::UnsupportedAdapterLayout);
    }
    let head_dim = uint(text, "head_dim")?;
    let heads = uint(text, "num_attention_heads")?;
    let gate: usize = match text.get("attn_output_gate") {
        Some(Value::Bool(true)) => 2,
        _ => 1,
    };
    let k_heads = uint(text, "linear_num_key_heads")?;
    let v_heads = uint(text, "linear_num_value_heads")?;
    let dk = uint(text, "linear_key_head_dim")?;
    let dv = uint(text, "linear_value_head_dim")?;
    // Every field is read before any width is derived, so a missing field is
    // reported as it was.
    let hidden = uint(text, "hidden_size")?;
    let intermediate = uint(text, "intermediate_size")?;
    let kv_heads = uint(text, "num_key_value_heads")?;
    let attn_in = mul(heads, head_dim, "num_attention_heads * head_dim")?;
    let lin_in = mul(
        v_heads,
        dv,
        "linear_num_value_heads * linear_value_head_dim",
    )?;
    let k_term = mul(
        2,
        mul(
            k_heads,
            dk,
            "2 * linear_num_key_heads * linear_key_head_dim",
        )?,
        "2 * linear_num_key_heads * linear_key_head_dim",
    )?;
    let qkv_out = k_term.checked_add(lin_in).ok_or_else(|| {
        overflow("2 * linear_num_key_heads * linear_key_head_dim + linear_num_value_heads * linear_value_head_dim")
    })?;
    Ok(Dims {
        hidden,
        intermediate,
        q_out: mul(gate, attn_in, "attn_output_gate * num_attention_heads * head_dim")?,
        kv_out: mul(kv_heads, head_dim, "num_key_value_heads * head_dim")?,
        attn_in,
        lin_in,
        qkv_out,
        gate_out: v_heads,
        pass_rows: 7,
    })
}
