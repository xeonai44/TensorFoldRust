//! The prompt encoder's geometry (the checkpoint's text_encoder: Qwen3.5's
//! text model), and its config check.
//!
//! Port of `zig/src/families/moss_image/encoder_config.zig` (115 lines).

pub const HIDDEN: usize = 4096;
pub const LAYERS: usize = 32;
pub const VOCAB: usize = 248320;
pub const FFN: usize = 12288;
/// Every fourth layer full attention, the others Gated DeltaNet.
pub const FULL_EVERY: usize = 4;
pub const HEADS: usize = 16;
pub const KV_HEADS: usize = 4;
pub const HEAD_DIM: usize = 256;
/// The rotated channels of each head: a quarter, halves 32 apart.
pub const ROTARY: usize = 64;
pub const THETA: f64 = 10_000_000.0;
pub const K_HEADS: usize = 16;
pub const V_HEADS: usize = 32;
pub const K_DIM: usize = 128;
pub const V_DIM: usize = 128;
pub const CONV_TAPS: usize = 4;
/// The DeltaNet's mixed row.
pub const MIX: usize = 2 * K_HEADS * K_DIM + V_HEADS * V_DIM;
pub const EPS: f32 = 1e-6;
/// The pipeline's longest prompt: longer ones are cut there.
pub const MAX_ROWS: usize = 4096;

/// Whether layer `i` is full attention (encoder_config.zig:27 isFull).
pub fn is_full(layer: usize) -> bool {
    layer % FULL_EVERY == FULL_EVERY - 1
}

/// The config's refusals (upstream's error set plus the JSON parse).
#[derive(Debug)]
pub enum Error {
    BadConfig,
    NotQwen35,
    UnsupportedGeometry,
    Json(serde_json::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadConfig => "BadConfig",
            Error::NotQwen35 => "NotQwen35",
            Error::UnsupportedGeometry => "UnsupportedGeometry",
            Error::Json(e) => return e.fmt(f),
        })
    }
}

impl std::error::Error for Error {}

impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Self {
        Error::Json(e)
    }
}

fn number(o: &serde_json::Map<String, serde_json::Value>, name: &str) -> Result<f64, Error> {
    o.get(name).and_then(|v| v.as_f64()).ok_or(Error::BadConfig)
}

/// Accepts `text_encoder/config.json` at the released Qwen3.5 geometry, else
/// an error (encoder_config.zig:32 check).
///
/// # Errors
/// [`Error::BadConfig`] for a malformed or incomplete document,
/// [`Error::NotQwen35`] for another model kind, or
/// [`Error::UnsupportedGeometry`] for another size, flag or rope setting.
pub fn check(text: &[u8]) -> Result<(), Error> {
    let doc: serde_json::Value = serde_json::from_slice(text)?;
    let root = doc.as_object().ok_or(Error::BadConfig)?;
    let kind = root.get("model_type").ok_or(Error::BadConfig)?;
    if kind.as_str() != Some("qwen3_5") {
        return Err(Error::NotQwen35);
    }
    let tc = root.get("text_config").ok_or(Error::BadConfig)?;
    let o = tc.as_object().ok_or(Error::BadConfig)?;
    for (key, want) in [
        ("hidden_size", HIDDEN),
        ("num_hidden_layers", LAYERS),
        ("vocab_size", VOCAB),
        ("intermediate_size", FFN),
        ("full_attention_interval", FULL_EVERY),
        ("num_attention_heads", HEADS),
        ("num_key_value_heads", KV_HEADS),
        ("head_dim", HEAD_DIM),
        ("linear_num_key_heads", K_HEADS),
        ("linear_num_value_heads", V_HEADS),
        ("linear_key_head_dim", K_DIM),
        ("linear_value_head_dim", V_DIM),
        ("linear_conv_kernel_dim", CONV_TAPS),
    ] {
        let v = o.get(key).ok_or(Error::BadConfig)?;
        if v.as_u64() != Some(want as u64) {
            return Err(Error::UnsupportedGeometry);
        }
    }
    for (key, want) in [("attn_output_gate", true), ("attention_bias", false)] {
        let v = o.get(key).ok_or(Error::BadConfig)?;
        if v.as_bool() != Some(want) {
            return Err(Error::UnsupportedGeometry);
        }
    }
    if number(o, "rms_norm_eps")? as f32 != EPS {
        return Err(Error::UnsupportedGeometry);
    }
    if number(o, "partial_rotary_factor")? != 0.25 {
        return Err(Error::UnsupportedGeometry);
    }
    let rope = o.get("rope_parameters").ok_or(Error::BadConfig)?;
    let rope = rope.as_object().ok_or(Error::BadConfig)?;
    if number(rope, "rope_theta")? != THETA {
        return Err(Error::UnsupportedGeometry);
    }
    let types = o.get("layer_types").ok_or(Error::BadConfig)?;
    let types = types.as_array().ok_or(Error::BadConfig)?;
    if types.len() != LAYERS {
        return Err(Error::BadConfig);
    }
    for (i, t) in types.iter().enumerate() {
        let name = t.as_str().ok_or(Error::BadConfig)?;
        let full = name == "full_attention";
        if !full && name != "linear_attention" {
            return Err(Error::BadConfig);
        }
        if full != is_full(i) {
            return Err(Error::UnsupportedGeometry);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's walk (encoder_config.zig:84): only the released text
    /// encoder's geometry passes.
    #[test]
    fn only_the_released_geometry_passes() {
        let mut types = String::new();
        for i in 0..LAYERS {
            types.push_str(if is_full(i) {
                "\"full_attention\","
            } else {
                "\"linear_attention\","
            });
        }
        types.pop();
        let sample = format!(
            "{{\"model_type\": \"qwen3_5\", \"text_config\": {{\"hidden_size\": 4096, \"num_hidden_layers\": 32, \"vocab_size\": 248320,
 \"intermediate_size\": 12288, \"full_attention_interval\": 4, \"num_attention_heads\": 16, \"num_key_value_heads\": 4,
 \"head_dim\": 256, \"linear_num_key_heads\": 16, \"linear_num_value_heads\": 32, \"linear_key_head_dim\": 128,
 \"linear_value_head_dim\": 128, \"linear_conv_kernel_dim\": 4, \"attn_output_gate\": true, \"attention_bias\": false,
 \"rms_norm_eps\": 1e-06, \"partial_rotary_factor\": 0.25, \"rope_parameters\": {{\"rope_theta\": 10000000}},
 \"layer_types\": [{types}]}}}}"
        );
        check(sample.as_bytes()).unwrap();
        let deeper = sample.replace(
            "\"intermediate_size\": 12288",
            "\"intermediate_size\": 9728",
        );
        assert!(matches!(
            check(deeper.as_bytes()),
            Err(Error::UnsupportedGeometry)
        ));
        let theta_off = sample.replace("10000000", "1000000");
        assert!(matches!(
            check(theta_off.as_bytes()),
            Err(Error::UnsupportedGeometry)
        ));
        let swapped = sample.replace(
            "\"full_attention\",\"linear_attention\"",
            "\"linear_attention\",\"full_attention\"",
        );
        assert!(matches!(
            check(swapped.as_bytes()),
            Err(Error::UnsupportedGeometry)
        ));
        let other = sample.replace("\"qwen3_5\"", "\"qwen3\"");
        assert!(matches!(check(other.as_bytes()), Err(Error::NotQwen35)));
    }
}
