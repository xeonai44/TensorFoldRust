//! The pinned Parse architecture; this is not the Nemotron-H or Super VL family.
//!
//! Port of `zig/src/families/nemotron_parse/config.zig` (131 lines).

use serde_json::{Map, Value};

pub const MODEL_TYPE: &str = "nemotron_parse";
pub const HIDDEN: i64 = 1024;
pub const LAYERS: i64 = 10;
pub const FFN: i64 = 4096;
pub const HEADS: i64 = 16;
pub const KV_HEADS: i64 = 8;
pub const HEAD_DIM: usize = 64;
pub const VOCAB: usize = 72_512;
pub const CONTEXT: i64 = 16384;
pub const VISION_HIDDEN: i64 = 1152;
pub const VISION_LAYERS: usize = 27;
pub const VISION_FFN: usize = 4304;
pub const VISION_HEADS: usize = 16;
pub const VISION_PREFIX: i64 = 10;
pub const PATCH: usize = 16;
pub const MAX_HEIGHT: usize = 2048;
pub const MAX_WIDTH: usize = 1664;
pub const NORM_EPS: f32 = 1e-5;
pub const VISION_EPS: f32 = 1e-6;
pub const MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
pub const DEVIATION: [f32; 3] = [0.268_629_54, 0.261_302_6, 0.275_777_1];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadParseConfig,
    UnsupportedParseConfig,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::BadParseConfig => "BadParseConfig",
            Error::UnsupportedParseConfig => "UnsupportedParseConfig",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

type Object = Map<String, Value>;

fn object(v: &Value) -> Result<&Object, Error> {
    v.as_object().ok_or(Error::BadParseConfig)
}

fn field<'a>(o: &'a Object, key: &str) -> Result<&'a Value, Error> {
    o.get(key).ok_or(Error::BadParseConfig)
}

fn number(o: &Object, key: &str, want: i64) -> Result<(), Error> {
    let v = field(o, key)?;
    let Some(n) = v.as_i64() else {
        return Err(Error::BadParseConfig);
    };
    if n != want {
        return Err(Error::UnsupportedParseConfig);
    }
    Ok(())
}

fn alias(o: &Object, key: &str, want: i64) -> Result<(), Error> {
    if o.contains_key(key) {
        number(o, key, want)?;
    }
    Ok(())
}

fn string(o: &Object, key: &str, want: &str) -> Result<(), Error> {
    let v = field(o, key)?;
    let Some(s) = v.as_str() else {
        return Err(Error::BadParseConfig);
    };
    if s != want {
        return Err(Error::UnsupportedParseConfig);
    }
    Ok(())
}

fn boolean(o: &Object, key: &str, want: bool) -> Result<(), Error> {
    let v = field(o, key)?;
    let Some(b) = v.as_bool() else {
        return Err(Error::BadParseConfig);
    };
    if b != want {
        return Err(Error::UnsupportedParseConfig);
    }
    Ok(())
}

fn floats(o: &Object, key: &str, want: &[f32]) -> Result<(), Error> {
    let v = field(o, key)?;
    let Some(items) = v.as_array() else {
        return Err(Error::BadParseConfig);
    };
    if items.len() != want.len() {
        return Err(Error::BadParseConfig);
    }
    for (x, w) in items.iter().zip(want) {
        let got: f32 = match x {
            Value::Number(n) => n.as_f64().ok_or(Error::BadParseConfig)? as f32,
            _ => return Err(Error::BadParseConfig),
        };
        if got != *w {
            return Err(Error::UnsupportedParseConfig);
        }
    }
    Ok(())
}

/// Check fields that affect arithmetic or geometry; exported aliases must agree.
///
/// Upstream: `config.zig  pub fn validate`.
pub fn validate(bytes: &str) -> Result<(), Error> {
    let doc: Value = serde_json::from_str(bytes).map_err(|_| Error::BadParseConfig)?;
    let root = object(&doc)?;
    string(root, "model_type", MODEL_TYPE)?;
    boolean(root, "legacy_causal_vision_prefix", true)?;
    boolean(root, "tie_word_embeddings", true)?;
    string(root, "navit_position_embedding_mode", "content_normalized_2d_interpolate")?;
    string(root, "navit_coordinate_frame", "content_normalized")?;
    boolean(root, "navit_packing", true)?;
    number(root, "max_sequence_length", CONTEXT)?;
    number(root, "num_extra_heads", 1)?;
    number(root, "vision_spatial_dim", VISION_HIDDEN)?;
    number(root, "vision_summary_dim", VISION_HIDDEN * 2)?;
    number(root, "decoder_start_token_id", 2)?;
    number(root, "eos_token_id", 2)?;
    number(root, "pad_token_id", 1)?;
    for (key, want) in [
        ("hidden_size", HIDDEN),
        ("intermediate_size", FFN),
        ("vocab_size", VOCAB as i64),
        ("num_hidden_layers", LAYERS),
        ("decoder_layers", LAYERS),
        ("num_attention_heads", HEADS),
        ("num_key_value_heads", KV_HEADS),
        ("self_attention_kv_heads", KV_HEADS),
        ("cross_attention_kv_heads", 0),
        ("max_position_embeddings", CONTEXT),
        ("legacy_causal_prefix_context_limit", CONTEXT),
    ] {
        alias(root, key, want)?;
    }
    for key in ["quantization", "quantization_config"] {
        if let Some(v) = root.get(key) {
            if !v.is_null() {
                return Err(Error::UnsupportedParseConfig);
            }
        }
    }
    let decoder = object(field(root, "decoder")?)?;
    string(decoder, "model_type", "nemotron_parse_text")?;
    string(decoder, "activation_function", "gelu")?;
    boolean(decoder, "scale_embedding", true)?;
    boolean(decoder, "tie_word_embeddings", true)?;
    boolean(decoder, "causal_vision_prefix", true)?;
    boolean(decoder, "add_cross_attention", false)?;
    for (key, want) in [
        ("d_model", HIDDEN),
        ("decoder_layers", LAYERS),
        ("decoder_ffn_dim", FFN),
        ("vocab_size", VOCAB as i64),
        ("decoder_attention_heads", HEADS),
        ("self_attention_kv_heads", KV_HEADS),
        ("cross_attention_kv_heads", 0),
    ] {
        number(decoder, key, want)?;
    }
    for (key, want) in [("hidden_size", HIDDEN), ("num_hidden_layers", LAYERS)] {
        alias(decoder, key, want)?;
    }
    let encoder = object(field(root, "encoder")?)?;
    string(encoder, "version", "c-radio_v4-so400m")?;
    number(encoder, "patch_size", PATCH as i64)?;
    number(encoder, "max_resolution", MAX_HEIGHT as i64)?;
    let args = object(field(encoder, "args")?)?;
    string(args, "model", "vit_so400m_patch16_224")?;
    number(args, "cpe_max_size", MAX_HEIGHT as i64)?;
    number(args, "register_multiple", VISION_PREFIX)?;
    Ok(())
}

/// Upstream: `config.zig  pub fn validateProcessor`.
pub fn validate_processor(bytes: &str) -> Result<(), Error> {
    let doc: Value = serde_json::from_str(bytes).map_err(|_| Error::BadParseConfig)?;
    let root = object(&doc)?;
    boolean(root, "navit_packing", true)?;
    boolean(root, "do_normalize", true)?;
    boolean(root, "do_rescale", true)?;
    string(root, "navit_padding_mode", "top_left_white")?;
    string(root, "navit_coordinate_frame", "content_normalized")?;
    let size = object(field(root, "size")?)?;
    number(size, "height", MAX_HEIGHT as i64)?;
    number(size, "width", MAX_WIDTH as i64)?;
    let final_size = field(root, "final_size")?;
    let Some(items) = final_size.as_array() else {
        return Err(Error::BadParseConfig);
    };
    if items.len() != 2 {
        return Err(Error::BadParseConfig);
    }
    for (v, want) in items.iter().zip([MAX_HEIGHT as i64, MAX_WIDTH as i64]) {
        let Some(n) = v.as_i64() else {
            return Err(Error::UnsupportedParseConfig);
        };
        if n != want {
            return Err(Error::UnsupportedParseConfig);
        }
    }
    floats(root, "image_mean", &MEAN)?;
    floats(root, "image_std", &DEVIATION)?;
    let scale = field(root, "rescale_factor")?;
    let Some(f) = scale.as_f64() else {
        return Err(Error::UnsupportedParseConfig);
    };
    if !scale.is_f64() || (f - 1.0 / 255.0).abs() > 1e-15 {
        return Err(Error::UnsupportedParseConfig);
    }
    Ok(())
}
