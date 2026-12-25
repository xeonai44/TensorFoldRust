//! The downloaded GLM-OCR BF16 graph and GLM46V processor contract.
//!
//! Port of `zig/src/families/glm_ocr/config.zig` (138 lines).

use serde_json::{Map, Value};

pub const MODEL_TYPE: &str = "glm_ocr";
pub const HIDDEN: f64 = 1536.0;
pub const LAYERS: usize = 16;
pub const HEADS: usize = 16;
pub const KV_HEADS: usize = 8;
pub const HEAD_DIM: usize = 128;
pub const QUERY: usize = HEADS * HEAD_DIM;
pub const KV: usize = KV_HEADS * HEAD_DIM;
pub const FFN: usize = 4608;
pub const VOCAB: usize = 59392;
pub const CONTEXT: usize = 131_072;
pub const VISION_HIDDEN: usize = 1024;
pub const VISION_LAYERS: usize = 24;
pub const VISION_HEADS: usize = 16;
pub const VISION_HEAD_DIM: usize = 64;
pub const VISION_FFN: usize = 4096;
pub const PATCH: usize = 14;
pub const TEMPORAL: usize = 2;
pub const MERGE: usize = 2;
pub const PATCH_VALUES: usize = 3 * TEMPORAL * PATCH * PATCH;
pub const IMAGE_START: u32 = 59256;
pub const IMAGE_END: u32 = 59257;
pub const IMAGE_TOKEN: u32 = 59280;
pub const EOS: [u32; 2] = [59246, 59253];
pub const NORM_EPS: f64 = 1e-5;
pub const MIN_PIXELS: u64 = 12_544;
pub const MAX_PIXELS: u64 = 9_633_792;
pub const MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
pub const DEVIATION: [f32; 3] = [0.268_629_54, 0.261_302_6, 0.275_777_1];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadGlmOcrConfig,
    UnsupportedGlmOcrConfig,
}

impl Error {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Error::BadGlmOcrConfig => "BadGlmOcrConfig",
            Error::UnsupportedGlmOcrConfig => "UnsupportedGlmOcrConfig",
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
    v.as_object().ok_or(Error::BadGlmOcrConfig)
}

fn field<'a>(o: &'a Object, key: &str) -> Result<&'a Value, Error> {
    o.get(key).ok_or(Error::BadGlmOcrConfig)
}

fn numeric(v: &Value) -> Result<f64, Error> {
    match v {
        Value::Number(n) => n.as_f64().ok_or(Error::BadGlmOcrConfig),
        _ => Err(Error::BadGlmOcrConfig),
    }
}

fn number(o: &Object, key: &str, want: f64) -> Result<(), Error> {
    if numeric(field(o, key)?)? != want {
        return Err(Error::UnsupportedGlmOcrConfig);
    }
    Ok(())
}

fn string(o: &Object, key: &str, want: &str) -> Result<(), Error> {
    if field(o, key)?.as_str() != Some(want) {
        return Err(Error::UnsupportedGlmOcrConfig);
    }
    Ok(())
}

fn boolean(o: &Object, key: &str, want: bool) -> Result<(), Error> {
    if field(o, key)?.as_bool() != Some(want) {
        return Err(Error::UnsupportedGlmOcrConfig);
    }
    Ok(())
}

fn integers(o: &Object, key: &str, want: &[i64]) -> Result<(), Error> {
    let Some(items) = field(o, key)?.as_array() else {
        return Err(Error::BadGlmOcrConfig);
    };
    if items.len() != want.len() {
        return Err(Error::BadGlmOcrConfig);
    }
    for (got, &w) in items.iter().zip(want) {
        let Some(n) = got.as_i64() else {
            return Err(Error::BadGlmOcrConfig);
        };
        if n != w {
            return Err(Error::UnsupportedGlmOcrConfig);
        }
    }
    Ok(())
}

fn untied(o: &Object) -> Result<(), Error> {
    for key in ["quantization_config", "quantization"] {
        if let Some(v) = o.get(key) {
            if !v.is_null() {
                return Err(Error::UnsupportedGlmOcrConfig);
            }
        }
    }
    if o.contains_key("tie_word_embeddings") {
        boolean(o, "tie_word_embeddings", false)?;
    }
    Ok(())
}

/// Upstream: `config.zig  pub fn validate`.
pub fn validate(bytes: &str) -> Result<(), Error> {
    let doc: Value = serde_json::from_str(bytes).map_err(|_| Error::BadGlmOcrConfig)?;
    let root = object(&doc)?;
    string(root, "model_type", MODEL_TYPE)?;
    untied(root)?;
    for (key, want) in [
        ("image_start_token_id", 59256.0),
        ("image_end_token_id", 59257.0),
        ("image_token_id", 59280.0),
        ("video_start_token_id", 59258.0),
        ("video_end_token_id", 59259.0),
        ("video_token_id", 59281.0),
    ] {
        number(root, key, want)?;
    }
    let text = object(field(root, "text_config")?)?;
    string(text, "model_type", "glm_ocr_text")?;
    string(text, "hidden_act", "silu")?;
    boolean(text, "attention_bias", false)?;
    untied(text)?;
    for (key, want) in [
        ("hidden_size", 1536.0),
        ("num_hidden_layers", 16.0),
        ("num_attention_heads", 16.0),
        ("num_key_value_heads", 8.0),
        ("head_dim", 128.0),
        ("intermediate_size", 4608.0),
        ("vocab_size", 59392.0),
        ("max_position_embeddings", 131072.0),
        ("num_nextn_predict_layers", 1.0),
        ("pad_token_id", 59246.0),
        ("rms_norm_eps", 1e-5),
        ("attention_dropout", 0.0),
    ] {
        number(text, key, want)?;
    }
    integers(text, "eos_token_id", &[59246, 59253])?;
    if text.contains_key("dtype") {
        string(text, "dtype", "bfloat16")?;
    }
    let rope = object(field(text, "rope_parameters")?)?;
    string(rope, "rope_type", "default")?;
    number(rope, "rope_theta", 10000.0)?;
    number(rope, "partial_rotary_factor", 1.0)?;
    integers(rope, "mrope_section", &[16, 24, 24])?;
    let vision = object(field(root, "vision_config")?)?;
    string(vision, "model_type", "glm_ocr_vision")?;
    string(vision, "hidden_act", "silu")?;
    boolean(vision, "attention_bias", true)?;
    untied(vision)?;
    for (key, want) in [
        ("hidden_size", 1024.0),
        ("depth", 24.0),
        ("num_heads", 16.0),
        ("intermediate_size", 4096.0),
        ("out_hidden_size", 1536.0),
        ("patch_size", 14.0),
        ("temporal_patch_size", 2.0),
        ("spatial_merge_size", 2.0),
        ("rms_norm_eps", 1e-5),
    ] {
        number(vision, key, want)?;
    }
    if vision.contains_key("in_channels") {
        number(vision, "in_channels", 3.0)?;
    }
    if vision.contains_key("attention_dropout") {
        number(vision, "attention_dropout", 0.0)?;
    }
    if let Some(v) = vision.get("rope_parameters") {
        let vr = object(v)?;
        number(vr, "rope_theta", 10000.0)?;
        string(vr, "rope_type", "axial")?;
    }
    Ok(())
}

/// Upstream: `config.zig  pub fn validateProcessor`.
pub fn validate_processor(bytes: &str) -> Result<(), Error> {
    let doc: Value = serde_json::from_str(bytes).map_err(|_| Error::BadGlmOcrConfig)?;
    let o = object(&doc)?;
    string(o, "image_processor_type", "Glm46VImageProcessor")?;
    string(o, "processor_class", "Glm46VProcessor")?;
    for (key, want) in [
        ("patch_size", 14.0),
        ("temporal_patch_size", 2.0),
        ("merge_size", 2.0),
    ] {
        number(o, key, want)?;
    }
    let size = object(field(o, "size")?)?;
    number(size, "shortest_edge", MIN_PIXELS as f64)?;
    number(size, "longest_edge", MAX_PIXELS as f64)?;
    for key in ["do_resize", "do_rescale", "do_normalize", "do_convert_rgb"] {
        if o.contains_key(key) {
            boolean(o, key, true)?;
        }
    }
    if o.contains_key("resample") {
        number(o, "resample", 3.0)?;
    }
    if o.contains_key("rescale_factor") {
        number(o, "rescale_factor", 1.0 / 255.0)?;
    }
    for (key, want) in [("image_mean", MEAN), ("image_std", DEVIATION)] {
        let Some(items) = field(o, key)?.as_array() else {
            return Err(Error::BadGlmOcrConfig);
        };
        if items.len() != 3 {
            return Err(Error::BadGlmOcrConfig);
        }
        for (item, w) in items.iter().zip(want) {
            let got = numeric(item)? as f32;
            if got != w {
                return Err(Error::UnsupportedGlmOcrConfig);
            }
        }
    }
    Ok(())
}
