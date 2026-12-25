//! LightOnOCR-3-1B admission: the legacy Mistral3 wrapper around a Qwen3
//! decoder and Pixtral encoder.
//!
//! Port of `zig/src/families/lighton_ocr/config.zig` (245 lines). The fixed
//! JSON error set is the owned [`Error`] enum; the fixture is copied byte for
//! byte from upstream.

use serde_json::{Map, Value};

/// The published checkpoint's config.json, byte for byte.
pub const SAMPLE: &str = include_str!("../fixtures/config.json");

/// Why the config was refused (upstream's error set; allocation failure is
/// not representable in Rust).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadLightOnConfig,
    UnsupportedLightOnConfig,
    UnsupportedLightOnGeometry,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadLightOnConfig => "BadLightOnConfig",
            Error::UnsupportedLightOnConfig => "UnsupportedLightOnConfig",
            Error::UnsupportedLightOnGeometry => "UnsupportedLightOnGeometry",
        })
    }
}

impl std::error::Error for Error {}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vision {
    pub hidden: u32,
    pub intermediate: u32,
    pub layers: u32,
    pub heads: u32,
    pub head_dim: u32,
    pub patch: u32,
    pub side: u32,
    pub theta: f64,
    pub eps: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    pub hidden: u32,
    pub intermediate: u32,
    pub layers: u32,
    pub vocab: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub context: u32,
    pub eps: f32,
    pub theta: f64,
    pub image_token: u32,
    pub eos_token: u32,
    pub pad_token: u32,
    pub merge: u32,
    pub vision: Vision,
}

impl Config {
    #[must_use]
    pub fn query_width(&self) -> u32 {
        self.heads * self.head_dim
    }

    #[must_use]
    pub fn kv_width(&self) -> u32 {
        self.kv_heads * self.head_dim
    }

    #[must_use]
    pub fn patch_width(&self) -> u32 {
        3 * self.vision.patch * self.vision.patch
    }

    #[must_use]
    pub fn merged_width(&self) -> u32 {
        self.vision.hidden * self.merge * self.merge
    }

    /// Admit only the implemented graph; this does not establish device or
    /// checkpoint qualification.
    ///
    /// Upstream: `config.zig:55  pub fn parse`.
    ///
    /// # Errors
    /// The light-on config refusals.
    pub fn parse(bytes: &[u8]) -> Result<Config, Error> {
        let doc: Value = serde_json::from_slice(bytes).map_err(|_| Error::BadLightOnConfig)?;
        let root = doc.as_object().ok_or(Error::BadLightOnConfig)?;
        let model_type = text(root, "model_type")?;
        let legacy = model_type == "mistral3";
        if !legacy && model_type != "lighton_ocr" {
            return Err(Error::UnsupportedLightOnConfig);
        }
        architecture(
            root,
            if legacy {
                "LightOnOCRForConditionalGeneration"
            } else {
                "LightOnOcrForConditionalGeneration"
            },
        )?;
        expect_text(root, "dtype", "bfloat16")?;
        absent(root, "quantization")?;
        absent(root, "quantization_config")?;
        let t = obj(root.get("text_config").ok_or(Error::BadLightOnConfig)?)?;
        let v = obj(root.get("vision_config").ok_or(Error::BadLightOnConfig)?)?;
        absent(t, "quantization")?;
        absent(t, "quantization_config")?;
        absent(v, "quantization")?;
        absent(v, "quantization_config")?;
        expect_text(t, "model_type", "qwen3")?;
        architecture(t, "Qwen3ForCausalLM")?;
        expect_text(t, "dtype", "bfloat16")?;
        expect_text(v, "model_type", "pixtral")?;
        expect_text(v, "dtype", "bfloat16")?;
        expect_text(t, "hidden_act", "silu")?;
        expect_text(v, "hidden_act", "silu")?;
        expect_bool(t, "attention_bias", false)?;
        expect_bool(t, "tie_word_embeddings", true)?;
        optional_bool(t, "use_qk_norm", true)?;
        optional_bool(t, "use_sliding_window", false)?;
        optional_bool(root, "tie_word_embeddings", true)?;
        optional_bool(root, "multimodal_projector_bias", false)?;
        optional_text(root, "projector_hidden_act", "gelu")?;
        if let Some(layer) = root.get("vision_feature_layer") {
            if layer.as_i64() != Some(-1) {
                return Err(Error::UnsupportedLightOnConfig);
            }
        }
        absent(t, "sliding_window")?;
        if number(t, "attention_dropout")? != 0.0
            || number(v, "attention_dropout")? != 0.0
        {
            return Err(Error::UnsupportedLightOnConfig);
        }
        let eps = number(t, "rms_norm_eps")?;
        if eps != 1e-6 {
            return Err(Error::UnsupportedLightOnConfig);
        }
        let c = Config {
            hidden: integer(t, "hidden_size")?,
            intermediate: integer(t, "intermediate_size")?,
            layers: integer(t, "num_hidden_layers")?,
            vocab: integer(t, "vocab_size")?,
            heads: integer(t, "num_attention_heads")?,
            kv_heads: integer(t, "num_key_value_heads")?,
            head_dim: integer(t, "head_dim")?,
            context: integer(t, "max_position_embeddings")?,
            eps: eps as f32,
            theta: rope(t, 1_000_000.0)?,
            image_token: integer(root, "image_token_id")?,
            eos_token: integer(root, "eos_token_id")?,
            pad_token: integer(root, "pad_token_id")?,
            merge: integer(root, "spatial_merge_size")?,
            vision: Vision {
                hidden: integer(v, "hidden_size")?,
                intermediate: integer(v, "intermediate_size")?,
                layers: integer(v, "num_hidden_layers")?,
                heads: integer(v, "num_attention_heads")?,
                head_dim: integer(v, "head_dim")?,
                patch: integer(v, "patch_size")?,
                side: integer(v, "image_size")?,
                theta: rope(v, 10_000.0)?,
                eps: 1e-5,
            },
        };
        if c.hidden != 1024
            || c.intermediate != 3072
            || c.layers != 28
            || c.vocab != 151936
            || c.heads != 16
            || c.kv_heads != 8
            || c.head_dim != 128
            || c.context != 16384
            || c.merge != 2
        {
            return Err(Error::UnsupportedLightOnGeometry);
        }
        if c.vision.hidden != 1024
            || c.vision.intermediate != 4096
            || c.vision.layers != 24
            || c.vision.heads != 16
            || c.vision.head_dim != 64
            || c.vision.patch != 14
            || c.vision.side != 1540
        {
            return Err(Error::UnsupportedLightOnGeometry);
        }
        if integer(v, "num_channels")? != 3 {
            return Err(Error::UnsupportedLightOnGeometry);
        }
        if c.image_token >= c.vocab
            || c.eos_token >= c.vocab
            || c.pad_token >= c.vocab
            || c.image_token == c.eos_token
            || c.image_token == c.pad_token
        {
            return Err(Error::UnsupportedLightOnConfig);
        }
        let kinds = t.get("layer_types").ok_or(Error::BadLightOnConfig)?;
        let kinds = kinds.as_array().ok_or(Error::UnsupportedLightOnGeometry)?;
        if kinds.len() != c.layers as usize {
            return Err(Error::UnsupportedLightOnGeometry);
        }
        for kind in kinds {
            if kind.as_str() != Some("full_attention") {
                return Err(Error::UnsupportedLightOnConfig);
            }
        }
        Ok(c)
    }
}

fn obj(v: &Value) -> Result<&Map<String, Value>, Error> {
    v.as_object().ok_or(Error::BadLightOnConfig)
}

fn integer(o: &Map<String, Value>, key: &str) -> Result<u32, Error> {
    let value = o.get(key).ok_or(Error::BadLightOnConfig)?;
    let n = value.as_i64().ok_or(Error::BadLightOnConfig)?;
    if n <= 0 || n > i64::from(u32::MAX) {
        return Err(Error::BadLightOnConfig);
    }
    Ok(n as u32)
}

fn number(o: &Map<String, Value>, key: &str) -> Result<f64, Error> {
    let value = o.get(key).ok_or(Error::BadLightOnConfig)?;
    let n = match value {
        Value::Number(n) => n.as_f64().ok_or(Error::BadLightOnConfig)?,
        _ => return Err(Error::BadLightOnConfig),
    };
    if !n.is_finite() {
        return Err(Error::BadLightOnConfig);
    }
    Ok(n)
}

fn text<'a>(o: &'a Map<String, Value>, key: &str) -> Result<&'a str, Error> {
    o.get(key)
        .and_then(Value::as_str)
        .ok_or(Error::BadLightOnConfig)
}

fn expect_text(o: &Map<String, Value>, key: &str, expected: &str) -> Result<(), Error> {
    if text(o, key)? != expected {
        return Err(Error::UnsupportedLightOnConfig);
    }
    Ok(())
}

fn optional_text(o: &Map<String, Value>, key: &str, expected: &str) -> Result<(), Error> {
    if o.contains_key(key) {
        expect_text(o, key, expected)?;
    }
    Ok(())
}

fn expect_bool(o: &Map<String, Value>, key: &str, expected: bool) -> Result<(), Error> {
    let value = o
        .get(key)
        .ok_or(Error::BadLightOnConfig)?
        .as_bool()
        .ok_or(Error::BadLightOnConfig)?;
    if value != expected {
        return Err(Error::UnsupportedLightOnConfig);
    }
    Ok(())
}

fn optional_bool(o: &Map<String, Value>, key: &str, expected: bool) -> Result<(), Error> {
    if o.contains_key(key) {
        expect_bool(o, key, expected)?;
    }
    Ok(())
}

fn absent(o: &Map<String, Value>, key: &str) -> Result<(), Error> {
    if let Some(value) = o.get(key) {
        if !value.is_null() {
            return Err(Error::UnsupportedLightOnConfig);
        }
    }
    Ok(())
}

fn architecture(o: &Map<String, Value>, expected: &str) -> Result<(), Error> {
    let names = o
        .get("architectures")
        .ok_or(Error::BadLightOnConfig)?
        .as_array()
        .ok_or(Error::UnsupportedLightOnConfig)?;
    if names.len() != 1 {
        return Err(Error::UnsupportedLightOnConfig);
    }
    if names[0].as_str() != Some(expected) {
        return Err(Error::UnsupportedLightOnConfig);
    }
    Ok(())
}

fn rope(o: &Map<String, Value>, theta: f64) -> Result<f64, Error> {
    let r = obj(o.get("rope_parameters").ok_or(Error::BadLightOnConfig)?)?;
    expect_text(r, "rope_type", "default")?;
    if number(r, "rope_theta")? != theta {
        return Err(Error::UnsupportedLightOnConfig);
    }
    if o.contains_key("rope_theta") && number(o, "rope_theta")? != theta {
        return Err(Error::UnsupportedLightOnConfig);
    }
    absent(o, "rope_scaling")?;
    if r.contains_key("partial_rotary_factor") && number(r, "partial_rotary_factor")? != 1.0 {
        return Err(Error::UnsupportedLightOnConfig);
    }
    Ok(theta)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reject(expected: Error, from: &str, to: &str) {
        assert!(SAMPLE.contains(from), "missing {from:?}");
        let changed = SAMPLE.replace(from, to);
        assert_ne!(SAMPLE, changed);
        assert_eq!(Config::parse(changed.as_bytes()).unwrap_err(), expected);
    }

    /// Mirrors config_test.zig:6.
    #[test]
    fn lightonocr_published_1b_config_keeps_independent_projection_widths() {
        let c = Config::parse(SAMPLE.as_bytes()).unwrap();
        assert_eq!(1024, c.hidden);
        assert_eq!(2048, c.query_width());
        assert_eq!(1024, c.kv_width());
        assert_eq!(588, c.patch_width());
        assert_eq!(4096, c.merged_width());
        assert_eq!(28, c.layers);
        assert_eq!(24, c.vision.layers);
        assert_eq!(16384, c.context);
        assert_eq!(151655, c.image_token);
        assert_eq!(1e-5, c.vision.eps);
    }

    /// Mirrors config_test.zig:28.
    #[test]
    fn lightonocr_does_not_admit_unrelated_mistral3_or_changed_arithmetic() {
        reject(
            Error::UnsupportedLightOnConfig,
            "LightOnOCRForConditionalGeneration",
            "Mistral3ForConditionalGeneration",
        );
        reject(
            Error::UnsupportedLightOnConfig,
            "Qwen3ForCausalLM",
            "Qwen2ForCausalLM",
        );
        reject(
            Error::UnsupportedLightOnConfig,
            "\"use_qk_norm\": true",
            "\"use_qk_norm\": false",
        );
        reject(
            Error::UnsupportedLightOnConfig,
            "\"projector_hidden_act\": \"gelu\"",
            "\"projector_hidden_act\": \"silu\"",
        );
        reject(
            Error::UnsupportedLightOnConfig,
            "\"vision_feature_layer\": -1",
            "\"vision_feature_layer\": -2",
        );
        reject(
            Error::UnsupportedLightOnConfig,
            "\"rope_theta\": 1000000",
            "\"rope_theta\": 5000000",
        );
        reject(
            Error::UnsupportedLightOnConfig,
            "\"tie_word_embeddings\": true",
            "\"tie_word_embeddings\": false",
        );
        reject(
            Error::UnsupportedLightOnConfig,
            "\"use_sliding_window\": false",
            "\"use_sliding_window\": true",
        );
        reject(
            Error::UnsupportedLightOnConfig,
            "\"layer_types\": [",
            "\"quantization\": {\"bits\":4}, \"layer_types\": [",
        );
    }

    /// Mirrors config_test.zig:43.
    #[test]
    fn lightonocr_checks_model_geometry_and_malformed_configs_before_allocation() {
        reject(
            Error::UnsupportedLightOnGeometry,
            "\"num_attention_heads\": 16",
            "\"num_attention_heads\": 8",
        );
        reject(
            Error::UnsupportedLightOnGeometry,
            "\"head_dim\": 128",
            "\"head_dim\": 64",
        );
        reject(
            Error::UnsupportedLightOnGeometry,
            "\"spatial_merge_size\": 2",
            "\"spatial_merge_size\": 4",
        );
        reject(
            Error::UnsupportedLightOnGeometry,
            "\"patch_size\": 14",
            "\"patch_size\": 16",
        );
        reject(
            Error::UnsupportedLightOnConfig,
            "\"image_token_id\": 151655",
            "\"image_token_id\": 151645",
        );
        reject(
            Error::BadLightOnConfig,
            "\"hidden_size\": 1024",
            "\"hidden_size\": -1",
        );
        reject(
            Error::BadLightOnConfig,
            "\"num_key_value_heads\": 8",
            "\"num_key_value_heads\": 4294967296",
        );
        assert_eq!(
            Config::parse(b"[]").unwrap_err(),
            Error::BadLightOnConfig
        );
        assert_eq!(
            Config::parse(b"{").unwrap_err(),
            Error::BadLightOnConfig
        );
    }

    /// Mirrors config_test.zig:57.
    #[test]
    fn lightonocr_also_reads_the_standardized_name_with_the_same_admitted_graph() {
        let first = SAMPLE.replace("\"mistral3\"", "\"lighton_ocr\"");
        let second = first.replace(
            "LightOnOCRForConditionalGeneration",
            "LightOnOcrForConditionalGeneration",
        );
        let c = Config::parse(second.as_bytes()).unwrap();
        assert_eq!(1024, c.hidden);
    }

    /// Port-added adaptation of config_test.zig:69 (Zig's
    /// checkAllAllocationFailures has no Rust equivalent): repeated
    /// success/refusal leaves no shared state and every refusal is stable.
    #[test]
    fn lightonocr_config_parse_is_repeatable_and_allocator_failure_is_not_applicable() {
        for _ in 0..4 {
            let ok = Config::parse(SAMPLE.as_bytes()).unwrap();
            assert_eq!(1024, ok.hidden);
            assert_eq!(
                Config::parse(br#"{"model_type":"wrong"}"#).unwrap_err(),
                Error::UnsupportedLightOnConfig
            );
        }
    }
}
