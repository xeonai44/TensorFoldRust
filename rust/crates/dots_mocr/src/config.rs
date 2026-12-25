//! Admission for the BF16 dots.mocr Qwen2 decoder and custom image tower.
//!
//! Port of `zig/src/families/dots_mocr/config.zig` (187 lines).

use serde_json::{Map, Value};
use tensorfold_core::tokenizer::eos;

pub use crate::error::DotsError;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vision {
    pub hidden: u32,
    pub intermediate: u32,
    pub layers: u32,
    pub heads: u32,
    pub patch: u32,
    pub merge: u32,
    pub eps: f32,
}

impl Vision {
    #[must_use]
    pub fn head_dim(self) -> u32 {
        self.hidden / self.heads
    }

    #[must_use]
    pub fn merged(self) -> u32 {
        self.hidden * self.merge * self.merge
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub hidden: u32,
    pub intermediate: u32,
    pub layers: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub vocab: u32,
    pub context: u32,
    pub theta: f64,
    pub eps: f32,
    pub image_token: u32,
    pub video_token: u32,
    pub vision: Vision,
    pub end_tokens: [u32; 8],
    pub end_count: usize,
}

impl Config {
    #[must_use]
    pub fn head_dim(&self) -> u32 {
        self.hidden / self.heads
    }

    #[must_use]
    pub fn kv_width(&self) -> u32 {
        self.kv_heads * self.head_dim()
    }

    #[must_use]
    pub fn is_eos(&self, token: u32) -> bool {
        self.end_tokens[..self.end_count].contains(&token)
    }

    /// Admit the released graph only; a different architecture needs its own device proof.
    ///
    /// Upstream: `config.zig:52  Config.parse`.
    pub fn parse(config: &str, generation: &str) -> Result<Config, DotsError> {
        let doc: Value = serde_json::from_str(config).map_err(|_| DotsError::BadDotsConfig)?;
        let o = doc.as_object().ok_or(DotsError::BadDotsConfig)?;
        expect_text(o, "model_type", "dots_ocr")?;
        expect_text(o, "hidden_act", "silu")?;
        expect_text(o, "torch_dtype", "bfloat16")?;
        if o.contains_key("dtype") {
            expect_text(o, "dtype", "bfloat16")?;
        }
        let arch = o
            .get("architectures")
            .ok_or(DotsError::BadDotsConfig)?
            .as_array()
            .ok_or(DotsError::UnsupportedDotsConfig)?;
        if arch.len() != 1 || arch[0].as_str() != Some("DotsOCRForCausalLM") {
            return Err(DotsError::UnsupportedDotsConfig);
        }
        absent(o, "quantization")?;
        absent(o, "quantization_config")?;
        absent(o, "rope_scaling")?;
        absent(o, "rope_parameters")?;
        expect_bool(o, "attention_bias", true)?;
        expect_bool(o, "tie_word_embeddings", false)?;
        expect_bool(o, "use_sliding_window", false)?;
        if number(o, "attention_dropout")? != 0.0 {
            return Err(DotsError::UnsupportedDotsConfig);
        }
        if o.contains_key("use_qk_norm") {
            expect_bool(o, "use_qk_norm", false)?;
        }
        let v = o
            .get("vision_config")
            .and_then(Value::as_object)
            .ok_or(DotsError::BadDotsConfig)?;
        expect_bool(v, "use_bias", false)?;
        expect_bool(v, "is_causal", false)?;
        expect_bool(v, "post_norm", true)?;
        absent(v, "quantization")?;
        absent(v, "quantization_config")?;
        if positive(v, "num_channels")? != 3 || positive(v, "temporal_patch_size")? != 1 {
            return Err(DotsError::UnsupportedDotsConfig);
        }
        let mut c = Config {
            hidden: positive(o, "hidden_size")?,
            intermediate: positive(o, "intermediate_size")?,
            layers: positive(o, "num_hidden_layers")?,
            heads: positive(o, "num_attention_heads")?,
            kv_heads: positive(o, "num_key_value_heads")?,
            vocab: positive(o, "vocab_size")?,
            context: positive(o, "max_position_embeddings")?,
            theta: number(o, "rope_theta")?,
            eps: epsilon(o)?,
            image_token: positive(o, "image_token_id")?,
            video_token: positive(o, "video_token_id")?,
            vision: Vision {
                hidden: positive(v, "embed_dim")?,
                intermediate: positive(v, "intermediate_size")?,
                layers: positive(v, "num_hidden_layers")?,
                heads: positive(v, "num_attention_heads")?,
                patch: positive(v, "patch_size")?,
                merge: positive(v, "spatial_merge_size")?,
                eps: epsilon(v)?,
            },
            end_tokens: [0; 8],
            end_count: 0,
        };
        let text_shape = [
            c.hidden,
            c.intermediate,
            c.layers,
            c.heads,
            c.kv_heads,
            c.vocab,
            c.context,
        ];
        if text_shape != [1536, 8960, 28, 12, 2, 151936, 131072] {
            return Err(DotsError::UnsupportedDotsConfig);
        }
        let tower_shape = [
            c.vision.hidden,
            c.vision.intermediate,
            c.vision.layers,
            c.vision.heads,
            c.vision.patch,
            c.vision.merge,
        ];
        if tower_shape != [1536, 4224, 42, 12, 14, 2] {
            return Err(DotsError::UnsupportedDotsConfig);
        }
        if positive(v, "hidden_size")? != c.hidden
            || c.theta != 1_000_000.0
            || c.eps != 1e-6
            || c.vision.eps != 1e-5
        {
            return Err(DotsError::UnsupportedDotsConfig);
        }
        if o.contains_key("head_dim") && positive(o, "head_dim")? != c.head_dim() {
            return Err(DotsError::UnsupportedDotsConfig);
        }
        if c.image_token >= c.vocab || c.video_token >= c.vocab || c.image_token == c.video_token {
            return Err(DotsError::BadDotsConfig);
        }
        let generation_doc: Value =
            serde_json::from_str(generation).map_err(|_| DotsError::BadDotsConfig)?;
        let ends = eos::resolve(&doc, &generation_doc, c.vocab as usize)
            .map_err(|_| DotsError::BadEos)?;
        if ends.is_empty() || ends.len() > c.end_tokens.len() {
            return Err(DotsError::BadEos);
        }
        for &id in &ends {
            if id == c.image_token || id == c.video_token {
                return Err(DotsError::BadEos);
            }
        }
        c.end_tokens[..ends.len()].copy_from_slice(&ends);
        c.end_count = ends.len();
        Ok(c)
    }
}

/// Upstream: `config.zig:110  pub fn positive`.
pub fn positive(o: &Map<String, Value>, key: &str) -> Result<u32, DotsError> {
    let v = o.get(key).ok_or(DotsError::BadDotsConfig)?;
    let n = v.as_u64().ok_or(DotsError::BadDotsConfig)?;
    if n == 0 {
        return Err(DotsError::BadDotsConfig);
    }
    u32::try_from(n).map_err(|_| DotsError::BadDotsConfig)
}

/// Upstream: `config.zig:117  pub fn number`.
pub fn number(o: &Map<String, Value>, key: &str) -> Result<f64, DotsError> {
    let v = o.get(key).ok_or(DotsError::BadDotsConfig)?;
    let n = v.as_f64().ok_or(DotsError::BadDotsConfig)?;
    if !n.is_finite() {
        return Err(DotsError::BadDotsConfig);
    }
    Ok(n)
}

fn epsilon(o: &Map<String, Value>) -> Result<f32, DotsError> {
    let n = number(o, "rms_norm_eps")?;
    if n <= 0.0 || n > 1.0 {
        return Err(DotsError::BadDotsConfig);
    }
    Ok(n as f32)
}

/// Upstream: `config.zig:128  pub fn expectText`.
pub fn expect_text(o: &Map<String, Value>, key: &str, want: &str) -> Result<(), DotsError> {
    let v = o.get(key).ok_or(DotsError::BadDotsConfig)?;
    let s = v.as_str().ok_or(DotsError::BadDotsConfig)?;
    if s != want {
        return Err(DotsError::UnsupportedDotsConfig);
    }
    Ok(())
}

/// Upstream: `config.zig:136  pub fn expectBool`.
pub fn expect_bool(o: &Map<String, Value>, key: &str, want: bool) -> Result<(), DotsError> {
    let v = o.get(key).ok_or(DotsError::BadDotsConfig)?;
    let b = v.as_bool().ok_or(DotsError::BadDotsConfig)?;
    if b != want {
        return Err(DotsError::UnsupportedDotsConfig);
    }
    Ok(())
}

/// Upstream: `config.zig:144  pub fn absent`.
pub fn absent(o: &Map<String, Value>, key: &str) -> Result<(), DotsError> {
    if let Some(v) = o.get(key) {
        if !v.is_null() {
            return Err(DotsError::UnsupportedDotsConfig);
        }
    }
    Ok(())
}

pub const SAMPLE: &str = include_str!("../fixtures/config.json");
pub const GENERATION: &str = include_str!("../fixtures/generation_config.json");

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors config_test.zig:7 "dots: admit the released Qwen2 graph and all generation
    /// end tokens".
    #[test]
    fn admit_released_graph_and_generation_end_tokens() {
        let c = Config::parse(SAMPLE, GENERATION).unwrap();
        assert_eq!(c.head_dim(), 128);
        assert_eq!(c.kv_width(), 256);
        assert_eq!(c.vision.head_dim(), 128);
        assert_eq!(c.vision.merged(), 6144);
        assert_eq!(&c.end_tokens[..c.end_count], &[151643, 151672, 151673]);
        for id in [151643u32, 151672, 151673] {
            assert!(c.is_eos(id));
        }
        assert!(!c.is_eos(c.image_token));
    }

    /// Mirrors config_test.zig:21 "dots: refuse changed decoder and tower semantics
    /// before device work".
    #[test]
    fn refuse_changed_decoder_and_tower_semantics() {
        let changes: [(&str, &str); 11] = [
            ("\"dots_ocr\"", "\"qwen3_5\""),
            ("\"attention_bias\": true", "\"attention_bias\": false"),
            ("\"tie_word_embeddings\": false", "\"tie_word_embeddings\": true"),
            ("\"use_sliding_window\": false", "\"use_sliding_window\": true"),
            ("\"rope_scaling\": null", "\"rope_scaling\": {}"),
            ("\"num_key_value_heads\": 2", "\"num_key_value_heads\": 4"),
            ("\"post_norm\": true", "\"post_norm\": false"),
            ("\"temporal_patch_size\": 1", "\"temporal_patch_size\": 2"),
            ("\"use_bias\": false", "\"use_bias\": true"),
            ("\"is_causal\": false", "\"is_causal\": true"),
            ("\"bfloat16\"", "\"float16\""),
        ];
        for (from, to) in changes {
            let bad = SAMPLE.replace(from, to);
            assert_eq!(
                Config::parse(&bad, GENERATION),
                Err(DotsError::UnsupportedDotsConfig),
                "{from}"
            );
        }
        let quant = SAMPLE.replace(
            "\"rope_scaling\": null",
            "\"quantization_config\": {}",
        );
        assert_eq!(
            Config::parse(&quant, GENERATION),
            Err(DotsError::UnsupportedDotsConfig)
        );
    }

    /// Mirrors config_test.zig:47 "dots: malformed config and EOS are refused without
    /// integer casts or division".
    #[test]
    fn malformed_config_and_eos_are_refused() {
        for n in ["0", "-1", "1.5", "4294967296", "true"] {
            let field = format!("\"num_attention_heads\": {n}");
            let bad = SAMPLE.replace("\"num_attention_heads\": 12", &field);
            assert_eq!(
                Config::parse(&bad, GENERATION),
                Err(DotsError::BadDotsConfig),
                "{n}"
            );
        }
        for gen_text in [
            "{}",
            "{\"eos_token_id\":[151665]}",
            "{\"eos_token_id\":[151936]}",
            "{\"eos_token_id\":-1}",
        ] {
            assert_eq!(
                Config::parse(SAMPLE, gen_text),
                Err(DotsError::BadEos),
                "{gen_text}"
            );
        }
        assert_eq!(
            Config::parse("[]", GENERATION),
            Err(DotsError::BadDotsConfig)
        );
    }
}
