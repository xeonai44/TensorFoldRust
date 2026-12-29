//! Checkpoint geometry for the two Xe2 Flash Next kernel images.
//!
//! Port of `zig/src/families/flashnext/xpu_shape.zig` (141 lines).

use serde_json::{Map, Value};
use std::path::Path;

/// One kernel image's geometry.
///
/// Upstream: `xpu_shape.zig:4  pub const Shape`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub layers: usize,
    pub hidden: u32,
    pub low: u32,
    pub experts: u32,
    pub topk: u32,
    pub expert_width: u32,
    pub q_heads: usize,
    pub v_heads: usize,
    pub fp8: bool,
}

impl Shape {
    /// The wide projection's width.
    ///
    /// Upstream: `xpu_shape.zig:14  pub fn wide`.
    pub fn wide(&self) -> u32 {
        self.hidden * 4
    }

    /// The linear-attention layers (three of every four).
    ///
    /// Upstream: `xpu_shape.zig:18  pub fn linear`.
    pub fn linear(&self) -> usize {
        self.layers * 3 / 4
    }

    /// The full-attention layers (one of every four).
    ///
    /// Upstream: `xpu_shape.zig:22  pub fn attention`.
    pub fn attention(&self) -> usize {
        self.layers / 4
    }
}

/// The Flash Next image (xpu_shape.zig:25).
pub const FLASH_NEXT: Shape = Shape {
    layers: 48,
    hidden: 2560,
    low: 320,
    experts: 512,
    topk: 10,
    expert_width: 640,
    q_heads: 24,
    v_heads: 48,
    fp8: false,
};

/// The Qwen4 fp8 image (xpu_shape.zig:26).
pub const QWEN4_FP8: Shape = Shape {
    layers: 40,
    hidden: 2048,
    low: 256,
    experts: 256,
    topk: 8,
    expert_width: 512,
    q_heads: 16,
    v_heads: 32,
    fp8: true,
};

/// The geometry reader's refusals.
#[derive(Debug)]
pub enum Error {
    UnsupportedXpuFlashNextShape,
    UnsupportedQwen4XpuFormat,
    Json(serde_json::Error),
    Io(std::io::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::UnsupportedXpuFlashNextShape => f.write_str("UnsupportedXpuFlashNextShape"),
            Error::UnsupportedQwen4XpuFormat => f.write_str("UnsupportedQwen4XpuFormat"),
            Error::Json(e) => e.fmt(f),
            Error::Io(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Self {
        Error::Json(e)
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

fn is_integer(value: &Value, expected: usize) -> bool {
    match value {
        Value::Number(n) => n.as_u64() == Some(expected as u64),
        _ => false,
    }
}

fn expect(map: &Map<String, Value>, key: &str, expected: usize) -> Result<(), Error> {
    match map.get(key) {
        Some(v) if is_integer(v, expected) => Ok(()),
        _ => Err(Error::UnsupportedXpuFlashNextShape),
    }
}

fn expect_string(map: &Map<String, Value>, key: &str, expected: &str) -> Result<(), Error> {
    match map.get(key) {
        Some(Value::String(s)) if s == expected => Ok(()),
        _ => Err(Error::UnsupportedXpuFlashNextShape),
    }
}

fn expect_number(map: &Map<String, Value>, key: &str, expected: f64) -> Result<(), Error> {
    let number = match map.get(key) {
        Some(Value::Number(n)) => n.as_f64(),
        _ => None,
    };
    if number != Some(expected) {
        return Err(Error::UnsupportedXpuFlashNextShape);
    }
    Ok(())
}

fn expect_false(map: &Map<String, Value>, key: &str) -> Result<(), Error> {
    match map.get(key) {
        Some(Value::Bool(false)) => Ok(()),
        _ => Err(Error::UnsupportedXpuFlashNextShape),
    }
}

fn arithmetic(t: &Map<String, Value>) -> Result<(), Error> {
    expect_string(t, "model_type", "qwen4_moe_text")?;
    expect_string(t, "hidden_act", "silu")?;
    expect_string(t, "output_gate_type", "sigmoid")?;
    expect_string(t, "mamba_ssm_dtype", "float32")?;
    expect_false(t, "attention_bias")?;
    expect_false(t, "tie_word_embeddings")?;
    expect_number(t, "rms_norm_eps", 1e-6)?;
    expect_number(t, "partial_rotary_factor", 0.25)?;
    let Some(Value::Object(rope)) = t.get("rope_parameters") else {
        return Err(Error::UnsupportedXpuFlashNextShape);
    };
    expect_string(rope, "rope_type", "default")?;
    expect_number(rope, "rope_theta", 10_000_000.0)?;
    expect_number(rope, "partial_rotary_factor", 0.25)
}

/// `dir`'s config.json as a shape.
///
/// Upstream: `xpu_shape.zig:66  pub fn read`.
///
/// # Errors
/// The file's own error, or the parse's.
pub fn read(dir: &Path) -> Result<Shape, Error> {
    let bytes = std::fs::read(dir.join("config.json"))?;
    parse(&bytes)
}

/// A config document as a shape.
///
/// Upstream: `xpu_shape.zig:83  pub fn parse`.
///
/// # Errors
/// [`Error::UnsupportedXpuFlashNextShape`] for an image whose geometry differs,
/// and [`Error::UnsupportedQwen4XpuFormat`] for another quantization.
pub fn parse(bytes: &[u8]) -> Result<Shape, Error> {
    let parsed: Value = serde_json::from_slice(bytes)?;
    let Value::Object(root) = &parsed else {
        return Err(Error::UnsupportedXpuFlashNextShape);
    };
    let Some(Value::String(tag)) = root.get("model_type") else {
        return Err(Error::UnsupportedXpuFlashNextShape);
    };
    if tag == "qwen4_exp" {
        return Ok(FLASH_NEXT);
    }
    if tag != "qwen4_moe" {
        return Err(Error::UnsupportedXpuFlashNextShape);
    }
    let Some(Value::Object(quant)) = root.get("quantization_config") else {
        return Err(Error::UnsupportedQwen4XpuFormat);
    };
    match quant.get("quant_method") {
        Some(Value::String(method)) if method == "fp8" => {}
        _ => return Err(Error::UnsupportedQwen4XpuFormat),
    }
    let Some(Value::Array(block)) = quant.get("weight_block_size") else {
        return Err(Error::UnsupportedQwen4XpuFormat);
    };
    if block.len() != 2 || block.iter().any(|item| !is_integer(item, 128)) {
        return Err(Error::UnsupportedQwen4XpuFormat);
    }
    let Some(Value::Object(t)) = root.get("text_config") else {
        return Err(Error::UnsupportedXpuFlashNextShape);
    };
    arithmetic(t)?;
    let s = QWEN4_FP8;
    expect(t, "hidden_size", s.hidden as usize)?;
    expect(t, "num_hidden_layers", s.layers)?;
    expect(t, "num_attention_heads", s.q_heads)?;
    expect(t, "num_key_value_heads", 2)?;
    expect(t, "head_dim", 256)?;
    expect(t, "linear_num_key_heads", 16)?;
    expect(t, "linear_num_value_heads", s.v_heads)?;
    expect(t, "linear_key_head_dim", 128)?;
    expect(t, "linear_value_head_dim", 128)?;
    expect(t, "linear_conv_kernel_dim", 4)?;
    expect(t, "num_experts", s.experts as usize)?;
    expect(t, "num_experts_per_tok", s.topk as usize)?;
    expect(t, "moe_intermediate_size", s.expert_width as usize)?;
    expect(
        t,
        "shared_expert_intermediate_size",
        s.expert_width as usize,
    )?;
    expect(t, "hc_count", 4)?;
    expect(t, "hc_lowrank", s.low as usize)?;
    expect(t, "vocab_size", 248320)?;
    expect(t, "indexer_n_heads", 4)?;
    expect(t, "indexer_kv_heads", 1)?;
    expect(t, "indexer_head_dim", 128)?;
    expect(t, "indexer_budget", 2048)?;
    expect(t, "indexer_compress_ratio", 4)?;
    expect(t, "ngram_size", 3)?;
    expect(t, "heads_per_ngram", 8)?;
    expect(t, "ple_embed_dim", s.hidden as usize)?;
    expect(t, "ple_conv_kernel_size", 4)?;
    let Some(Value::Array(ple)) = t.get("ple_layer_ids") else {
        return Err(Error::UnsupportedXpuFlashNextShape);
    };
    if ple.len() != 1 || !is_integer(&ple[0], 2) {
        return Err(Error::UnsupportedXpuFlashNextShape);
    }
    let Some(Value::Array(kinds)) = t.get("layer_types") else {
        return Err(Error::UnsupportedXpuFlashNextShape);
    };
    if kinds.len() != s.layers {
        return Err(Error::UnsupportedXpuFlashNextShape);
    }
    for (i, kind) in kinds.iter().enumerate() {
        let expected = if i % 4 == 3 {
            "full_attention"
        } else {
            "linear_attention"
        };
        match kind {
            Value::String(k) if k == expected => {}
            _ => return Err(Error::UnsupportedXpuFlashNextShape),
        }
    }
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk for the reader; this valid Qwen4 fp8 text config is
    /// the fixture the others perturb.
    fn qwen4_config() -> String {
        let kinds: Vec<String> = (0..40)
            .map(|i| {
                format!(
                    "\"{}\"",
                    if i % 4 == 3 {
                        "full_attention"
                    } else {
                        "linear_attention"
                    }
                )
            })
            .collect();
        format!(
            r#"{{
            "model_type": "qwen4_moe",
            "quantization_config": {{ "quant_method": "fp8", "weight_block_size": [128, 128] }},
            "text_config": {{
                "model_type": "qwen4_moe_text", "hidden_act": "silu",
                "output_gate_type": "sigmoid", "mamba_ssm_dtype": "float32",
                "attention_bias": false, "tie_word_embeddings": false,
                "rms_norm_eps": 1e-6, "partial_rotary_factor": 0.25,
                "rope_parameters": {{ "rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25 }},
                "hidden_size": 2048, "num_hidden_layers": 40, "num_attention_heads": 16,
                "num_key_value_heads": 2, "head_dim": 256,
                "linear_num_key_heads": 16, "linear_num_value_heads": 32,
                "linear_key_head_dim": 128, "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4, "num_experts": 256, "num_experts_per_tok": 8,
                "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512,
                "hc_count": 4, "hc_lowrank": 256, "vocab_size": 248320,
                "indexer_n_heads": 4, "indexer_kv_heads": 1, "indexer_head_dim": 128,
                "indexer_budget": 2048, "indexer_compress_ratio": 4,
                "ngram_size": 3, "heads_per_ngram": 8,
                "ple_embed_dim": 2048, "ple_conv_kernel_size": 4, "ple_layer_ids": [2],
                "layer_types": [{}]
            }}
        }}"#,
            kinds.join(", ")
        )
    }

    /// Upstream has no walk for the admitted image; this one pins the Qwen4 fp8
    /// shape and the Flash Next tag.
    #[test]
    fn the_qwen4_fp8_text_config_is_admitted() {
        let s = parse(qwen4_config().as_bytes()).expect("the released geometry");
        assert_eq!(s, QWEN4_FP8);
        assert_eq!(s.wide(), 8192);
        assert_eq!(s.linear(), 30);
        assert_eq!(s.attention(), 10);
        assert_eq!(
            parse(br#"{"model_type": "qwen4_exp"}"#).expect("the exp tag"),
            FLASH_NEXT
        );
        assert_eq!(FLASH_NEXT.linear(), 36);
        assert_eq!(FLASH_NEXT.attention(), 12);
    }

    /// Upstream has no walk for the refusals; this one pins a wrong geometry,
    /// a non-fp8 quantization, a bad block size, a wrong layer pattern and the
    /// JSON error.
    #[test]
    fn a_wrong_geometry_quantization_or_layer_pattern_is_refused() {
        let good = qwen4_config();
        let wrong = good.replace("\"num_experts\": 256", "\"num_experts\": 128");
        assert!(matches!(
            parse(wrong.as_bytes()),
            Err(Error::UnsupportedXpuFlashNextShape)
        ));
        let method = good.replace("\"quant_method\": \"fp8\"", "\"quant_method\": \"int4\"");
        assert!(matches!(
            parse(method.as_bytes()),
            Err(Error::UnsupportedQwen4XpuFormat)
        ));
        let block = good.replace("[128, 128]", "[64, 128]");
        assert!(matches!(
            parse(block.as_bytes()),
            Err(Error::UnsupportedQwen4XpuFormat)
        ));
        let pattern = good.replacen("\"full_attention\"", "\"linear_attention\"", 1);
        assert!(matches!(
            parse(pattern.as_bytes()),
            Err(Error::UnsupportedXpuFlashNextShape)
        ));
        assert!(matches!(
            parse(b"{}"),
            Err(Error::UnsupportedXpuFlashNextShape)
        ));
        assert!(matches!(parse(b"nope"), Err(Error::Json(_))));
    }

    /// The official Qwen4-35B-A3B-FP8 config.json text (upstream
    /// `xpu_shape_test.zig:10  const official`).
    const OFFICIAL: &str = r#"{"model_type":"qwen4_moe","quantization_config":{"quant_method":"fp8","weight_block_size":[128,128]},"text_config":{
"model_type":"qwen4_moe_text","hidden_size":2048,"num_hidden_layers":40,"num_attention_heads":16,
"hidden_act":"silu","attention_bias":false,"rms_norm_eps":1e-6,"output_gate_type":"sigmoid",
"partial_rotary_factor":0.25,"mamba_ssm_dtype":"float32","tie_word_embeddings":false,
"rope_parameters":{"rope_type":"default","rope_theta":10000000,"partial_rotary_factor":0.25},
"num_key_value_heads":2,"head_dim":256,"linear_num_key_heads":16,"linear_num_value_heads":32,
"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,
"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,
"shared_expert_intermediate_size":512,"hc_count":4,"hc_lowrank":256,"vocab_size":248320,
"indexer_n_heads":4,"indexer_kv_heads":1,"indexer_head_dim":128,"indexer_budget":2048,
"indexer_compress_ratio":4,"ngram_size":3,"heads_per_ngram":8,"ple_embed_dim":2048,
"ple_conv_kernel_size":4,"ple_layer_ids":[2],"layer_types":[
"linear_attention","linear_attention","linear_attention","full_attention",
"linear_attention","linear_attention","linear_attention","full_attention",
"linear_attention","linear_attention","linear_attention","full_attention",
"linear_attention","linear_attention","linear_attention","full_attention",
"linear_attention","linear_attention","linear_attention","full_attention",
"linear_attention","linear_attention","linear_attention","full_attention",
"linear_attention","linear_attention","linear_attention","full_attention",
"linear_attention","linear_attention","linear_attention","full_attention",
"linear_attention","linear_attention","linear_attention","full_attention",
"linear_attention","linear_attention","linear_attention","full_attention"]}
}"#;

    fn sub(needle: &str, replacement: &str) -> Vec<u8> {
        let out = OFFICIAL.replace(needle, replacement);
        assert_ne!(out.as_str(), OFFICIAL, "edit {needle} did not match");
        out.into_bytes()
    }

    #[derive(Clone, Copy)]
    enum Expected {
        Shape,
        Quant,
    }

    fn refused_edit(text: &[u8], expected: Expected) {
        match expected {
            Expected::Shape => assert!(matches!(
                parse(text),
                Err(Error::UnsupportedXpuFlashNextShape)
            )),
            Expected::Quant => assert!(matches!(
                parse(text),
                Err(Error::UnsupportedQwen4XpuFormat)
            )),
        }
    }

    /// Upstream: `xpu_shape_test.zig:40`.
    #[test]
    fn the_official_qwen4_35b_a3b_fp8_config_is_admitted_by_the_xpu_geometry_gate() {
        let s = parse(OFFICIAL.as_bytes()).expect("the official config");
        assert_eq!(s.layers, 40);
        assert_eq!(s.hidden, 2048);
        assert!(s.fp8);
    }

    /// Upstream: `xpu_shape_test.zig:47`.
    #[test]
    fn one_wrong_field_of_each_kind_is_refused_with_its_named_error() {
        let cases = [
            ("\"hidden_size\":2048", "\"hidden_size\":2560", Expected::Shape),
            ("\"num_hidden_layers\":40", "\"num_hidden_layers\":48", Expected::Shape),
            ("\"num_experts\":256", "\"num_experts\":512", Expected::Shape),
            ("\"num_experts_per_tok\":8", "\"num_experts_per_tok\":10", Expected::Shape),
            ("\"num_attention_heads\":16", "\"num_attention_heads\":24", Expected::Shape),
            ("\"num_key_value_heads\":2", "\"num_key_value_heads\":4", Expected::Shape),
            ("\"head_dim\":256", "\"head_dim\":128", Expected::Shape),
            ("\"ple_embed_dim\":2048", "\"ple_embed_dim\":2560", Expected::Shape),
        ];
        for (needle, replacement, expected) in cases {
            let text = sub(needle, replacement);
            refused_edit(&text, expected);
        }
        let block = sub("weight_block_size\":[128,128]", "weight_block_size\":[64,128]");
        refused_edit(&block, Expected::Quant);
        let method = sub("\"quant_method\":\"fp8\"", "\"quant_method\":\"affine\"");
        refused_edit(&method, Expected::Quant);
        let pattern = sub(
            "\"linear_attention\",\"linear_attention\",\"linear_attention\",\"full_attention\",",
            "\"linear_attention\",\"linear_attention\",\"linear_attention\",\"linear_attention\",",
        );
        refused_edit(&pattern, Expected::Shape);
        let ple_id = sub("\"ple_layer_ids\":[2]", "\"ple_layer_ids\":[3]");
        refused_edit(&ple_id, Expected::Shape);
        let other = sub("qwen4_moe", "qwen4_moe_draft");
        refused_edit(&other, Expected::Shape);
    }

    /// Upstream: `xpu_shape_test.zig:95`.
    #[test]
    fn the_quantization_blocks_presence_and_arity_are_part_of_the_gate() {
        let qwen4_exp =
            "{\"model_type\":\"qwen4_exp\",\"text_config\":{\"hidden_size\":2560,\"num_hidden_layers\":48}}";
        let s = parse(qwen4_exp.as_bytes()).expect("the exp tag");
        assert!(!s.fp8);
        let no_quant = sub(
            ",\"quantization_config\":{\"quant_method\":\"fp8\",\"weight_block_size\":[128,128]}",
            "",
        );
        refused_edit(&no_quant, Expected::Quant);
        let three = sub("weight_block_size\":[128,128]", "weight_block_size\":[128,128,128]");
        refused_edit(&three, Expected::Quant);
    }

    /// Upstream: `xpu_shape_test.zig:110`.
    #[test]
    fn the_layer_patterns_length_and_membership_are_both_checked() {
        let short = sub(
            "\"linear_attention\",\"linear_attention\",\"linear_attention\",\"full_attention\"]",
            "\"linear_attention\",\"linear_attention\",\"full_attention\"]",
        );
        refused_edit(&short, Expected::Shape);
        let wrong = sub(
            "\"linear_attention\",\"linear_attention\",\"linear_attention\",\"full_attention\",",
            "\"linear_attention\",\"linear_attention\",\"full_attention\",\"full_attention\",",
        );
        refused_edit(&wrong, Expected::Shape);
    }

    /// `zig/tests/fixtures/qwen4_fp8`: the published config and facts, copied
    /// byte-identically into `fixtures/qwen4_fp8/` (`cmp`).
    const FIXTURE_CONFIG: &[u8] = include_bytes!("../fixtures/qwen4_fp8/config.json");
    const FIXTURE_FACTS: &[u8] = include_bytes!("../fixtures/qwen4_fp8/facts.json");

    /// The published config with `edit` applied to its text_config,
    /// serialized again.
    fn varied(edit: impl FnOnce(&mut Map<String, Value>)) -> Vec<u8> {
        let mut root: Value =
            serde_json::from_slice(FIXTURE_CONFIG).expect("published config");
        let text = root
            .get_mut("text_config")
            .and_then(Value::as_object_mut)
            .expect("text_config");
        edit(text);
        serde_json::to_vec(&root).expect("serialize")
    }

    fn refused(edit: impl FnOnce(&mut Map<String, Value>)) {
        let bytes = varied(edit);
        assert!(
            matches!(parse(&bytes), Err(Error::UnsupportedXpuFlashNextShape)),
            "{bytes:?}"
        );
    }

    /// Upstream: `xpu_shape_test.zig:140`.
    #[test]
    fn qwen4_fp8_geometry_published_config_digest_parses_to_the_fp8_shape() {
        use sha2::{Digest, Sha256};
        let digest = Sha256::digest(FIXTURE_CONFIG);
        let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        let doc: Value =
            serde_json::from_slice(FIXTURE_FACTS).expect("facts.json");
        let want = doc
            .get("sha256")
            .and_then(|v| v.get("config.json"))
            .and_then(Value::as_str)
            .expect("facts sha256.config.json");
        assert_eq!(want, hex);
        assert_eq!(QWEN4_FP8, parse(FIXTURE_CONFIG).expect("published config"));
        let same = varied(|_| {});
        assert_eq!(QWEN4_FP8, parse(&same).expect("re-serialized base"));
    }

    /// Upstream: `xpu_shape_test.zig:157`.
    #[test]
    fn qwen4_fp8_geometry_a_missing_head_dim_is_refused() {
        refused(|o| {
            o.remove("head_dim");
        });
    }

    /// Upstream: `xpu_shape_test.zig:165`.
    #[test]
    fn qwen4_fp8_geometry_a_vocab_size_one_past_the_published_is_refused() {
        refused(|o| {
            o.insert("vocab_size".into(), serde_json::json!(248321));
        });
    }

    /// Upstream: `xpu_shape_test.zig:173`.
    #[test]
    fn qwen4_fp8_geometry_layer_types_missing_or_one_short_is_refused() {
        refused(|o| {
            o.remove("layer_types");
        });
        refused(|o| {
            o.get_mut("layer_types")
                .and_then(Value::as_array_mut)
                .expect("layer_types")
                .pop();
        });
    }

    /// Upstream: `xpu_shape_test.zig:186`.
    #[test]
    fn qwen4_fp8_geometry_a_field_that_is_not_an_integer_is_refused() {
        refused(|o| {
            o.insert("num_experts".into(), Value::String("256".into()));
        });
    }

    /// Upstream: `xpu_shape_test.zig:194`.
    #[test]
    fn qwen4_fp8_geometry_a_ple_layer_list_other_than_2_is_refused() {
        refused(|o| {
            o.insert("ple_layer_ids".into(), serde_json::json!([3]));
        });
    }

    /// Upstream: `xpu_shape_test.zig:204`.
    #[test]
    fn qwen4_fp8_geometry_fixed_kernel_arithmetic_cannot_silently_ignore_config_overrides() {
        let cases = [
            ("hidden_act", "\"gelu\""),
            ("attention_bias", "true"),
            ("rms_norm_eps", "0.00001"),
            ("output_gate_type", "\"tanh\""),
            ("partial_rotary_factor", "0.5"),
            ("mamba_ssm_dtype", "\"bfloat16\""),
            ("tie_word_embeddings", "true"),
            ("rope_parameters", "null"),
            (
                "rope_parameters",
                "{\"rope_type\":\"linear\",\"rope_theta\":10000000,\"partial_rotary_factor\":0.25}",
            ),
            (
                "rope_parameters",
                "{\"rope_type\":\"default\",\"rope_theta\":10000,\"partial_rotary_factor\":0.25}",
            ),
            (
                "rope_parameters",
                "{\"rope_type\":\"default\",\"rope_theta\":10000000,\"partial_rotary_factor\":0.5}",
            ),
        ];
        for (field, value) in cases {
            let value: Value = serde_json::from_str(value).expect("case JSON");
            let bytes = varied(|o| {
                o.insert(field.into(), value);
            });
            assert!(
                matches!(parse(&bytes), Err(Error::UnsupportedXpuFlashNextShape)),
                "{field}"
            );
        }
    }

    /// Upstream: `xpu_shape_test.zig:231`.
    #[test]
    fn qwen4_fp8_geometry_missing_arithmetic_and_malformed_scalar_types_are_refused() {
        refused(|o| {
            o.remove("rms_norm_eps");
        });
        refused(|o| {
            o.insert("attention_bias".into(), Value::String("false".into()));
        });
    }
}
