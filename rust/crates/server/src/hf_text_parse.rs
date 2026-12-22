//! Built-in chat templates: Nemotron Parse's replaces the checkpoint's;
//! Unlimited-OCR-2's fills in when it ships none.
//!
//! Port of `zig/src/server/hf_text_parse.zig` (36 lines).

use serde_json::Value;

/// The template `hf_text` serves in place of `checkpoint` (the checkpoint's
/// own, "" when it has none), else None.
///
/// Upstream: `hf_text_parse.zig:5  pub fn builtIn`.
#[must_use]
pub fn built_in(model_config: &Value, checkpoint: &str) -> Option<&'static str> {
    let kind = model_config.get("model_type")?.as_str()?;
    // the bridge from server media parts to Parse's visual prefix (its OCR
    // example passes images separately)
    if kind == "nemotron_parse" {
        return Some(include_str!("../fixtures/nemotron_parse.jinja"));
    }
    if checkpoint.is_empty() && kind == tensorfold_uocr::chat::MODEL_TYPE {
        return Some(tensorfold_uocr::chat::SOURCE);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Mirrors `hf_text_parse.zig:14`: Parse's replaces the checkpoint's,
    /// Unlimited-OCR-2's only fills an empty one, others keep theirs.
    #[test]
    fn parse_replaces_the_checkpoint_and_unlimited_ocr_fills_an_empty_one() {
        let parse = include_str!("../fixtures/nemotron_parse.jinja");
        let uocr = tensorfold_uocr::chat::SOURCE;
        let cases: [(Value, &str, Option<&str>); 8] = [
            (json!({"model_type": "nemotron_parse"}), "", Some(parse)),
            (json!({"model_type": "nemotron_parse"}), "theirs", Some(parse)),
            (json!({"model_type": "unlimited-ocr"}), "", Some(uocr)),
            (json!({"model_type": "unlimited-ocr"}), "theirs", None),
            (json!({"model_type": "qwen3"}), "", None),
            (json!({"model_type": "qwen3"}), "theirs", None),
            (json!({"model_type": 7}), "", None),
            (json!([]), "", None),
        ];
        for (config, checkpoint, want) in cases {
            assert_eq!(built_in(&config, checkpoint), want, "for {config} / {checkpoint:?}");
        }
    }
}
