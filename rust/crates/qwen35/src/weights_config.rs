//! The HIP loader's configuration: the family's geometry with the
//! checkpoint's quantization table.
//!
//! Port of `zig/src/families/qwen3_5/weights/config.zig:15-37` (the ModelOpt
//! declaration checks). The `Config` itself waits on `core/modelopt.zig`'s
//! recipe admission and the family config's helpers.

use serde_json::{Map, Value};

/// Whether the checkpoint declares ModelOpt's own formats, at the root's
/// `quantization_config` or in `q` (weights/config.zig:16 isModelOpt).
pub fn is_model_opt(root: &Map<String, Value>, q: &Map<String, Value>) -> bool {
    if let Some(qc) = root.get("quantization_config").and_then(Value::as_object)
        && declares_model_opt(qc)
    {
        return true;
    }
    declares_model_opt(q)
}

/// The checks themselves: `quant_method`, `producer`, `quant_algo`, and the
/// per-module table (weights/config.zig:24 declaresModelOpt).
pub fn declares_model_opt(q: &Map<String, Value>) -> bool {
    if q.get("quant_method").and_then(Value::as_str) == Some("modelopt") {
        return true;
    }
    if q.get("producer")
        .and_then(Value::as_object)
        .and_then(|p| p.get("name"))
        .and_then(Value::as_str)
        == Some("modelopt")
    {
        return true;
    }
    if let Some(a) = q.get("quant_algo").and_then(Value::as_str)
        && (a == "NVFP4" || a == "MIXED_PRECISION")
    {
        return true;
    }
    if let Some(layers) = q.get("quantized_layers").and_then(Value::as_object) {
        for spec in layers.values() {
            if let Some(a) = spec
                .as_object()
                .and_then(|o| o.get("quant_algo"))
                .and_then(Value::as_str)
                && (a == "NVFP4" || a == "FP8")
            {
                return true;
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn object(text: &str) -> Map<String, Value> {
        serde_json::from_str::<Value>(text)
            .expect("the walk passes JSON")
            .as_object()
            .expect("an object")
            .clone()
    }

    /// Every declaration the reader looks for, and a table that declares none
    /// (weights/config.zig:15).
    #[test]
    fn every_modelopt_declaration_is_recognized() {
        for declaring in [
            r#"{"quant_method": "modelopt"}"#,
            r#"{"producer": {"name": "modelopt"}}"#,
            r#"{"quant_algo": "NVFP4"}"#,
            r#"{"quant_algo": "MIXED_PRECISION"}"#,
            r#"{"quantized_layers": {"a": {"quant_algo": "NVFP4"}}}"#,
            r#"{"quantized_layers": {"a": {"quant_algo": "FP8"}}}"#,
        ] {
            assert!(declares_model_opt(&object(declaring)), "{declaring}");
        }
        assert!(!declares_model_opt(&object(
            r#"{"bits": 4, "group_size": 64}"#
        )));
        assert!(!declares_model_opt(&object(
            r#"{"quantized_layers": {"a": {"quant_algo": "INT4"}}}"#
        )));
    }

    /// The root's `quantization_config` counts as much as the quantization map
    /// itself (weights/config.zig:16).
    #[test]
    fn the_root_and_the_map_are_both_read() {
        let none = Map::new();
        assert!(is_model_opt(
            &object(r#"{"quantization_config": {"quant_method": "modelopt"}}"#),
            &none
        ));
        assert!(is_model_opt(&none, &object(r#"{"quant_algo": "NVFP4"}"#)));
        assert!(!is_model_opt(
            &object(r#"{"quantization_config": {"bits": 4}}"#),
            &object(r#"{"bits": 8}"#)
        ));
    }
}
