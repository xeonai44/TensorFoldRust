//! A routed tiny Qwen4 config with chosen MTP fields, for MTP admission and
//! loader tests.
//!
//! Port of `zig/src/families/qwen4/mtp_fixture.zig` (26 lines). The base
//! fixtures ride the crate's `tests/fixtures/`.

use serde_json::{Map, Value};

const TINY: &str = include_str!("../tests/fixtures/tiny-dense.json");
const NATIVE: &str = include_str!("../tests/fixtures/native-dense.json");

/// The tiny fixture as a routed pack (256 experts, top 8, width 512) with
/// `fields` appended to its object (upstream mtp_fixture.zig:6 config).
pub fn config(fields: &str) -> Result<String, serde_json::Error> {
    routed(TINY, fields, false)
}

/// The native engine's fixture as a routed pack without lexical layers,
/// for an engine opened on it (upstream mtp_fixture.zig:10 native).
pub fn native(fields: &str) -> Result<String, serde_json::Error> {
    routed(NATIVE, fields, true)
}

fn routed(base: &str, fields: &str, plain_layers: bool) -> Result<String, serde_json::Error> {
    let mut object: Map<String, Value> = serde_json::from_str(base)?;
    if plain_layers {
        object.insert("ple_layer_ids".into(), Value::Array(Vec::new()));
    }
    object.insert("model_type".into(), Value::String("qwen4_moe".into()));
    object.remove("intermediate_size");
    for (key, value) in [
        ("num_experts", 256),
        ("num_experts_per_tok", 8),
        ("moe_intermediate_size", 512),
        ("shared_expert_intermediate_size", 512),
    ] {
        object.insert(key.into(), Value::from(value));
    }
    let json = serde_json::to_string(&Value::Object(object))?;
    // the last '}' replaced by the appended fields
    Ok(format!("{}, {fields}}}", &json[..json.len() - 1]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config;

    #[test]
    fn the_routed_fixture_admits_with_the_appended_fields() {
        // upstream carries no test in the file; the walk pins the shape
        let text = config(r#""norm_topk_prob": true"#).unwrap();
        let mut p = crate::fields::Problem::new();
        let c = config::parse(text.as_bytes(), &mut p).expect("the routed fixture admits");
        assert_eq!(c.experts, 256);
        assert_eq!(c.top_k, 8);
        assert_eq!(c.intermediate, 512);
        // the native fixture clears the lexical layers
        let text = native(r#""norm_topk_prob": true"#).unwrap();
        let mut p = crate::fields::Problem::new();
        let _ = config::parse(text.as_bytes(), &mut p);
        let doc: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(doc["ple_layer_ids"], serde_json::json!([]));
        assert_eq!(doc["model_type"], serde_json::json!("qwen4_moe"));
    }
}
