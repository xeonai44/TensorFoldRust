//! A tower's RoPE keys, read one way: `rope_parameters`, the legacy
//! `rope_scaling`, and the top-level keys behind them.
//!
//! Port of `zig/src/core/rope_config.zig` (134 lines).

use serde_json::{Map, Value};

/// The rope config's refusal (upstream's `error.BadRopeConfig`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BadRopeConfig;

impl std::fmt::Display for BadRopeConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadRopeConfig")
    }
}

impl std::error::Error for BadRopeConfig {}

/// `rope_parameters`: None when absent or null; anything but an object is
/// refused (upstream rope_config.zig:8 params).
pub fn params(tower: &Map<String, Value>) -> Result<Option<&Map<String, Value>>, BadRopeConfig> {
    match tower.get("rope_parameters") {
        None => Ok(None),
        Some(Value::Null) => Ok(None),
        Some(Value::Object(o)) => Ok(Some(o)),
        _ => Err(BadRopeConfig),
    }
}

/// The `rope_parameters` key naming a RoPE other than default (YaRN for
/// one), or None (upstream rope_config.zig:18 typed).
pub fn typed(rope: Option<&Map<String, Value>>) -> Option<&'static str> {
    let r = rope?;
    for (key, name) in [
        ("rope_type", "rope_parameters.rope_type"),
        ("type", "rope_parameters.type"),
    ] {
        if let Some(v) = r.get(key) {
            if v.as_str() != Some("default") {
                return Some(name);
            }
        }
    }
    None
}

/// Whether the tower sets the legacy `rope_scaling`: transformers reads it
/// as the config's `rope_parameters` (upstream rope_config.zig:27 legacy).
pub fn legacy(tower: &Map<String, Value>) -> bool {
    match tower.get("rope_scaling") {
        None => false,
        Some(v) => !v.is_null(),
    }
}

/// The key asking for scaled RoPE, in either form, or None for plain RoPE
/// (upstream rope_config.zig:33 scaled).
pub fn scaled(tower: &Map<String, Value>, rope: Option<&Map<String, Value>>) -> Option<&'static str> {
    if let Some(key) = typed(rope) {
        return Some(key);
    }
    if legacy(tower) {
        Some("rope_scaling")
    } else {
        None
    }
}

/// Where `pick` looks (upstream rope_config.zig:39 From).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum From {
    Params,
    Both,
    Truthy,
}

/// The values in their order (`std.enums.values`).
pub const FROM_VALUES: [From; 3] = [From::Params, From::Both, From::Truthy];

/// Python's truth of a JSON value (upstream rope_config.zig:65 truthy).
pub fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().unwrap_or(0.0) != 0.0,
        Value::String(s) => !s.is_empty(),
        Value::Array(l) => !l.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// `key` from `rope_parameters`, else (per `from`) the tower's top-level
/// key, else None (upstream rope_config.zig:42 pick).
pub fn pick<'a>(
    rope: Option<&'a Map<String, Value>>,
    tower: &'a Map<String, Value>,
    key: &str,
    from: From,
) -> Option<&'a Value> {
    if let Some(v) = rope.and_then(|r| r.get(key)) {
        return Some(v);
    }
    let v = match from {
        From::Params => return None,
        From::Both | From::Truthy => tower.get(key)?,
    };
    if from == From::Truthy && !truthy(v) {
        return None;
    }
    Some(v)
}

/// The block a scaled RoPE's parameters come from (upstream
/// rope_config.zig:52 Block).
#[derive(Clone, Debug)]
pub struct Block {
    pub map: Map<String, Value>,
    pub legacy: bool,
}

/// `rope_scaling` when it is an object, else `rope`; a `rope_scaling`
/// neither null nor an object is refused (upstream rope_config.zig:55
/// block).
pub fn block(tower: &Map<String, Value>, rope: &Map<String, Value>) -> Result<Block, BadRopeConfig> {
    match tower.get("rope_scaling") {
        None => Ok(Block {
            map: rope.clone(),
            legacy: false,
        }),
        Some(Value::Null) => Ok(Block {
            map: rope.clone(),
            legacy: false,
        }),
        Some(Value::Object(o)) => Ok(Block {
            map: o.clone(),
            legacy: true,
        }),
        _ => Err(BadRopeConfig),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn parsed(text: &str) -> Map<String, Value> {
        serde_json::from_str::<Value>(text)
            .expect("JSON")
            .as_object()
            .expect("an object")
            .clone()
    }

    #[test]
    fn yarn_in_either_form_is_named_by_its_key_default_absent_and_null_are_plain() {
        // upstream rope_config.zig:81's test
        let cases = [
            ("{}", None),
            ("{\"rope_parameters\":null,\"rope_scaling\":null}", None),
            ("{\"rope_parameters\":{\"rope_type\":\"default\",\"rope_theta\":1e7}}", None),
            ("{\"rope_parameters\":{\"type\":\"default\"}}", None),
            ("{\"rope_parameters\":{\"rope_type\":\"yarn\",\"factor\":4}}", Some("rope_parameters.rope_type")),
            ("{\"rope_parameters\":{\"type\":\"yarn\"}}", Some("rope_parameters.type")),
            ("{\"rope_parameters\":{\"rope_type\":4}}", Some("rope_parameters.rope_type")),
            ("{\"rope_parameters\":{\"rope_type\":\"default\",\"type\":\"yarn\"}}", Some("rope_parameters.type")),
            ("{\"rope_scaling\":{\"rope_type\":\"yarn\",\"factor\":4}}", Some("rope_scaling")),
            ("{\"rope_scaling\":{\"type\":\"default\"}}", Some("rope_scaling")),
            ("{\"rope_parameters\":{\"rope_type\":\"yarn\"},\"rope_scaling\":{\"type\":\"yarn\"}}", Some("rope_parameters.rope_type")),
        ];
        for (text, want) in cases {
            let t = parsed(text);
            let got = scaled(&t, params(&t).unwrap());
            assert_eq!(got, want, "{text}");
        }
        assert_eq!(params(&parsed("{\"rope_parameters\":4}")).err(), Some(BadRopeConfig));
    }

    #[test]
    fn rope_parameters_key_wins_the_top_level_key_is_read_per_from() {
        // upstream rope_config.zig:106's test
        let both = parsed("{\"rope_theta\":5,\"rope_parameters\":{\"rope_theta\":7}}");
        for f in FROM_VALUES {
            assert_eq!(pick(params(&both).unwrap(), &both, "rope_theta", f), Some(&json!(7)));
        }
        let top = parsed("{\"rope_theta\":5,\"rope_parameters\":{}}");
        assert_eq!(pick(params(&top).unwrap(), &top, "rope_theta", From::Params), None);
        assert_eq!(pick(params(&top).unwrap(), &top, "rope_theta", From::Both), Some(&json!(5)));
        assert_eq!(pick(params(&top).unwrap(), &top, "rope_theta", From::Truthy), Some(&json!(5)));
        let zero = parsed("{\"rope_theta\":0}");
        assert_eq!(pick(None, &zero, "rope_theta", From::Both), Some(&json!(0)));
        assert_eq!(pick(None, &zero, "rope_theta", From::Truthy), None);
        let held = parsed("{\"rope_parameters\":{\"rope_theta\":null}}");
        assert_eq!(pick(params(&held).unwrap(), &held, "rope_theta", From::Truthy), Some(&Value::Null));
    }

    #[test]
    fn a_legacy_rope_scaling_object_is_the_block_null_keeps_rope_parameters_other_values_are_refused() {
        // upstream rope_config.zig:123's test
        let rope = parsed("{\"rope_type\":\"default\"}");
        let old = block(&parsed("{\"rope_scaling\":{\"type\":\"yarn\"}}"), &rope).unwrap();
        assert!(old.legacy && old.map.get("type").is_some());
        let none = block(&parsed("{\"rope_scaling\":null}"), &rope).unwrap();
        assert!(!none.legacy && none.map.get("rope_type").is_some());
        assert!(!block(&parsed("{}"), &rope).unwrap().legacy);
        assert_eq!(
            block(&parsed("{\"rope_scaling\":\"yarn\"}"), &rope).err(),
            Some(BadRopeConfig)
        );
    }
}
