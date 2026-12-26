//! Inkling 2's required calls in its template's own form: each call a model
//! message, then the end of sampling.
//!
//! Port of `zig/src/server/tool_grammar_inkling.zig` (39 lines, 1 test).

use crate::tool_grammar as tg;
use serde_json::{Map, Value};

/// Upstream: `tool_grammar_inkling.zig:7  pub const open`.
pub const OPEN: &str = "<|message_model|>";
/// Upstream: `tool_grammar_inkling.zig:8  pub const invoke`.
pub const INVOKE: &str = "<|content_invoke_tool_json|>";
/// Upstream: `tool_grammar_inkling.zig:9  pub const end`.
pub const END: &str = "<|end_message|>";

/// Whether `rendered`, the template's turn calling `probe`, writes Inkling 2's
/// own call message. Upstream: `tool_grammar_inkling.zig:12  pub fn isNative`.
#[must_use]
pub fn is_native(rendered: &str, probe: &str) -> bool {
    rendered.contains(&format!("{OPEN}{probe}{INVOKE}"))
}

/// The structural tag: one call message, or (`parallel`) one or more back to
/// back; the stop is the end of sampling. Upstream: `tool_grammar_inkling.zig:17
/// pub fn build`.
#[must_use]
pub fn build(tools: &[Value], parallel: bool) -> String {
    let calls: Vec<Value> = tools
        .iter()
        .map(|tool| call(&crate::tool_specs::tool_name(tool), tg::parameters(tool)))
        .collect();
    let one = if calls.len() == 1 {
        calls[0].clone()
    } else {
        tg::node("or", &[("elements", Value::Array(calls))])
    };
    let format = if !parallel {
        one.clone()
    } else {
        tg::node(
            "sequence",
            &[(
                "elements",
                tg::list(&[one.clone(), tg::node("star", &[("content", one)])]),
            )],
        )
    };
    let tag = tg::node("structural_tag", &[("format", format)]);
    crate::json_write::dumps_with(
        &tag,
        &crate::json_write::Options {
            ascii: false,
            compact: true,
        },
    )
}

/// `<|message_model|>NAME<|content_invoke_tool_json|>{"name":NAME,"args":{...}}<|end_message|>`,
/// args in `schema`. Upstream: `tool_grammar_inkling.zig:27 fn call`.
fn call(name: &str, schema: Value) -> Value {
    let mut fixed = Map::new();
    fixed.insert("const".into(), Value::String(name.to_string()));
    let mut props = Map::new();
    props.insert("name".into(), Value::Object(fixed));
    props.insert("args".into(), schema);
    let mut whole = Map::new();
    whole.insert("type".into(), Value::String("object".into()));
    whole.insert("properties".into(), Value::Object(props));
    whole.insert(
        "required".into(),
        tg::list(&[Value::String("name".into()), Value::String("args".into())]),
    );
    let opener = format!("{OPEN}{name}{INVOKE}");
    tg::node(
        "sequence",
        &[(
            "elements",
            tg::list(&[
                tg::constant(&opener),
                tg::arguments(Value::Object(whole), "json"),
                tg::constant(END),
            ]),
        )],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `tool_grammar_inkling.zig:35  test "Inkling 2 reply: the native required grammar writes each call as its own model message, repeated only in parallel"`.
    #[test]
    fn inkling_native_required_grammar_writes_each_call_as_its_own_model_message() {
        let tools: Vec<Value> = serde_json::from_str(
            r#"[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]"#,
        )
        .unwrap();
        let single = build(&tools, false);
        for text in [
            "<|message_model|>get_weather<|content_invoke_tool_json|>",
            "\"args\"",
            "\"const\":\"get_weather\"",
            "\"city\"",
            "<|end_message|>",
        ] {
            assert!(single.contains(text), "missing {text} in {single}");
        }
        for text in ["<tool_call>", "\"regex\"", "\"type\":\"star\""] {
            assert!(!single.contains(text), "unexpected {text} in {single}");
        }
        assert!(build(&tools, true).contains("\"type\":\"star\""));
        assert!(is_native(
            "<|message_model|>tfprobe_fn<|content_invoke_tool_json|>{\"name\":\"tfprobe_fn\",\"args\":{}}<|end_message|>",
            "tfprobe_fn"
        ));
        assert!(!is_native(
            "<tool_call>{\"name\":\"tfprobe_fn\",\"arguments\":{}}</tool_call>",
            "tfprobe_fn"
        ));
    }
}
