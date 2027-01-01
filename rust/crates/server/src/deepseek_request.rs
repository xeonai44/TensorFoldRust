//! The native DeepSeek Chat Completions input shapes; other renderers keep
//! their own contract.
//!
//! Port of `zig/src/server/deepseek_request.zig` (51 lines): the pure host
//! validation `openai.plan` runs before `tool_specs.active` for a native
//! DeepSeek renderer (`openai.zig:139`) and `messages.normalizeWith` runs on
//! every message (`messages.zig:100`). The renderer and HTTP layers are not
//! part of this module; it owns the refusal wording and ordering only.

use crate::errors::Refused;
use serde_json::Value;

/// Upstream: `string` (deepseek_request.zig:6).
fn is_string(v: Option<&Value>) -> bool {
    matches!(v, Some(Value::String(_)))
}

/// Upstream: `name` (deepseek_request.zig:10): 1–64 ASCII alphanumeric,
/// underscore or hyphen bytes.
fn is_name(v: Option<&Value>) -> bool {
    let Some(Value::String(s)) = v else {
        return false;
    };
    if s.is_empty() || s.len() > 64 {
        return false;
    }
    s.bytes()
        .all(|c| c.is_ascii_alphanumeric() || c == b'_' || c == b'-')
}

/// One native DeepSeek message's shape.
///
/// Upstream: `message` (deepseek_request.zig:16). A non-object reads as no
/// fields, as upstream's `Value.get` does; `tool_calls` null is absent
/// (upstream `field`). Each refusal is the request kind (`cx.refuse`).
pub fn message(m: &Value) -> Result<(), Refused> {
    if m.get("role").and_then(Value::as_str) == Some("user") {
        let content = m.get("content");
        if content.is_none_or(Value::is_null) {
            return Err(Refused::request(
                "a native DeepSeek user message must contain text or text parts",
            ));
        }
    }
    if let Some(calls) = m.get("tool_calls").filter(|v| !v.is_null()) {
        let Some(list) = calls.as_array() else {
            return Err(Refused::request("tool_calls must be a list"));
        };
        for call in list {
            if !call.is_object() || !is_string(call.get("id")) {
                return Err(Refused::request("a tool call must contain an id string"));
            }
            let kind = call.get("type");
            if kind.and_then(Value::as_str) != Some("function") {
                return Err(Refused::request("a tool call type must be function"));
            }
            let f = call.get("function");
            if !matches!(f, Some(Value::Object(_)))
                || !is_name(f.and_then(|v| v.get("name")))
                || !is_string(f.and_then(|v| v.get("arguments")))
            {
                return Err(Refused::request(
                    "a tool call function must contain name and arguments strings",
                ));
            }
        }
    }
    if m.get("role").and_then(Value::as_str) == Some("tool") && !is_string(m.get("tool_call_id"))
    {
        return Err(Refused::request(
            "a tool message must contain a tool_call_id string",
        ));
    }
    Ok(())
}

/// Upstream: `tools` (deepseek_request.zig:36). Absent or null offers none.
fn tools(value: Option<&Value>) -> Result<(), Refused> {
    let Some(list) = value else { return Ok(()) };
    if list.is_null() {
        return Ok(());
    }
    let Some(items) = list.as_array() else {
        return Err(Refused::request("tools must be a list"));
    };
    for tool in items {
        let kind = tool.get("type");
        let f = tool.get("function");
        if kind.and_then(Value::as_str) != Some("function")
            || !matches!(f, Some(Value::Object(_)))
            || !is_name(f.and_then(|v| v.get("name")))
        {
            return Err(Refused::request(
                "tools must contain function objects with a 1-64 character alphanumeric, underscore or hyphen name",
            ));
        }
    }
    Ok(())
}

/// The offered tools after the native shape check, with `tool_choice`'s
/// filtering (`tool_specs.active`).
///
/// Upstream: `active` (deepseek_request.zig:48). The `tool_specs` refusals
/// are the other kind (`cx.other` / `fail(.other, ...)`), mapped here to
/// [`Refused::other`] as the existing `chat.rs` call site does.
pub fn active(
    value: Option<&Value>,
    choice: Option<&Value>,
) -> Result<Vec<Value>, Refused> {
    tools(value)?;
    crate::tool_specs::active(value, choice).map_err(Refused::other)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::errors::Kind;
    use serde_json::json;

    /// Upstream has no inline test for `deepseek_request.zig`; its wording is
    /// exercised through `deepseek_chat_test.zig`/`deepseek_fixture_test.zig`
    /// over a live server. These port-added walks pin every refusal branch and
    /// its request/other kind on the host seam.
    #[test]
    fn message_shape_refuses_each_native_deepseek_break() {
        // absent or null content on a user message
        assert_eq!(
            message(&json!({"role": "user"})).unwrap_err(),
            Refused::request("a native DeepSeek user message must contain text or text parts")
        );
        assert_eq!(
            message(&json!({"role": "user", "content": null})).unwrap_err().message,
            "a native DeepSeek user message must contain text or text parts"
        );
        for ok in [
            json!({"role": "user", "content": "hi"}),
            json!({"role": "user", "content": [{"type": "text", "text": "hi"}]}),
            json!({"role": "assistant", "content": null}),
            json!({"role": "system"}),
            json!({"role": "latest_reminder"}),
            json!("not an object"),
        ] {
            assert!(message(&ok).is_ok(), "for {ok}");
        }
        // tool_calls: null is absent; a non-list refuses
        assert!(message(&json!({"role": "assistant", "tool_calls": null})).is_ok());
        assert_eq!(
            message(&json!({"role": "assistant", "tool_calls": {"id": "c"}})).unwrap_err().message,
            "tool_calls must be a list"
        );
        let bad_calls = [
            (json!([1]), "a tool call must contain an id string"),
            (json!([{"type": "function"}]), "a tool call must contain an id string"),
            (json!([{"id": 7}]), "a tool call must contain an id string"),
            (json!([{"id": "c"}]), "a tool call type must be function"),
            (
                json!([{"id": "c", "type": "other"}]),
                "a tool call type must be function",
            ),
            (
                json!([{"id": "c", "type": "function"}]),
                "a tool call function must contain name and arguments strings",
            ),
            (
                json!([{"id": "c", "type": "function", "function": "f"}]),
                "a tool call function must contain name and arguments strings",
            ),
            (
                json!([{"id": "c", "type": "function", "function": {"name": "bad name", "arguments": "{}"}}]),
                "a tool call function must contain name and arguments strings",
            ),
            (
                json!([{"id": "c", "type": "function", "function": {"name": "f", "arguments": 1}}]),
                "a tool call function must contain name and arguments strings",
            ),
        ];
        for (calls, want) in bad_calls {
            let got = message(&json!({"role": "assistant", "tool_calls": calls})).unwrap_err();
            assert_eq!(got.message, want, "for {calls}");
            assert_eq!(got.kind, Kind::Request);
        }
        // names: 1..=64 ASCII alphanumeric, underscore or hyphen bytes
        assert!(message(&json!({
            "role": "assistant",
            "tool_calls": [{"id": "c", "type": "function",
                            "function": {"name": "get_weather-2", "arguments": "{}"}}]
        }))
        .is_ok());
        let long = "a".repeat(65);
        for name in ["", long.as_str(), "a.b", "a b", "é"] {
            assert!(
                message(&json!({
                    "role": "assistant",
                    "tool_calls": [{"id": "c", "type": "function",
                                    "function": {"name": name, "arguments": "{}"}}]
                }))
                .is_err(),
                "name {name:?} must refuse"
            );
        }
        // tool messages need a string tool_call_id
        assert!(message(&json!({"role": "tool", "tool_call_id": "c"})).is_ok());
        for bad in [json!({"role": "tool"}), json!({"role": "tool", "tool_call_id": 1})] {
            let got = message(&bad).unwrap_err();
            assert_eq!(got.message, "a tool message must contain a tool_call_id string");
            assert_eq!(got.kind, Kind::Request);
        }
    }

    #[test]
    fn tools_and_active_filter_after_the_native_shape_check() {
        let want =
            "tools must contain function objects with a 1-64 character alphanumeric, underscore or hyphen name";
        assert!(active(None, None).unwrap().is_empty());
        assert!(active(Some(&json!(null)), None).unwrap().is_empty());
        assert_eq!(active(Some(&json!({})), None).unwrap_err().message, "tools must be a list");
        let long = "a".repeat(65);
        for bad in [
            json!([1]),
            json!([{"type": "function"}]),
            json!([{"type": "other", "function": {"name": "f"}}]),
            json!([{"type": "function", "function": "f"}]),
            json!([{"type": "function", "function": {"name": ""}}]),
            json!([{"type": "function", "function": {"name": long}}]),
            json!([{"type": "function", "function": {"name": "a.b"}}]),
        ] {
            let got = active(Some(&bad), None).unwrap_err();
            assert_eq!(got.message, want, "for {bad}");
            assert_eq!(got.kind, Kind::Request);
        }
        let tools = json!([
            {"type": "function", "function": {"name": "a"}},
            {"type": "function", "function": {"name": "b"}},
        ]);
        assert_eq!(active(Some(&tools), None).unwrap().len(), 2);
        assert!(active(Some(&tools), Some(&json!("none"))).unwrap().is_empty());
        let named = active(
            Some(&tools),
            Some(&json!({"type": "function", "function": {"name": "b"}})),
        )
        .unwrap();
        assert_eq!(named.len(), 1);
        assert_eq!(named[0]["function"]["name"], "b");
        // tool_specs' own refusals keep their wording and are the other kind
        let missing = active(Some(&json!([])), Some(&json!("required"))).unwrap_err();
        assert_eq!(
            missing.message,
            "tool_choice requires a tool call, but the request offers no tools"
        );
        assert_eq!(missing.kind, Kind::Other);
        let unknown = active(
            Some(&tools),
            Some(&json!({"type": "function", "function": {"name": "zzz"}})),
        )
        .unwrap_err();
        assert_eq!(unknown.message, "tool_choice requested unknown tool 'zzz'");
        assert_eq!(unknown.kind, Kind::Other);
        let no_name = active(
            Some(&tools),
            Some(&json!({"type": "function", "function": {}})),
        )
        .unwrap_err();
        assert_eq!(no_name.message, "tool_choice function must include a name");
        assert_eq!(no_name.kind, Kind::Other);
    }
}
