//! Chat messages as the template sees them: leading instructions merged, text
//! parts joined, call arguments as objects.
//!
//! Port of `zig/src/server/messages.zig`. The roles, the merge of leading
//! system/developer text, the late-system role for later instructions, and the
//! placeholder user turn for templates that demand a query — all exactly as
//! upstream's `normalize_messages`, with its four tests mirrored.

use serde_json::{json, Map, Value};

const ROLES: [&str; 5] = ["system", "developer", "user", "assistant", "tool"];

fn is_role(role: Option<&Value>) -> bool {
    match role {
        Some(Value::String(r)) => ROLES.contains(&r.as_str()),
        _ => false,
    }
}

/// Media fields upstream refuses on a message or content part
/// (`fields.hasMedia`, fields.zig:364): the top-level keys only, not a
/// message's content array (media parts are handled in the part walk).
fn has_media(value: &Value) -> bool {
    let Some(object) = value.as_object() else { return false };
    const MEDIA: [&str; 8] = [
        "image", "images", "image_url", "input_image", "audio", "input_audio", "video",
        "video_url",
    ];
    MEDIA.iter().any(|k| {
        object
            .get(*k)
            .is_some_and(crate::pyrepr::truthy)
    })
}

/// The media a request may carry. Upstream: `messages.zig:34  pub const Media`.
#[derive(Clone, Copy, Debug)]
pub struct Media<'a> {
    pub images: bool,
    pub image_type: &'a str,
    pub max_images: u32,
}

impl Default for Media<'_> {
    fn default() -> Media<'static> {
        Media {
            images: false,
            image_type: "image_url",
            max_images: 50,
        }
    }
}

/// One image_url content part as the template and image path read it.
/// Upstream: `messages.zig:67  fn imagePart`.
fn image_part(part: &Value, kind: &str) -> Result<Value, String> {
    let Some(iu) = part.get("image_url") else {
        return Err("an image_url content part must contain image_url".into());
    };
    let (url, detail): (String, Option<Value>) = if let Some(u) = iu.as_str() {
        (u.to_string(), None)
    } else if let Some(o) = iu.as_object() {
        let Some(u) = o.get("url") else {
            return Err("image_url must contain a url string".into());
        };
        let Some(url) = u.as_str() else {
            return Err("image_url must contain a url string".into());
        };
        let detail = o.get("detail").cloned();
        if let Some(d) = &detail {
            let ok = d
                .as_str()
                .is_some_and(|s| matches!(s, "auto" | "low" | "high"));
            if !ok {
                return Err("image_url detail must be auto, low or high".into());
            }
        }
        (url.to_string(), detail)
    } else {
        return Err("image_url must be a url string or an object with one".into());
    };
    if url.is_empty() {
        return Err("image_url must contain a url string".into());
    }
    for k in ["audio", "input_audio", "video", "video_url"] {
        if crate::json::get(part, k).is_some_and(crate::pyrepr::truthy) {
            return Err("image_url parts cannot contain other media".into());
        }
    }
    let mut inner = Map::new();
    inner.insert("url".into(), Value::String(url));
    if let Some(d) = detail {
        inner.insert("detail".into(), d);
    }
    Ok(json!({"type": kind, "image_url": Value::Object(inner)}))
}

fn with_field(object: &Map<String, Value>, key: &str, value: Value) -> Value {
    let mut copy = object.clone();
    copy.insert(key.to_string(), value);
    Value::Object(copy)
}

/// A bare text part. Upstream: `textPart` (messages.zig:137) — shared by the
/// Anthropic and Responses translations.
pub fn text_part(text: &str) -> Value {
    json!({"type": "text", "text": text})
}

/// `normalize_messages`: leading system and developer text merged, later ones
/// as `late_system`; a template that needs a user query gains one user turn
/// after a trailing tool run. Upstream: `normalize` (messages.zig:25).
pub fn normalize(
    messages: Option<&Value>,
    late_system: &str,
    needs_user_after_tool: bool,
) -> Result<Vec<Value>, String> {
    normalize_with(
        messages,
        late_system,
        needs_user_after_tool,
        Media::default(),
    )
}

/// `normalizeWith`: `normalize`, keeping image parts (user and tool messages)
/// when `media.images` is set. Port of `zig/src/server/messages.zig:91`.
pub fn normalize_with(
    messages: Option<&Value>,
    late_system: &str,
    needs_user_after_tool: bool,
    media: Media<'_>,
) -> Result<Vec<Value>, String> {
    let Some(Value::Array(list)) = messages else {
        return Err("messages must be a non-empty list".into());
    };
    if list.is_empty() {
        return Err("messages must be a non-empty list".into());
    }
    let mut out: Vec<Value> = Vec::with_capacity(list.len());
    let mut instructions: Vec<Map<String, Value>> = Vec::new();
    for message in list {
        let Some(object) = message.as_object() else {
            return Err("each message must be an object".into());
        };
        let role = object.get("role");
        if !is_role(role) {
            return Err("message role must be system, developer, user, assistant or tool".into());
        }
        if has_media(message) {
            return Err(
                "this server accepts text only; image, audio and video inputs are unsupported"
                    .into(),
            );
        }
        let r = role.and_then(Value::as_str).unwrap_or("");
        let content = object.get("content");
        let mut item: Value = message.clone();
        match content {
            Some(Value::Array(parts)) => {
                let mut text = String::new();
                let mut kept: Vec<Value> = Vec::new();
                let mut has_image = false;
                let mut has_reference = false;
                let tool = r == "tool";
                for part in parts {
                    let kind = part
                        .as_object()
                        .and_then(|o| o.get("type"))
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    // a tool result loads a deferred tool by reference
                    // (messages.zig:147 tool_reference)
                    if tool && kind == "tool_reference" {
                        let Some(name) = part.get("name").and_then(Value::as_str) else {
                            return Err("a tool_reference part must name a tool".into());
                        };
                        if name.is_empty() {
                            return Err("a tool_reference part must name a tool".into());
                        }
                        kept.push(json!({"type": "tool_reference", "name": name}));
                        has_reference = true;
                        continue;
                    }
                    if media.images && (kind == "image_url" || kind == media.image_type) {
                        if r != "user" && r != "tool" {
                            return Err(
                                "image parts are accepted in user and tool messages only".into(),
                            );
                        }
                        let img = image_part(part, media.image_type)?;
                        // one image per named part, the same limit normalizes before prepare
                        if kept.iter().filter(|p| {
                            p.get("type").and_then(Value::as_str) == Some(media.image_type)
                        }).count() as u32 >= media.max_images
                        {
                            return Err(format!(
                                "a request may hold at most {} images",
                                media.max_images
                            ));
                        }
                        kept.push(img);
                        has_image = true;
                        continue;
                    }
                    if media.images && (kind == "file" || kind == "input_file") {
                        return Err(crate::pdf::OFF_MESSAGE.into());
                    }
                    let typed = kind == "text";
                    if !typed || has_media(part) {
                        return Err(if media.images {
                            "content parts must be text or image_url; audio and video inputs are unsupported".into()
                        } else {
                            "this server accepts text parts only; image, audio and video inputs are unsupported".into()
                        });
                    }
                    let Some(Value::String(t)) = part.get("text") else {
                        return Err("a text content part must contain a text string".into());
                    };
                    text.push_str(t);
                    if media.images || tool {
                        kept.push(json!({"type": "text", "text": t}));
                    }
                }
                item = if has_image || has_reference {
                    with_field(object, "content", Value::Array(kept))
                } else {
                    with_field(object, "content", Value::String(text))
                };
            }
            None => {
                item = with_field(object, "content", Value::String(String::new()));
            }
            Some(Value::Null) => {
                item = with_field(object, "content", Value::String(String::new()));
            }
            Some(Value::String(_)) => {}
            Some(_) => {
                return Err("message content must be text or an array of text parts".into());
            }
        }
        if r == "system" || r == "developer" {
            if out.is_empty() {
                instructions.push(item.as_object().unwrap().clone());
                continue;
            }
            if r != late_system {
                let object = item.as_object().unwrap().clone();
                item = with_field(&object, "role", Value::String(late_system.to_string()));
            }
        }
        out.push(item);
    }
    if !instructions.is_empty() {
        let mut joined = String::new();
        for (i, m) in instructions.iter().enumerate() {
            if i > 0 {
                joined.push_str("\n\n");
            }
            if let Some(Value::String(text)) = m.get("content") {
                joined.push_str(text);
            }
        }
        let mut first = instructions[0].clone();
        first.insert("role".into(), Value::String("system".into()));
        first.insert("content".into(), Value::String(joined));
        out.insert(0, Value::Object(first));
    }
    // A template that demands a user query gains a placeholder user turn after
    // its last tool run (messages.zig:73's rule).
    if needs_user_after_tool {
        let mut has_query = false;
        let mut last_tool: Option<usize> = None;
        for (i, m) in out.iter().enumerate() {
            let Some(Value::String(role)) = m.get("role") else { continue };
            if role == "user" {
                let text = match m.get("content") {
                    Some(Value::String(t)) => t.as_str(),
                    _ => "",
                };
                let trimmed = text.trim_matches(|c: char| " \t\n\r\u{b}\u{c}".contains(c));
                if !(trimmed.starts_with("<tool_response>") && trimmed.ends_with("</tool_response>")) {
                    has_query = true;
                }
            } else if role == "tool" {
                last_tool = Some(i);
            }
        }
        if !has_query {
            let at = last_tool.map_or(out.len(), |i: usize| i + 1);
            out.insert(
                at,
                json!({"role": "user", "content": "(tool results above)"}),
            );
        }
    }
    Ok(out)
}

/// `isTitleRequest` (messages.zig:305): a tool-less request whose first system
/// message says "title" and whose messages hold fewer than 4096 code points.
pub fn is_title_request(messages: &[Value], has_tools: bool) -> bool {
    if has_tools || messages.is_empty() {
        return false;
    }
    let first = &messages[0];
    let role = first.get("role").and_then(Value::as_str);
    if role != Some("system") {
        return false;
    }
    let mut size = 0usize;
    for m in messages {
        match m.get("content") {
            Some(Value::String(s)) => size += s.chars().count(),
            _ => size += 4096,
        }
    }
    if size >= 4096 {
        return false;
    }
    first
        .get("content")
        .and_then(Value::as_str)
        .is_some_and(|t| t.to_ascii_lowercase().contains("title"))
}


/// Flash Next's positional tool results: results follow the call order of the
/// assistant message before them (call IDs are not rendered in their place).
///
/// Upstream: `messages.zig:224  pub fn orderParallelResults`.
pub fn order_parallel_results(messages: &mut [Value]) {
    let mut i = 0usize;
    while i < messages.len() {
        let role = messages[i].get("role").and_then(Value::as_str);
        if role != Some("assistant") {
            i += 1;
            continue;
        }
        let calls: Vec<Value> = match messages[i].get("tool_calls").and_then(Value::as_array) {
            Some(calls) if calls.len() >= 2 => calls.clone(),
            _ => {
                i += 1;
                continue;
            }
        };
        let start = i + 1;
        let mut end = start;
        while end < messages.len()
            && messages[end].get("role").and_then(Value::as_str) == Some("tool")
        {
            end += 1;
        }
        if end - start == calls.len() {
            order_result_run(&calls, &mut messages[start..end]);
        }
        i = end.max(i + 1);
    }
}

fn order_result_run(calls: &[Value], results: &mut [Value]) {
    let mut positions: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
    for (index, call) in calls.iter().enumerate() {
        let Some(id) = call.get("id").and_then(Value::as_str) else {
            return;
        };
        if id.is_empty() || positions.contains_key(id) {
            return;
        }
        positions.insert(id, index);
    }
    let mut ordered = results.to_vec();
    for result in results.iter() {
        let Some(id) = result.get("tool_call_id").and_then(Value::as_str) else {
            return;
        };
        let Some(at) = positions.remove(id) else {
            return;
        };
        ordered[at] = result.clone();
    }
    results.clone_from_slice(&ordered);
}

/// `_normalize_tool_call_arguments`: call arguments as objects for templates;
/// bad ones under `_invalid_arguments`. Upstream: `toolArguments`
/// (messages.zig:100).
pub fn tool_arguments(messages: Vec<Value>) -> Vec<Value> {
    let mut out = Vec::with_capacity(messages.len());
    for message in messages {
        let mut slot = message.clone();
        let Some(calls) = message.get("tool_calls") else {
            out.push(slot);
            continue;
        };
        let Some(call_list) = calls.as_array() else {
            out.push(slot);
            continue;
        };
        if call_list.is_empty() {
            out.push(slot);
            continue;
        }
        let mut touched = false;
        let mut new_calls = Vec::with_capacity(call_list.len());
        for call in call_list {
            let mut dst = call.clone();
            let Some(function) = call.get("function") else {
                new_calls.push(dst);
                continue;
            };
            let Some(function_object) = function.as_object() else {
                new_calls.push(dst);
                continue;
            };
            if !function_object.contains_key("arguments") {
                new_calls.push(dst);
                continue;
            }
            let args = function_object.get("arguments").unwrap();
            if args.is_object() {
                new_calls.push(dst);
                continue;
            }
            let mut parsed: Option<Value> = Some(args.clone());
            if let Value::String(text) = args {
                parsed = serde_json::from_str(text).ok();
            }
            let parsed = match parsed {
                Some(v) if v.is_object() => v,
                _ => json!({"_invalid_arguments": args}),
            };
            let fn_copy = with_field(function_object, "arguments", parsed);
            let call_object = dst.as_object().unwrap().clone();
            dst = with_field(&call_object, "function", fn_copy);
            touched = true;
            new_calls.push(dst);
        }
        if touched {
            let message_object = message.as_object().unwrap().clone();
            slot = with_field(&message_object, "tool_calls", Value::Array(new_calls));
        }
        out.push(slot);
    }
    out
}

#[cfg(test)]
const TOOL_BLOCK_CONTENT: &str = "<tool_response>\ngot 42 rows\n</tool_response>";

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Mirrors messages.zig:160: a conversation with a user query stays
    /// byte-identical under the rule.
    #[test]
    fn a_conversation_with_a_query_stays_byte_identical() {
        let messages = json!([
            {"role": "user", "content": "run it"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "t1", "type": "function", "function": {"name": "f", "arguments": {}}}
            ]},
            {"role": "tool", "tool_call_id": "t1", "content": "42 rows"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "t2", "type": "function", "function": {"name": "g", "arguments": {}}}
            ]},
            {"role": "tool", "tool_call_id": "t2", "content": "ok"},
            {"role": "assistant", "content": "done"}
        ]);
        let out = normalize(Some(&messages), "system", true).unwrap();
        assert_eq!(
            serde_json::to_string(&Value::Array(out)).unwrap(),
            serde_json::to_string(&messages).unwrap()
        );
    }

    /// Mirrors messages.zig:172: a conversation with no user query gains one
    /// placeholder turn after its last tool run.
    #[test]
    fn a_conversation_without_a_query_gains_a_placeholder() {
        let messages = json!([
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "t1", "type": "function", "function": {"name": "f", "arguments": {}}}
            ]},
            {"role": "tool", "tool_call_id": "t1", "content": "42 rows"},
            {"role": "tool", "tool_call_id": "t2", "content": "ok"}
        ]);
        let out = normalize(Some(&messages), "system", true).unwrap();
        assert_eq!(out.len(), 4);
        assert_eq!(out[1]["role"], "tool");
        assert_eq!(out[1]["content"], "42 rows");
        assert_eq!(out[2]["role"], "tool");
        assert_eq!(out[2]["content"], "ok");
        assert_eq!(out[3]["role"], "user");
        assert_eq!(out[3]["content"], "(tool results above)");
    }

    /// Mirrors messages.zig:189: a user message whose content is wholly a tool
    /// block does not count as a query.
    #[test]
    fn a_wholly_tool_block_user_message_is_no_query() {
        let tool_block: String = TOOL_BLOCK_CONTENT.to_string();
        let messages = json!([
            {"role": "user", "content": tool_block},
            {"role": "assistant", "content": ""},
            {"role": "tool", "tool_call_id": "t1", "content": "done"}
        ]);
        let out = normalize(Some(&messages), "system", true).unwrap();
        assert_eq!(out.len(), 4);
        assert_eq!(out[3]["role"], "user");
        assert_eq!(out[3]["content"], "(tool results above)");
    }

    /// Mirrors messages.zig:210: a conversation keeps its shape when the
    /// template does not need the rule.
    #[test]
    fn the_rule_off_keeps_the_shape() {
        let messages = json!([
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "t1", "type": "function", "function": {"name": "f", "arguments": {}}}
            ]},
            {"role": "tool", "tool_call_id": "t1", "content": "42 rows"}
        ]);
        let out = normalize(Some(&messages), "system", false).unwrap();
        assert_eq!(out.len(), 2);
        assert_eq!(out[0]["role"], "assistant");
        assert_eq!(out[1]["role"], "tool");
    }

    /// Mirrors `toolArguments`' contract: string arguments parse into objects,
    /// bad ones wrap under `_invalid_arguments`.
    #[test]
    fn tool_arguments_become_objects() {
        let messages = json!([
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "t1", "type": "function", "function": {"name": "f", "arguments": "{\"x\": 1}"}},
                {"id": "t2", "type": "function", "function": {"name": "g", "arguments": "not json"}},
                {"id": "t3", "type": "function", "function": {"name": "h", "arguments": {"y": 2}}}
            ]}
        ]);
        let list: Vec<Value> = messages.as_array().unwrap().clone();
        let out = tool_arguments(list);
        let calls = out[0]["tool_calls"].as_array().unwrap();
        assert_eq!(calls[0]["function"]["arguments"], json!({"x": 1}));
        assert_eq!(
            calls[1]["function"]["arguments"],
            json!({"_invalid_arguments": "not json"})
        );
        assert_eq!(calls[2]["function"]["arguments"], json!({"y": 2}));
    }

    /// Upstream: `deferred_tools_test.zig:75  test "deferred tools: normalization keeps a tool result's references on both passes and refuses one elsewhere"`.
    #[test]
    fn deferred_tools_normalization_keeps_a_tool_results_references_on_both_passes_and_refuses_one_elsewhere() {
        let once_input = json!([
            {"role": "user", "content": "H"},
            {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "a"}, {"type": "tool_reference", "name": "off", "x": 1}]},
            {"role": "tool", "tool_call_id": "c2", "content": [{"type": "text", "text": "b"}, {"type": "text", "text": "c"}]}
        ]);
        let once = normalize(Some(&once_input), "system", false).unwrap();
        let want = json!([
            {"role": "user", "content": "H"},
            {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "a"}, {"type": "tool_reference", "name": "off"}]},
            {"role": "tool", "tool_call_id": "c2", "content": "bc"}
        ]);
        assert_eq!(Value::Array(once.clone()), want);
        let twice = normalize(Some(&Value::Array(once)), "system", false).unwrap();
        assert_eq!(Value::Array(twice), want);
        let nameless = json!([{"role": "tool", "tool_call_id": "c1", "content": [{"type": "tool_reference"}]}]);
        assert_eq!(
            normalize(Some(&nameless), "system", false).unwrap_err(),
            "a tool_reference part must name a tool"
        );
        let empty = json!([{"role": "tool", "tool_call_id": "c1", "content": [{"type": "tool_reference", "name": ""}]}]);
        assert_eq!(
            normalize(Some(&empty), "system", false).unwrap_err(),
            "a tool_reference part must name a tool"
        );
        // a reference outside a tool result is refused as an unsupported part
        let elsewhere = json!([{"role": "user", "content": [{"type": "tool_reference", "name": "off"}]}]);
        assert!(normalize(Some(&elsewhere), "system", false).is_err());
    }
}

