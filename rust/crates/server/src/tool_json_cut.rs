//! A JSON call max_tokens cut (`<tool_call>\n{"name": "f", "arguments": {...`,
//! Ripple's form): the call, cut.
//!
//! Port of `zig/src/server/tool_json_cut.zig` (213 lines, 2 tests).

use serde_json::{json, Map, Value};

const NAME_KEYS: [&str; 4] = ["name", "tool", "function", "call"];
const ARGUMENT_KEYS: [&str; 3] = ["arguments", "args", "parameters"];

/// A reply max_tokens cut inside a JSON call: the whole calls before it, then
/// it, cut; None when it ends in none.
///
/// Upstream: `tool_json_cut.zig:16  pub fn cutCalls`.
pub fn cut_calls(text: &str, tools: &[Value]) -> Option<Vec<Value>> {
    let start = crate::tool_parse::open_call(text)?;
    let cut = cut_call(&text[start + crate::tool_parse::OPENER.len()..], tools)?;
    let before = crate::tool_parse::parse_envelopes(&text[..start], tools, None)
        .calls
        .unwrap_or_default();
    let mut out = before;
    out.push(cut);
    Some(out)
}

/// The JSON string at `s[0]` (a quote): its end past the closing quote; None
/// when the cut came first.
fn string_end(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut i = 1usize;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' => i += 2,
            b'"' => return Some(i + 1),
            _ => i += 1,
        }
    }
    None
}

/// The end of the JSON value `s` begins with when it is whole (balanced
/// brackets outside strings); None if cut.
fn value_end(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut depth: usize = 0;
    let mut i: usize = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'"' => {
                i += string_end(&s[i..])?;
                if depth == 0 {
                    return Some(i);
                }
                continue;
            }
            b'{' | b'[' => depth += 1,
            b'}' | b']' => {
                if depth == 0 {
                    return Some(i);
                }
                depth -= 1;
                if depth == 0 {
                    return Some(i + 1);
                }
            }
            c if depth == 0 && (c == b',' || c.is_ascii_whitespace()) => return Some(i),
            _ => {}
        }
        i += 1;
    }
    None
}

/// A member of a written object: its key, its value as far as written, and
/// whether the cut came inside the value.
struct Member<'a> {
    key: String,
    value: &'a str,
    cut: bool,
}

/// The members the object text `body` (from its `{`) writes before the cut,
/// in order.
fn members(body: &str) -> Vec<Member<'_>> {
    let mut out = Vec::new();
    let bytes = body.as_bytes();
    let mut i = skip(body, 1);
    while i < bytes.len() && bytes[i] == b'"' {
        let Some(key_end_rel) = string_end(&body[i..]) else {
            break;
        };
        let key_end = i + key_end_rel;
        let key = match serde_json::from_str::<Value>(&body[i..key_end]) {
            Ok(Value::String(s)) => s,
            _ => break,
        };
        i = skip(body, key_end);
        if i >= bytes.len() || bytes[i] != b':' {
            break;
        }
        i = skip(body, i + 1);
        if i >= bytes.len() {
            break;
        }
        let Some(end) = value_end(&body[i..]) else {
            out.push(Member {
                key,
                value: &body[i..],
                cut: true,
            });
            break;
        };
        out.push(Member {
            key,
            value: &body[i..i + end],
            cut: false,
        });
        i = skip(body, i + end);
        if i >= bytes.len() || bytes[i] != b',' {
            break;
        }
        i = skip(body, i + 1);
    }
    out
}

fn skip(s: &str, from: usize) -> usize {
    let bytes = s.as_bytes();
    let mut i = from;
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    i
}

fn find<'a>(ms: &'a [Member<'a>], key: &str) -> Option<&'a Member<'a>> {
    ms.iter().find(|m| m.key == key)
}

/// The call the whole payload `doc` makes in a closed envelope; None if none.
fn closed(doc: &str, tools: &[Value]) -> Option<Value> {
    let text = format!("{}{doc}{}", crate::tool_parse::OPENER, crate::tool_parse::CLOSER);
    crate::tool_parse::parse(&text, tools, None)
        .calls?
        .into_iter()
        .next()
}

/// The offered tool's spelling of `name`, as tool_parse matches it; None if
/// none.
fn offered(name: &str, tools: &[Value]) -> Option<String> {
    for tool in tools {
        let spelled = crate::tool_specs::tool_name(tool);
        if !spelled.is_empty() && spelled.eq_ignore_ascii_case(name) {
            return Some(spelled);
        }
    }
    None
}

/// The call an open envelope's `written` payload begins, keyed as a closed
/// one; None unless it names a tool.
fn cut_call(written: &str, tools: &[Value]) -> Option<Value> {
    let body = crate::reply_text::py_lstrip(written);
    if body.is_empty() || !body.starts_with('{') {
        return None;
    }
    if let Some(end) = value_end(body) {
        return closed(&body[..end], tools);
    }
    let top = members(body);
    let nested = find(&top, "function");
    let inner = nested.is_some_and(|n| n.value.starts_with('{'));
    let holder: Vec<Member<'_>> = if inner {
        members(nested.expect("nested").value)
    } else {
        members(body)
    };
    let keys: &[&str] = if inner { &NAME_KEYS[..3] } else { &NAME_KEYS };
    let mut quoted: Option<&str> = None;
    for k in keys {
        let Some(m) = find(&holder, k) else { continue };
        if m.cut {
            return None; // the name is whole once its closing quote came
        }
        if m.value.starts_with('"') && m.value.len() > 2 {
            quoted = Some(m.value);
            break;
        }
    }
    let quoted = quoted?;
    let args = ARGUMENT_KEYS
        .iter()
        .find_map(|k| find(&holder, k))?;
    if !args.cut {
        let doc = format!(
            "{{\"name\":{quoted},\"arguments\":{}}}",
            args.value
        );
        return closed(&doc, tools);
    }
    let name = match serde_json::from_str::<Value>(quoted) {
        Ok(Value::String(s)) => offered(&s, tools)?,
        _ => return None,
    };
    let written_args = if args.value.starts_with('"') {
        cut_string(args.value)
    } else {
        args.value.to_string()
    };
    let mut function = Map::new();
    function.insert("name".into(), json!(name));
    function.insert("arguments".into(), json!(written_args));
    let mut call = Map::new();
    call.insert("id".into(), json!(crate::ids::make("call_", 24)));
    call.insert("type".into(), json!("function"));
    call.insert("function".into(), Value::Object(function));
    Some(Value::Object(call))
}

/// A cut JSON string's text as far as written; an escape the cut split is
/// dropped.
fn cut_string(s: &str) -> String {
    let mut end = s.len();
    while end > 1 && end + 6 > s.len() {
        let candidate = format!("{}\"", &s[..end]);
        if let Ok(Value::String(v)) = serde_json::from_str::<Value>(&candidate) {
            return v;
        }
        end -= 1;
    }
    String::new()
}

#[cfg(test)]
mod tests {
    use super::*;

    const WEATHER: &str = "[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"parameters\":{}}}]";

    fn tools() -> Vec<Value> {
        serde_json::from_str(WEATHER).unwrap()
    }

    fn cut_arguments(payload: &str) -> Option<String> {
        let tools = tools();
        let text = format!("<tool_call>\n{payload}");
        let calls = cut_calls(&text, &tools)?;
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["function"]["name"], json!("get_weather"));
        Some(calls[0]["function"]["arguments"].as_str().unwrap().to_string())
    }

    fn expect_arguments(want: &str, payload: &str) {
        assert_eq!(cut_arguments(payload).as_deref(), Some(want));
    }

    /// Upstream: `tool_json_cut.zig:167  test "a JSON call cut inside its arguments is the call, cut; one cut before its name is whole stays text"`.
    #[test]
    fn a_json_call_cut_inside_its_arguments_is_the_call_cut_and_one_cut_before_its_name_is_whole_stays_text() {
        let tools = tools();
        let head = " thinking\nok\n</think>\n\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": ";
        let mid = cut_calls(&format!("{head}{{\"city\": \"Syd"), &tools).unwrap();
        assert_eq!(mid.len(), 1);
        let f = &mid[0]["function"];
        assert_eq!(f["name"], json!("get_weather"));
        assert_eq!(f["arguments"], json!("{\"city\": \"Syd"));
        let whole = cut_calls(&format!("{head}{{\"city\": \"Sydney\"}}\n</"), &tools).unwrap();
        assert_eq!(
            whole[0]["function"]["arguments"],
            json!("{\"city\":\"Sydney\"}")
        );
        assert!(cut_calls("<tool_call>\n{\"na", &tools).is_none());
        assert!(cut_calls(
            "<tool_call>\n{\"name\": \"other\", \"arguments\": {",
            &tools
        )
        .is_none());
        assert!(cut_calls(
            "<tool_call>\n{\"name\": \"get_weather\"}\n</tool_call>",
            &tools
        )
        .is_none());
    }

    /// Upstream: `tool_json_cut.zig:188  test "a cut JSON call reads the keys a closed one does, and whole arguments spell as the closed call's"`.
    #[test]
    fn a_cut_json_call_reads_the_keys_a_closed_one_does_and_whole_arguments_spell_as_the_closed_calls() {
        let city = "{\"city\":\"Sydney\"}";
        let named = "{\"name\": \"get_weather\", ";
        expect_arguments(city, &format!("{named}\"arguments\": {{\"city\": \"Sydney\"}}"));
        expect_arguments(
            city,
            "{\"arguments\": {\"city\": \"Sydney\"}, \"name\": \"get_weather\"",
        );
        expect_arguments(
            "{\"city\": \"Sy",
            &format!("{named}\"parameters\": {{\"city\": \"Sy"),
        );
        expect_arguments(
            "{\"city\": \"Sy",
            "{\"tool\": \"get_weather\", \"args\": {\"city\": \"Sy",
        );
        let nested = format!("{{\"type\": \"function\", \"function\": {named}\"arguments\": ");
        expect_arguments(
            "{\"city\": \"Sy",
            &format!("{nested}\"{{\\\"city\\\": \\\"Sy"),
        );
        expect_arguments(
            "{\"city\": \"Sy",
            &format!("{nested}\"{{\\\"city\\\": \\\"Sy\\"),
        );
        expect_arguments(city, &format!("{nested}{{\"city\": \"Sydney\"}}"));
        assert!(cut_arguments(
            "{\"arguments\": {\"name\": \"get_weather\", \"city\": \"Sy"
        )
        .is_none());
        assert!(cut_arguments(&format!("{named}\"argu")).is_none());
    }
}
