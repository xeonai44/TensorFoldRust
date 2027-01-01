//! Native XTML rendering, adapted from Moonshot AI's K3.1 release encoding_k3.py at revision 6d0a0202.
//!
//! Port of `zig/src/server/kimi_prompt.zig` (207 lines) over
//! [`crate::kimi_values`]. The allocator is implicit in owned `String`s;
//! `render` returns the same segment list (`text`, `allow_special`, `request`)
//! the release goldens pin. Host-only and not yet wired to the server's
//! concrete `state::Text` (Kimi native rendering remains a documented gap in
//! `hf_text.rs`).

// Copyright (c) 2026 Moonshot AI; release license: LICENSES/Kimi-K3.1-Pro.txt.
use serde_json::Value;

use crate::json;
use crate::kimi_values::{self as values, KimiError};

/// One rendered piece of native XTML (`Segment` kimi_prompt.zig:10).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Segment {
    pub text: String,
    pub allow_special: bool,
    pub request: bool,
}

/// Render options (`Options` kimi_prompt.zig:11).
#[derive(Clone, Copy, Debug)]
pub struct Options<'a> {
    pub thinking: bool,
    pub add_generation_prompt: bool,
    pub thinking_effort: Option<&'a str>,
    pub tools: Option<&'a Value>,
    pub tool_choice: Option<&'a Value>,
    pub response_format: Option<&'a Value>,
    pub response_schema: Option<&'a Value>,
}

impl Default for Options<'_> {
    fn default() -> Self {
        Options {
            thinking: true,
            add_generation_prompt: true,
            thinking_effort: None,
            tools: None,
            tool_choice: None,
            response_format: None,
            response_schema: None,
        }
    }
}

/// The thinking efforts the release encoder accepts (`efforts` kimi_prompt.zig:19).
pub const EFFORTS: [&str; 4] = ["low", "medium", "high", "max"];

#[derive(Clone, Debug)]
struct Attr<'a> {
    key: &'a str,
    value: String,
    request: bool,
}

impl<'a> Attr<'a> {
    fn plain(key: &'a str, value: String) -> Attr<'a> {
        Attr {
            key,
            value,
            request: false,
        }
    }
    fn request(key: &'a str, value: String) -> Attr<'a> {
        Attr {
            key,
            value,
            request: true,
        }
    }
}

struct Builder {
    list: Vec<Segment>,
}

impl Builder {
    fn add(&mut self, text: impl Into<String>, allow_special: bool, request: bool) {
        let text = text.into();
        if !text.is_empty() {
            self.list.push(Segment {
                text,
                allow_special,
                request,
            });
        }
    }
    fn plain(&mut self, text: impl Into<String>) {
        self.add(text, false, false);
    }
    fn data(&mut self, text: impl Into<String>) {
        self.add(text, false, true);
    }
    fn control(&mut self, text: &str) {
        self.add(text, true, false);
    }
    fn open(&mut self, tag: &str, attrs: &[Attr<'_>]) {
        self.control("<|open|>");
        self.plain(tag);
        for attr in attrs {
            self.plain(format!(" {}", attr.key));
            self.plain("=\"");
            let amp = attr.value.replace('&', "&amp;");
            let escaped = amp.replace('"', "&quot;");
            self.add(escaped, false, attr.request);
            self.plain("\"");
        }
        self.control("<|sep|>");
    }
    fn close(&mut self, tag: &str) {
        self.control("<|close|>");
        self.plain(tag);
        self.control("<|sep|>");
    }
    fn end(&mut self) {
        self.control("<|end_of_msg|>");
    }
    fn content(&mut self, v: &Value) -> Result<(), KimiError> {
        match v {
            Value::String(s) => {
                self.data(s.clone());
                Ok(())
            }
            Value::Null => Ok(()),
            Value::Array(parts) => {
                for part in parts {
                    if values::field_is(part, "type", "image")
                        || values::field_is(part, "type", "image_url")
                    {
                        return Err(KimiError::KimiVisionUnsupported);
                    }
                    let text = json::get(part, "text")
                        .and_then(Value::as_str)
                        .ok_or(KimiError::BadKimiContent)?;
                    self.data(text);
                }
                Ok(())
            }
            _ => Err(KimiError::BadKimiContent),
        }
    }
    fn internal(&mut self, kind: &str, body: &str, request: bool) -> Result<(), KimiError> {
        self.open(
            "message",
            &[
                Attr::plain("role", "system".into()),
                Attr::plain("type", kind.into()),
            ],
        );
        self.add(
            body.trim_matches([' ', '\t', '\r', '\n']).to_string(),
            false,
            request,
        );
        self.close("message");
        self.end();
        Ok(())
    }
    fn tools(&mut self, tools: &Value, dynamic: bool) -> Result<(), KimiError> {
        let encoded = values::stringify(&values::sorted(tools), true);
        let prefix = if dynamic {
            "## New Tools Available\nThe system dynamically extends the toolset via lazy-loading.\n\
             You have access to all existing and extended tools.\n\
             Here are the specs for the extended tools.\n\n```json\n"
        } else {
            "# Tools\nHere are the available tools, described in JSONSchema.\n\n```json\n"
        };
        let body = format!("{prefix}{encoded}\n```");
        self.internal("tool-declare", &body, true)
    }
    fn assistant(&mut self, message: &Value, thinking: bool) -> Result<(), KimiError> {
        if thinking {
            self.open("think", &[]);
            if let Some(reason) = json::first_truthy(message, &["reasoning_content", "reasoning"]) {
                self.data(values::text(reason));
            }
            self.close("think");
        }
        self.open("response", &[]);
        self.content(json::get(message, "content").unwrap_or(&Value::Null))?;
        self.close("response");
        let Some(calls) = json::get(message, "tool_calls") else {
            return Ok(());
        };
        if !json::truthy(calls) {
            return Ok(());
        }
        let Value::Array(calls) = calls else {
            return Err(KimiError::BadKimiCalls);
        };
        self.open("tools", &[]);
        for (index, call) in calls.iter().enumerate() {
            let function = json::get(call, "function").unwrap_or(call);
            let name = json::get(function, "name")
                .and_then(Value::as_str)
                .ok_or(KimiError::BadKimiCalls)?;
            self.open(
                "call",
                &[
                    Attr::request("tool", name.to_string()),
                    Attr::plain("index", (index + 1).to_string()),
                ],
            );
            let null = Value::Null;
            let args = values::arguments(json::get(function, "arguments").unwrap_or(&null))?;
            if let Some(raw) = args.raw {
                self.open("json", &[Attr::plain("type", "object".into())]);
                self.data(raw);
                self.close("json");
            } else {
                for arg in args.items {
                    self.open(
                        "argument",
                        &[
                            Attr::request("key", arg.key),
                            Attr::plain("type", arg.kind.to_string()),
                        ],
                    );
                    self.data(arg.text);
                    self.close("argument");
                }
            }
            self.close("call");
        }
        self.close("tools");
        Ok(())
    }
}

fn eq(v: Option<&Value>, s: &str) -> bool {
    matches!(v, Some(Value::String(text)) if text == s)
}

/// Renders `messages` as native XTML segments (`render` kimi_prompt.zig:154).
pub fn render(messages: &Value, o: Options<'_>) -> Result<Vec<Segment>, KimiError> {
    let Value::Array(messages) = messages else {
        return Err(KimiError::BadKimiMessages);
    };
    let ordered = values::order_results(messages);
    let mut b = Builder { list: Vec::new() };
    let null = Value::Null;
    let tools = o.tools.unwrap_or(&null);
    if json::truthy(tools) {
        b.tools(tools, false)?;
    }
    if o.thinking {
        if let Some(effort) = o.thinking_effort {
            if !EFFORTS.contains(&effort) {
                return Err(KimiError::BadKimiEffort);
            }
            let body = format!(
                "`thinking_effort` guides on how much to think in your thinking channel (not including the response channel), \
                 supported values include `low`, `medium`, `high`, and `max`.\nNow the system is invoked with `thinking_effort={effort}`."
            );
            b.internal("thinking-effort", &body, false)?;
        }
    }
    let mut calls: &[Value] = &[];
    let mut tool_index: usize = 0;
    for message in &ordered {
        let role = json::get(message, "role")
            .and_then(Value::as_str)
            .ok_or(KimiError::BadKimiMessages)?;
        if role == "system" && json::truthy_field(message, "tools") {
            let tools = json::get(message, "tools").expect("truthy tools field");
            b.tools(tools, true)?;
            continue;
        }
        let mut attrs: Vec<Attr<'_>> = Vec::new();
        attrs.push(Attr::plain("role", role.to_string()));
        if role == "tool" {
            tool_index += 1;
            let tool = match json::get(message, "tool")
                .and_then(Value::as_str)
                .or_else(|| json::get(message, "name").and_then(Value::as_str))
            {
                Some(tool) => tool.to_string(),
                None => {
                    if tool_index > calls.len() {
                        return Err(KimiError::MissingKimiToolName);
                    }
                    let call = &calls[tool_index - 1];
                    let function = json::get(call, "function").unwrap_or(call);
                    json::get(function, "name")
                        .and_then(Value::as_str)
                        .ok_or(KimiError::MissingKimiToolName)?
                        .to_string()
                }
            };
            attrs.push(Attr::request("tool", tool));
            attrs.push(Attr::plain("index", tool_index.to_string()));
        } else {
            let known = matches!(role, "system" | "user" | "assistant");
            if !known {
                return Err(KimiError::BadKimiRole);
            }
            if let Some(name) = json::first_truthy(message, &["name"]) {
                let Value::String(name) = name else {
                    return Err(KimiError::BadKimiName);
                };
                attrs.push(Attr::request("name", name.clone()));
            }
        }
        b.open("message", &attrs);
        if role == "assistant" {
            let cs = json::get(message, "tool_calls").unwrap_or(&null);
            calls = match cs {
                Value::Array(items) => items,
                _ => &[],
            };
            tool_index = 0;
            b.assistant(message, o.thinking)?;
        } else {
            b.content(json::get(message, "content").unwrap_or(&null))?;
        }
        b.close("message");
        b.end();
    }
    if eq(o.tool_choice, "required") {
        b.internal(
            "tool-choice",
            "The system is invoked with `tool_choice=required`.\nYou MUST call tools in the next message.",
            false,
        )?;
    } else if eq(o.tool_choice, "none") {
        b.internal(
            "tool-choice",
            "The system is invoked with `tool_choice=none`.\nYou MUST NOT call any tools in the next message.",
            false,
        )?;
    }
    let response_format = o.response_format.unwrap_or(&null);
    let format = json::get(response_format, "type")
        .and_then(Value::as_str)
        .or_else(|| response_format.as_str())
        .unwrap_or("");
    if format == "json_object" {
        b.internal(
            "response-format",
            "The system is invoked with `response_format=json_object`.\n\
             Your response must be raw JSON data without markdown code blocks (```json) or any additional formatting.",
            false,
        )?;
    } else if format == "json_schema" {
        let js = json::get(response_format, "json_schema").unwrap_or(&null);
        let schema = match o.response_schema {
            Some(v) if !v.is_null() => v,
            _ => json::get(js, "schema")
                .or_else(|| json::get(js, "json_schema"))
                .unwrap_or(js),
        };
        let encoded = values::stringify(&values::sorted(schema), true);
        let body = format!(
            "The system is invoked with `response_format=json_schema`.\n\
             Your response must be raw JSON data without markdown code blocks (```json) or any additional formatting.\n\
             The JSON data must match the following schema:\n```json\n{encoded}\n```"
        );
        b.internal("response-format", &body, true)?;
    }
    if o.add_generation_prompt {
        b.open("message", &[Attr::plain("role", "assistant".into())]);
        b.open(if o.thinking { "think" } else { "response" }, &[]);
    }
    Ok(b.list)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn golden() -> Value {
        serde_json::from_str(include_str!("../fixtures/kimi/golden.json")).unwrap()
    }

    /// Upstream: `kimi_prompt_test.zig:6` "Kimi native prompts equal all fifteen
    /// release goldens segment by segment".
    #[test]
    fn kimi_native_prompts_equal_all_fifteen_release_goldens_segment_by_segment() {
        let fixture = golden();
        let cases = fixture.get("cases").unwrap().as_array().unwrap();
        assert_eq!(cases.len(), 15);
        for c in cases {
            let kw = c.get("kwargs").unwrap();
            let out = render(
                c.get("messages").unwrap(),
                Options {
                    thinking: kw.get("thinking").and_then(Value::as_bool).unwrap_or(true),
                    add_generation_prompt: kw
                        .get("add_generation_prompt")
                        .and_then(Value::as_bool)
                        .unwrap_or(true),
                    thinking_effort: kw.get("thinking_effort").and_then(Value::as_str),
                    tools: kw.get("tools"),
                    tool_choice: kw.get("tool_choice"),
                    response_format: kw.get("response_format"),
                    response_schema: None,
                },
            )
            .unwrap();
            let expected = c.get("segments").unwrap().as_array().unwrap();
            assert_eq!(expected.len(), out.len());
            let mut joined = String::new();
            for (want, got) in expected.iter().zip(out.iter()) {
                assert_eq!(want["text"].as_str().unwrap(), got.text);
                assert_eq!(want["allow_special"].as_bool().unwrap(), got.allow_special);
                assert!(!got.request || !got.allow_special);
                joined.push_str(&got.text);
            }
            assert_eq!(c["joined"].as_str().unwrap(), joined);
        }
    }

    /// Upstream: `kimi_prompt_test.zig:36` "Kimi malformed content and
    /// unsupported thinking effort are named refusals".
    #[test]
    fn kimi_malformed_content_and_unsupported_thinking_effort_are_named_refusals() {
        let messages = json!([{"role": "user", "content": "x"}]);
        assert_eq!(
            render(
                &messages,
                Options {
                    thinking_effort: Some("xhigh"),
                    ..Options::default()
                }
            ),
            Err(KimiError::BadKimiEffort)
        );
        let vision =
            json!([{"role": "user", "content": [{"type": "image_url", "image_url": "unused"}]}]);
        assert_eq!(
            render(&vision, Options::default()),
            Err(KimiError::KimiVisionUnsupported)
        );
        let role = json!([{"role": "unknown", "content": "x"}]);
        assert_eq!(
            render(&role, Options::default()),
            Err(KimiError::BadKimiRole)
        );
    }
}
