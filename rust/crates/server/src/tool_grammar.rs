//! Tool calls as a grammar in the template's markup: required or named calls,
//! or auto replies offering strict tools.
//!
//! Port of the pure builder half of `zig/src/server/tool_grammar.zig` (352
//! lines): the probe style table, the required (`build`) and optional
//! (`optional`) structural-tag builders, the schema helpers, the strict-tool
//! policy (`auto_wanted` / `auto_all_env`) and the shared node builders that
//! `structural_tag` also uses. The server-side `structure` /
//! `optionalStructure` compilation entry points need a grammar compiler and
//! probe render through `Server`; the pure tag JSON they would hand the
//! compiler is built here.

use serde_json::{json, Map, Value};

pub use crate::tool_grammar_inkling as inkling;

/// The probe function and parameter name the template render uses.
pub const PROBE: &str = "tfprobe_fn";
pub const KEY: &str = "tfprobe_k";

/// Blanks around and between calls: the template's newlines, never an endless
/// run. Upstream: `tool_grammar.zig:24  const blanks`.
pub const BLANKS: &str = "[ \\t\\r\\n]{0,8}";

/// The most blank characters between an argument's JSON tokens
/// (grammar.py BLANKS). Upstream: `tool_grammar.zig:27  const value_blanks`.
pub const VALUE_BLANKS: i64 = 32;

/// MiniMax-M3's prefix: one call block around every invoke, each argument an
/// element (xgrammar's minimax_m3_xml). Upstream: `tool_grammar.zig:47  const mm`.
pub const MM: &str = "]<]minimax[>[";

/// Upstream: `tool_grammar.zig:49  const dsml_open`.
pub const DSML_OPEN: &str = "<\u{ff5c}DSML\u{ff5c}function_calls>";
/// Upstream: `tool_grammar.zig:50  const dsml_close`.
pub const DSML_CLOSE: &str = "</\u{ff5c}DSML\u{ff5c}function_calls>";

/// The template's call envelope, with XML parameters or JSON arguments.
/// Upstream: `tool_grammar.zig:19  pub const Style`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Style {
    Xml,
    Json,
    Gemma,
    Glm,
    Minimax,
    Deepseek,
}

/// The style of `rendered`, a turn that calls `probe` with {key: "v"}; None:
/// markup this grammar does not write. Upstream: `tool_grammar.zig:29  pub fn style`.
#[must_use]
pub fn style(rendered: &str) -> Option<Style> {
    if crate::tool_grammar_deepseek::is_style(rendered, PROBE, KEY) {
        return Some(Style::Deepseek);
    }
    if rendered.contains(&format!("<|tool_call>call:{PROBE}{{")) {
        return Some(Style::Gemma);
    }
    if rendered.contains(&format!("{MM}<invoke name=\"{PROBE}\">")) {
        return Some(Style::Minimax);
    }
    let at = rendered.rfind("<tool_call>")?;
    let text = &rendered[at..];
    if text.contains(&format!("<function={PROBE}>"))
        && text.contains(&format!("<parameter={KEY}>"))
    {
        return Some(Style::Xml);
    }
    if text.contains(&format!("\"{PROBE}\"")) && text.contains("\"arguments\"") {
        return Some(Style::Json);
    }
    if text.contains(&format!("<tool_call>{PROBE}<arg_key>{KEY}</arg_key>")) {
        return Some(Style::Glm);
    }
    None
}

/// The grammar for a reply that must call one of `tools`: one call, or
/// (`parallel`) one or more, then the end. Upstream: `tool_grammar.zig:52
/// pub fn structure`'s pure tag half (`build`).
#[must_use]
pub fn build(style: Style, tools: &[Value], parallel: bool) -> String {
    let one = any_call(style, tools, true);
    let ws = node(
        "regex",
        &[("pattern", Value::String(BLANKS.to_string()))],
    );
    if style == Style::Minimax {
        // one block: its invokes back to back, as the template writes
        // parallel calls
        let mut inner: Vec<Value> = Vec::new();
        inner.push(ws.clone());
        inner.push(constant(&format!("{MM}<tool_call>\n")));
        inner.push(one.clone());
        if parallel {
            inner.push(node("star", &[("content", one)]));
        }
        inner.push(constant(&format!("{MM}</tool_call>")));
        inner.push(ws);
        let block = node("sequence", &[("elements", Value::Array(inner))]);
        return structural_tag(block);
    }
    let mut parts: Vec<Value> = Vec::new();
    parts.push(ws.clone());
    if style == Style::Deepseek {
        parts.push(constant(DSML_OPEN));
        parts.push(ws.clone());
    }
    parts.push(one.clone());
    if parallel {
        parts.push(more(ws.clone(), one));
    }
    parts.push(ws.clone());
    if style == Style::Deepseek {
        parts.push(constant(DSML_CLOSE));
        parts.push(ws);
    }
    let format = node("sequence", &[("elements", Value::Array(parts))]);
    structural_tag(format)
}

/// The auto structural tag: any text; the call opener starts a call tag, after
/// which text may resume (`parallel`). Upstream: `tool_grammar.zig:90
/// pub fn optional` and `optionalStructure`'s pure tag half.
#[must_use]
pub fn optional(style: Style, tools: &[Value], all: bool, parallel: bool) -> String {
    let tag = if style == Style::Deepseek {
        let ws = node(
            "regex",
            &[("pattern", Value::String(BLANKS.to_string()))],
        );
        let one = any_call(style, tools, all);
        let mut parts: Vec<Value> = Vec::new();
        parts.push(ws.clone());
        parts.push(one.clone());
        if parallel {
            parts.push(more(ws.clone(), one));
        }
        parts.push(ws);
        let content = node("sequence", &[("elements", Value::Array(parts))]);
        node(
            "tag",
            &[
                ("begin", Value::String(DSML_OPEN.to_string())),
                ("content", content),
                ("end", Value::String(DSML_CLOSE.to_string())),
            ],
        )
    } else if style == Style::Minimax {
        let one = any_call(style, tools, all);
        let content = if parallel {
            one.clone()
        } else {
            node(
                "sequence",
                &[(
                    "elements",
                    list(&[
                        one.clone(),
                        node("star", &[("content", one)]),
                    ]),
                )],
            )
        };
        node(
            "tag",
            &[
                (
                    "begin",
                    Value::String(format!("{MM}<tool_call>\n")),
                ),
                ("content", content),
                ("end", Value::String(format!("{MM}</tool_call>"))),
            ],
        )
    } else {
        call_tag(style, tools, all)
    };
    let triggers = list(&[tag.get("begin").cloned().expect("tag begin")]);
    let format = node(
        "triggered_tags",
        &[
            ("triggers", triggers),
            ("tags", list(&[tag])),
            ("stop_after_first", Value::Bool(!parallel)),
        ],
    );
    structural_tag(format)
}

/// One call to any of `tools`; arguments in their schema when `all` or the
/// tool is strict, else any JSON object. Upstream: `tool_grammar.zig:119
/// fn anyCall`.
fn any_call(style: Style, tools: &[Value], all: bool) -> Value {
    let calls: Vec<Value> = tools
        .iter()
        .map(|t| {
            let constrained = all || strict(t);
            let schema = if constrained {
                parameters(t)
            } else {
                any_object()
            };
            call(
                style,
                &crate::tool_specs::tool_name(t),
                schema,
                constrained,
            )
        })
        .collect();
    if calls.len() == 1 {
        return calls[0].clone();
    }
    node("or", &[("elements", Value::Array(calls))])
}

/// Zero or more further calls, each after blanks. Upstream: `tool_grammar.zig:130 fn more`.
fn more(ws: Value, one: Value) -> Value {
    node(
        "star",
        &[(
            "content",
            node(
                "sequence",
                &[("elements", list(&[ws, one]))],
            ),
        )],
    )
}

/// A call tag for the non-DSML styles: the opener all calls share, what follows
/// it in each call, the closer. Upstream: `tool_grammar.zig:135 fn callTag`.
fn call_tag(style: Style, tools: &[Value], all: bool) -> Value {
    let open: &str = if style == Style::Gemma {
        "<|tool_call>"
    } else {
        "<tool_call>"
    };
    let mut bodies: Vec<Value> = Vec::with_capacity(tools.len());
    let mut close: String = String::new();
    for t in tools {
        let single = any_call(style, std::slice::from_ref(t), all);
        let Some(parts) = single.get("elements").and_then(Value::as_array) else {
            continue;
        };
        if parts.is_empty() {
            continue;
        }
        close = parts
            .last()
            .and_then(|p| p.get("value"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let first = parts[0].get("value").and_then(Value::as_str).unwrap_or("");
        let rest = first.get(open.len()..).unwrap_or("");
        let mut body: Vec<Value> = Vec::new();
        if !rest.is_empty() {
            body.push(constant(rest));
        }
        for p in &parts[1..parts.len() - 1] {
            body.push(p.clone());
        }
        bodies.push(node("sequence", &[("elements", Value::Array(body))]));
    }
    let content = if bodies.len() == 1 {
        bodies[0].clone()
    } else {
        node("or", &[("elements", Value::Array(bodies))])
    };
    node(
        "tag",
        &[
            ("begin", Value::String(open.to_string())),
            ("content", content),
            ("end", Value::String(close)),
        ],
    )
}

/// One call to `name`: <tool_call>, the name and its arguments in the
/// template's style, </tool_call>. Upstream: `tool_grammar.zig:157 fn call`.
fn call(style: Style, name: &str, schema: Value, constrained: bool) -> Value {
    let ws = node(
        "regex",
        &[("pattern", Value::String(BLANKS.to_string()))],
    );
    let elements: Vec<Value> = match style {
        Style::Deepseek => vec![
            constant(&format!(
                "<\u{ff5c}DSML\u{ff5c}invoke name=\"{name}\">"
            )),
            ws.clone(),
            arguments(schema, "deepseek_v4_1_xml"),
            ws,
            constant("</\u{ff5c}DSML\u{ff5c}invoke>"),
        ],
        Style::Xml => vec![
            constant("<tool_call>"),
            ws.clone(),
            constant(&format!("<function={name}>")),
            arguments(schema, "qwen_xml"),
            constant("</function>"),
            ws,
            constant("</tool_call>"),
        ],
        Style::Gemma => vec![
            constant(&format!("<|tool_call>call:{name}")),
            arguments(schema, "json"),
            constant("<tool_call|>"),
        ],
        Style::Json => {
            let mut props = Map::new();
            let mut fixed = Map::new();
            fixed.insert("const".into(), Value::String(name.to_string()));
            props.insert("name".into(), Value::Object(fixed));
            props.insert("arguments".into(), schema);
            let mut whole = Map::new();
            whole.insert("type".into(), Value::String("object".into()));
            whole.insert("properties".into(), Value::Object(props));
            whole.insert(
                "required".into(),
                list(&[
                    Value::String("name".into()),
                    Value::String("arguments".into()),
                ]),
            );
            vec![
                constant("<tool_call>"),
                ws.clone(),
                arguments(Value::Object(whole), "json"),
                ws,
                constant("</tool_call>"),
            ]
        }
        Style::Minimax => vec![
            constant(&format!("{MM}<invoke name=\"{name}\">")),
            if constrained {
                arguments(schema, "minimax_m3_xml")
            } else {
                node(
                    "regex",
                    &[("pattern", Value::String("[\\s\\S]*".into()))],
                )
            },
            constant(&format!("{MM}</invoke>\n")),
        ],
        // GLM's template writes NAME<arg_key>K</arg_key><arg_value>V</arg_value>...
        // with no blanks: xgrammar's glm_xml
        Style::Glm => vec![
            constant(&format!("<tool_call>{name}")),
            arguments(schema, "glm_xml"),
            constant("</tool_call>"),
        ],
    };
    node("sequence", &[("elements", Value::Array(elements))])
}

/// The tool's parameter schema (OpenAI's function.parameters, a bare tool's
/// parameters or input_schema). Upstream: `tool_grammar.zig:206 pub fn parameters`.
#[must_use]
pub fn parameters(tool: &Value) -> Value {
    let function = match tool.get("function") {
        Some(Value::Object(f)) => {
            // the reference is to the nested object; look through it below
            let _ = f;
            tool.get("function").expect("just matched")
        }
        _ => tool,
    };
    for k in ["parameters", "input_schema"] {
        if let Some(p) = function.get(k) {
            if p.is_object() {
                return p.clone();
            }
        }
    }
    let mut empty = Map::new();
    empty.insert("type".into(), Value::String("object".into()));
    empty.insert("properties".into(), Value::Object(Map::new()));
    Value::Object(empty)
}

/// A tool that is not strict takes any JSON object, open explicitly:
/// structural tags compile schemas in strict mode. Upstream:
/// `tool_grammar.zig:215 fn anyObject`.
fn any_object() -> Value {
    node("object", &[("additionalProperties", Value::Bool(true))])
}

/// Upstream: `tool_grammar.zig:219 pub fn arguments`.
#[must_use]
pub fn arguments(schema: Value, style_name: &str) -> Value {
    node(
        "json_schema",
        &[
            ("json_schema", schema),
            ("style", Value::String(style_name.to_string())),
            ("max_whitespace_cnt", json!(VALUE_BLANKS)),
        ],
    )
}

/// Upstream: `tool_grammar.zig:223 pub fn constant`.
#[must_use]
pub fn constant(text: &str) -> Value {
    node("const_string", &[("value", Value::String(text.to_string()))])
}

/// Upstream: `tool_grammar.zig:227 pub fn list`.
#[must_use]
pub fn list(items: &[Value]) -> Value {
    Value::Array(items.to_vec())
}

/// {"type": kind, fields...}. Upstream: `tool_grammar.zig:231 pub fn node`.
#[must_use]
pub fn node(kind: &str, entries: &[(&str, Value)]) -> Value {
    let mut o = Map::new();
    o.insert("type".into(), Value::String(kind.to_string()));
    for (k, v) in entries {
        o.insert((*k).to_string(), v.clone());
    }
    Value::Object(o)
}

fn structural_tag(format: Value) -> String {
    let tag = node("structural_tag", &[("format", format)]);
    crate::json_write::dumps_with(
        &tag,
        &crate::json_write::Options {
            ascii: false,
            compact: true,
        },
    )
}

/// Whether a tool is marked "strict": true (OpenAI's function.strict, or a
/// bare tool's strict). Upstream: `tool_grammar.zig:235 fn strict`.
#[must_use]
pub fn strict(tool: &Value) -> bool {
    let function = match tool.get("function") {
        Some(Value::Object(f)) => {
            let _ = f;
            tool.get("function").expect("just matched")
        }
        _ => tool,
    };
    function.get("strict").and_then(Value::as_bool) == Some(true)
}

/// `TENSORFOLD_TOOL_GRAMMAR=1` (legacy `TF_DSV41_TOOL_GRAMMAR`): every auto
/// tools request is held as strict tools are. Upstream: `tool_grammar.zig:189
/// pub fn autoAllEnv`.
///
/// # Errors
/// The registered setting's malformed value (not 0 or 1).
pub fn auto_all_env() -> Result<bool, String> {
    if let Some(v) = std::env::var_os("TENSORFOLD_TOOL_GRAMMAR") {
        return Ok(v.to_string_lossy().trim_matches(' ') == "1");
    }
    tensorfold_core::environment_read::read::<bool>("TF_DSV41_TOOL_GRAMMAR", false)
        .map_err(|_| "invalid TF_DSV41_TOOL_GRAMMAR: expected 0 or 1".to_string())
}

/// Whether an auto reply offering `tools` gets a grammar: a tool marked
/// "strict": true, or `all` are held. Upstream: `tool_grammar.zig:195 pub fn autoWanted`.
#[must_use]
pub fn auto_wanted(tools: &[Value], all: bool) -> bool {
    if tools.is_empty() {
        return false;
    }
    if all {
        return true;
    }
    tools.iter().any(strict)
}

#[cfg(test)]
mod tests {
    use super::*;

    const OFFERED: &str = r#"[{"type":"function","function":{"name":"lookup","strict":true,"parameters":{"type":"object","properties":{"q":{"type":"string"},"n":{"type":"integer"}},"required":["q","n"],"additionalProperties":false}}},{"type":"function","function":{"name":"now","parameters":{"type":"object","properties":{"tz":{"type":"string"}},"required":["tz"]}}}]"#;

    fn parse_tools(text: &str) -> Value {
        serde_json::from_str(text).expect("tools json")
    }

    fn schema_of(call: &Value) -> Value {
        call["elements"]
            .as_array()
            .expect("elements")
            .iter()
            .find(|part| part["type"] == "json_schema")
            .map(|p| p["json_schema"].clone())
            .expect("schema")
    }

    fn has(text: &str, part: &str) {
        assert!(text.contains(part), "missing [{part}] in:\n{text}\n");
    }

    /// Upstream: `tool_grammar.zig:246  test "the probe call's markup picks the style"`.
    #[test]
    fn the_probe_calls_markup_picks_the_style() {
        assert_eq!(
            style("<think>\n\n</think>\n<tool_call>\n<function=tfprobe_fn>\n<parameter=tfprobe_k>\nv\n</parameter>\n</function>\n</tool_call>\n"),
            Some(Style::Xml)
        );
        assert_eq!(
            style("<tool_call>\n{\"name\": \"tfprobe_fn\", \"arguments\": {\"tfprobe_k\": \"v\"}}\n</tool_call>"),
            Some(Style::Json)
        );
        assert_eq!(
            style("<|tool_call>call:tfprobe_fn{tfprobe_k:<|\"|>v<|\"|>}<tool_call|>"),
            Some(Style::Gemma)
        );
        assert_eq!(
            style("<think>\n</think>\n<tool_call>tfprobe_fn<arg_key>tfprobe_k</arg_key><arg_value>v</arg_value></tool_call>"),
            Some(Style::Glm)
        );
        assert_eq!(
            style(&format!(
                "</mm:think>{MM}<tool_call>\n{MM}<invoke name=\"tfprobe_fn\">{MM}<tfprobe_k>v{MM}</tfprobe_k>{MM}</invoke>\n{MM}</tool_call>"
            )),
            Some(Style::Minimax)
        );
        assert_eq!(style("plain text"), None);
    }

    /// Upstream: `tool_grammar.zig:254  test "MiniMax-M3's grammar: one call block, invokes in minimax_m3_xml, more of them only with parallel calls"`.
    #[test]
    fn minimax_m3s_grammar_has_one_call_block_and_parallel_star_only_with_parallel() {
        let tools = parse_tools(
            r#"[{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]"#,
        );
        let list_tools = tools.as_array().unwrap();
        let single = build(Style::Minimax, list_tools, false);
        for text in [
            "<tool_call>\\n",
            "<invoke name=\\\"get_weather\\\">",
            "minimax_m3_xml",
            "</invoke>\\n",
            "</tool_call>",
        ] {
            has(&single, text);
        }
        assert!(!single.contains("\"type\":\"star\""));
        assert!(build(Style::Minimax, list_tools, true).contains("\"type\":\"star\""));
    }

    /// Upstream: `tool_grammar.zig:266  test "a required call's grammar names every offered tool and its schema; one call without parallel"`.
    #[test]
    fn a_required_call_grammar_names_every_offered_tool_and_its_schema() {
        let tools = parse_tools(
            r#"[{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}, {"type": "function", "function": {"name": "now"}}]"#,
        );
        let list_tools = tools.as_array().unwrap();
        let many = build(Style::Xml, list_tools, true);
        has(&many, "\"value\":\"<function=get_weather>\"");
        has(&many, "\"value\":\"<function=now>\"");
        has(&many, "\"style\":\"qwen_xml\"");
        has(&many, "\"required\":[\"city\"]");
        has(&many, "\"type\":\"star\"");
        let single = build(Style::Json, &list_tools[..1], false);
        assert!(!single.contains("\"type\":\"star\""));
        assert!(!single.contains("\"type\":\"or\""));
        has(&single, "\"const\":\"get_weather\"");
        let glm = build(Style::Glm, &list_tools[..1], false);
        has(&glm, "\"value\":\"<tool_call>get_weather\"");
        has(&glm, "\"style\":\"glm_xml\"");
    }

    /// Upstream: `tool_grammar.zig:281  test "GLM required tools keep their name, schema and parallel policy"`.
    #[test]
    fn glm_required_tools_keep_their_name_schema_and_parallel_policy() {
        let picked = style(
            "<tool_call>tfprobe_fn<arg_key>tfprobe_k</arg_key><arg_value>v</arg_value></tool_call>",
        )
        .expect("glm style");
        assert_eq!(picked, Style::Glm);
        let tools = parse_tools(
            r#"[{"name":"weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}},{"name":"clock"}]"#,
        );
        let list_tools = tools.as_array().unwrap();
        let single = build(picked, &list_tools[..1], false);
        for text in ["<tool_call>weather", "glm_xml", "city", "</tool_call>"] {
            has(&single, text);
        }
        assert!(!single.contains("clock"));
        assert!(!single.contains("\"type\":\"star\""));
        let many = build(picked, list_tools, true);
        has(&many, "<tool_call>clock");
        has(&many, "\"type\":\"star\"");
    }

    /// Upstream: `tool_grammar_auto_test.zig:25  test "auto tools: a strict tool asks for a grammar, non-strict tools only with the knob, and an explicit false is not strict"`.
    #[test]
    fn auto_tools_a_strict_tool_asks_for_a_grammar_non_strict_only_with_the_knob() {
        let tools = parse_tools(OFFERED);
        let list_tools = tools.as_array().unwrap();
        assert!(auto_wanted(list_tools, false));
        assert!(!auto_wanted(&list_tools[1..], false));
        assert!(auto_wanted(&list_tools[1..], true));
        assert!(!auto_wanted(&[], true));
        let off = parse_tools(
            r#"[{"type":"function","function":{"name":"f","strict":false}},{"name":"g","strict":"true"}]"#,
        );
        assert!(!auto_wanted(off.as_array().unwrap(), false));
        assert!(auto_wanted(
            parse_tools(r#"[{"name":"g","strict":true}]"#).as_array().unwrap(),
            false
        ));
    }

    /// Upstream: `tool_grammar_auto_test.zig:38  test "auto tools: DeepSeek's optional call block holds the strict tool to its schema and leaves the other free"`.
    #[test]
    fn auto_tools_deepseek_optional_block_holds_strict_tool_to_schema_and_leaves_other_free() {
        let tools = parse_tools(OFFERED);
        let list_tools = tools.as_array().unwrap();
        for parallel in [false, true] {
            let text = optional(Style::Deepseek, list_tools, false, parallel);
            let root: Value = serde_json::from_str(&text).unwrap();
            assert_eq!(root["type"], "structural_tag");
            let format = &root["format"];
            assert_eq!(format["type"], "triggered_tags");
            assert_eq!(format["triggers"][0], DSML_OPEN);
            assert_eq!(format["stop_after_first"], !parallel);
            assert!(format.get("at_least_one").is_none());
            let tag = &format["tags"][0];
            assert_eq!(tag["begin"], DSML_OPEN);
            assert_eq!(tag["end"], DSML_CLOSE);
            let parts = tag["content"]["elements"].as_array().unwrap();
            assert_eq!(parts.len(), if parallel { 4 } else { 3 });
            let choices = parts[1]["elements"].as_array().unwrap();
            assert_eq!(choices.len(), 2);
            assert_eq!(
                choices[0]["elements"][0]["value"],
                "<\u{ff5c}DSML\u{ff5c}invoke name=\"lookup\">"
            );
            let strict_schema = schema_of(&choices[0]);
            assert_eq!(strict_schema["required"][0], "q");
            assert_eq!(strict_schema["additionalProperties"], false);
            let free = schema_of(&choices[1]);
            assert_eq!(free["type"], "object");
            assert!(free.get("properties").is_none());
            assert!(free.get("required").is_none());
            assert_eq!(free["additionalProperties"], true);
        }
        let held_text = optional(Style::Deepseek, list_tools, true, true);
        let held: Value = serde_json::from_str(&held_text).unwrap();
        let choices = held["format"]["tags"][0]["content"]["elements"].as_array().unwrap()[1]
            ["elements"]
            .as_array()
            .unwrap();
        assert_eq!(schema_of(&choices[1])["required"][0], "tz");
    }

    /// Upstream: `tool_grammar_auto_test.zig:69  test "auto tools: the other styles open one call tag at their shared opener and keep each tool's name after it"`.
    #[test]
    fn auto_tools_other_styles_open_one_call_tag_at_their_shared_opener() {
        let tools = parse_tools(OFFERED);
        let list_tools = tools.as_array().unwrap();
        let cases = [
            (Style::Xml, "<tool_call>", "</tool_call>", None),
            (Style::Json, "<tool_call>", "</tool_call>", None),
            (Style::Gemma, "<|tool_call>", "<tool_call|>", Some("call:lookup")),
            (Style::Glm, "<tool_call>", "</tool_call>", Some("lookup")),
        ];
        for (style, begin, end, first) in cases {
            let text = optional(style, list_tools, false, true);
            let root: Value = serde_json::from_str(&text).unwrap();
            let format = &root["format"];
            assert_eq!(format["type"], "triggered_tags");
            assert_eq!(format["triggers"][0], begin);
            let tag = &format["tags"][0];
            assert_eq!(tag["begin"], begin);
            assert_eq!(tag["end"], end);
            let bodies = tag["content"]["elements"].as_array().unwrap();
            assert_eq!(bodies.len(), 2);
            if let Some(first) = first {
                assert_eq!(bodies[0]["elements"][0]["value"], first);
            }
            let strict_schema = schema_of(&bodies[0]);
            if style == Style::Json {
                assert_eq!(
                    strict_schema["properties"]["name"]["const"],
                    "lookup"
                );
                assert_eq!(
                    strict_schema["properties"]["arguments"]["required"][0],
                    "q"
                );
                assert!(schema_of(&bodies[1])["properties"]["arguments"]
                    .get("required")
                    .is_none());
            } else {
                assert_eq!(strict_schema["required"][0], "q");
                assert!(schema_of(&bodies[1]).get("required").is_none());
            }
            assert!(!text.contains(&format!("\"value\":\"{begin}")));
        }
        let xml = optional(Style::Xml, &list_tools[..1], false, false);
        has(&xml, "\"value\":\"<function=lookup>\"");
        has(&xml, "\"stop_after_first\":true");
    }

    /// Upstream: `tool_grammar_auto_test.zig:99  test "auto tools: required grammars are unchanged and a reply with text before DSML calls still parses"`.
    #[test]
    fn auto_tools_required_grammars_are_unchanged_and_dsml_parses_after_text() {
        let tools = parse_tools(OFFERED);
        let list_tools = tools.as_array().unwrap();
        let required: Value = serde_json::from_str(&build(Style::Deepseek, list_tools, false)).unwrap();
        assert_eq!(required["format"]["type"], "sequence");
        let choices = required["format"]["elements"]
            .as_array()
            .unwrap()[3]["elements"]
            .as_array()
            .unwrap();
        assert_eq!(schema_of(&choices[1])["required"][0], "tz");
        let reply = "Let me check.\n\n<\u{ff5c}DSML\u{ff5c}function_calls>\n<\u{ff5c}DSML\u{ff5c}invoke name=\"lookup\">\n<\u{ff5c}DSML\u{ff5c} parameter name=\"q\" string=\"true\">hi</\u{ff5c}DSML\u{ff5c} parameter>\n<\u{ff5c}DSML\u{ff5c} parameter name=\"n\" string=\"false\">2</\u{ff5c}DSML\u{ff5c} parameter>\n</\u{ff5c}DSML\u{ff5c}invoke>\n</\u{ff5c}DSML\u{ff5c}function_calls>";
        let result = crate::tool_parse::parse(reply, list_tools, None);
        assert!(result.content.contains("Let me check."), "{}", result.content);
        let calls = result.calls.expect("calls");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["function"]["name"], "lookup");
    }

    /// Upstream: `tool_grammar_deepseek_test.zig:33  test "required tools: DeepSeek required and named schemas keep one envelope and parallel policy"`.
    #[test]
    fn deepseek_required_and_named_schemas_keep_one_envelope_and_parallel_policy() {
        let offered = r#"[{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{"q":{"type":"string"},"n":{"type":"integer"}},"required":["q","n"]}}},{"type":"function","function":{"name":"now","parameters":{"type":"object","properties":{}}}}]"#;
        let tools_value = parse_tools(offered);
        let list_tools = tools_value.as_array().unwrap();
        for parallel in [false, true] {
            let text = build(Style::Deepseek, list_tools, parallel);
            let root: Value = serde_json::from_str(&text).unwrap();
            assert_eq!(root["type"], "structural_tag");
            let parts = root["format"]["elements"].as_array().unwrap();
            assert_eq!(parts.len(), if parallel { 8 } else { 7 });
            assert_eq!(parts[1]["value"], DSML_OPEN);
            assert_eq!(parts[parts.len() - 2]["value"], DSML_CLOSE);
            let choices = parts[3]["elements"].as_array().unwrap();
            assert_eq!(choices.len(), 2);
            let args = &choices[0]["elements"][2];
            assert_eq!(args["style"], "deepseek_v4_1_xml");
            assert_eq!(args["json_schema"]["required"][0], "q");
            has(&text, "<\u{ff5c}DSML\u{ff5c}invoke name=\\\"lookup\\\">");
            has(&text, "<\u{ff5c}DSML\u{ff5c}invoke name=\\\"now\\\">");
            assert_eq!(text.contains("\"type\":\"star\""), parallel);
        }
        let named = crate::tool_specs::active(
            Some(&tools_value),
            Some(&json!({"type":"function","function":{"name":"now"}})),
        )
        .unwrap();
        let only = build(Style::Deepseek, &named, false);
        has(&only, "<\u{ff5c}DSML\u{ff5c}invoke name=\\\"now\\\">");
        assert!(!only.contains("lookup"));
        assert!(!only.contains("\"type\":\"or\""));
    }

    /// Upstream: `tool_grammar_deepseek_test.zig:67  test "required tools: DeepSeek grammar shaped single and parallel replies reach the real parser"`.
    #[test]
    fn deepseek_grammar_shaped_replies_reach_the_real_parser_and_streamer() {
        let offered = r#"[{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{"q":{"type":"string"},"n":{"type":"integer"}},"required":["q","n"]}}},{"type":"function","function":{"name":"now","parameters":{"type":"object","properties":{}}}}]"#;
        let tools_value = parse_tools(offered);
        let list_tools = tools_value.as_array().unwrap();
        let lookup = "<\u{ff5c}DSML\u{ff5c}invoke name=\"lookup\">\n<\u{ff5c}DSML\u{ff5c} parameter name=\"q\" string=\"true\">hello</\u{ff5c}DSML\u{ff5c} parameter>\n<\u{ff5c}DSML\u{ff5c} parameter name=\"n\" string=\"false\">3</\u{ff5c}DSML\u{ff5c} parameter>\n</\u{ff5c}DSML\u{ff5c}invoke>";
        let now = "<\u{ff5c}DSML\u{ff5c}invoke name=\"now\"></\u{ff5c}DSML\u{ff5c}invoke>";
        for calls in [lookup.to_string(), format!("{lookup}\n{now}")] {
            let text = format!("\n{DSML_OPEN}\n{calls}\n{DSML_CLOSE}\n");
            let result = crate::tool_parse::parse(&text, list_tools, None);
            assert_eq!(result.content, "");
            let parsed = result.calls.expect("calls");
            assert_eq!(parsed.len(), if calls.len() == lookup.len() { 1 } else { 2 });
            let first = &parsed[0]["function"];
            assert_eq!(first["name"], "lookup");
            let args: Value = serde_json::from_str(first["arguments"].as_str().unwrap()).unwrap();
            assert_eq!(args["q"], "hello");
            assert_eq!(args["n"], 3);
            if parsed.len() > 1 {
                assert_eq!(parsed[1]["function"]["name"], "now");
            }
        }
        let named = crate::tool_parse::parse(
            &format!("{DSML_OPEN}{now}{DSML_CLOSE}"),
            &list_tools[1..],
            None,
        );
        assert_eq!(named.calls.expect("named").len(), 1);
    }
}
