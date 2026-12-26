//! LFM2's calls as a grammar: `<|tool_call_start|>[name(key=value, ...)]<|tool_call_end|>`,
//! Python literals.
//!
//! Port of `zig/src/server/tool_grammar_lfm2.zig` (156 lines, 6 tests).

use crate::tool_kinds::{self, Kind};
use crate::tool_params;
use serde_json::{json, Map, Value};

/// Rules shared by every tool: blanks, Python's scalars, and lists and dicts
/// of any literal.
///
/// Upstream: `tool_grammar_lfm2.zig:13  const prelude`.
const PRELUDE: &str = r#"blank ::= [ \t\r\n]{0,8}
ws ::= [ \t\n]{0,4}
py_str ::= "'" ([^'\\\x00-\x1f] | "\\" ["'\\nrt])* "'" | "\"" ([^"\\\x00-\x1f] | "\\" ["'\\nrt])* "\""
py_int ::= "-"? ("0" | [1-9] [0-9]*)
py_num ::= py_int ("." [0-9]+)? ([eE] [+\-]? [0-9]+)?
py_bool ::= "True" | "False"
py_none ::= "None"
py_value ::= py_str | py_num | py_bool | py_none | py_list | py_dict
py_list ::= "[" ws (py_value (ws "," ws py_value)* ws)? "]"
py_dict ::= "{" ws (py_str ws ":" ws py_value (ws "," ws py_str ws ":" ws py_value)* ws)? "}"
"#;

/// Whether the probe call `rendered` is in LFM2's form:
/// `[probe(key='v')]` between its call markers.
///
/// Upstream: `tool_grammar_lfm2.zig:27  pub fn isStyle`.
pub fn is_style(rendered: &str, probe: &str, key: &str) -> bool {
    rendered.contains(&format!(
        "<|tool_call_start|>[{probe}({key}="
    ))
}

/// The grammar builder's failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidSchema,
}

/// The structural tag (xgrammar's JSON) whose one format is `ebnf`'s grammar.
///
/// Upstream: `tool_grammar_lfm2.zig:33  pub fn build`.
pub fn build(tools: &[Value], parallel: bool) -> Result<String, Error> {
    let doc = json!({
        "type": "structural_tag",
        "format": {
            "type": "grammar",
            "grammar": ebnf(tools, parallel)?,
        },
    });
    Ok(crate::json_write::dumps_with(
        &doc,
        &crate::json_write::Options {
            ascii: false,
            compact: true,
        },
    ))
}

fn parameters_of(tool: &Value) -> Value {
    let Some(obj) = tool.as_object() else {
        return Value::Object(Map::new());
    };
    let function = match obj.get("function") {
        Some(Value::Object(f)) => f,
        _ => obj,
    };
    let mut parameters = Value::Object(Map::new());
    if let Some(p) = function.get("parameters") {
        if crate::pyrepr::truthy(p) {
            parameters = p.clone();
        }
    }
    if !crate::pyrepr::truthy(&parameters) {
        if let Some(p) = function.get("input_schema") {
            if crate::pyrepr::truthy(p) {
                parameters = p.clone();
            }
        }
    }
    parameters
}

/// The grammar for one block of calls to `tools`: one call, or (`parallel`)
/// one or more in the same list.
///
/// Upstream: `tool_grammar_lfm2.zig:45  pub fn ebnf`.
pub fn ebnf(tools: &[Value], parallel: bool) -> Result<String, Error> {
    let mut rules = String::new();
    let schemas = tool_params::schemas(tools);
    let mut names = String::new();
    for (i, t) in tools.iter().enumerate() {
        let name = crate::tool_specs::tool_name(t);
        if i > 0 {
            names.push_str(" | ");
        }
        names.push_str(&format!("call_{i}"));
        let call_literal = literal(&format!("{name}("));
        rules.push_str(&format!(
            "call_{i} ::= {call_literal} a_{i}_0_0 \")\"\n"
        ));
        let lookup = name.to_ascii_lowercase();
        let props = schemas
            .get(&lookup)
            .map(|tool| tool.properties.clone())
            .unwrap_or_default();
        let root = parameters_of(t);
        if !crate::tool_schema::supported(&root) {
            return Err(Error::InvalidSchema);
        }
        properties(&mut rules, i, &props, &root)?;
    }
    let more = if parallel { " (\", \" call)*" } else { "" };
    Ok(format!(
        "root ::= blank \"<|tool_call_start|>[\" call{more} \"]<|tool_call_end|>\" blank\ncall ::= {names}\n{PRELUDE}{rules}"
    ))
}

/// Rules a_I_J_S: tool I's arguments from property J on, S = 1 when one is
/// written already; optional ones may go.
fn properties(
    rules: &mut String,
    tool: usize,
    props: &Map<String, Value>,
    root: &Value,
) -> Result<(), Error> {
    let mut required: Vec<String> = Vec::new();
    if let Some(Value::Array(r)) = root.get("required") {
        for k in r {
            if let Value::String(s) = k {
                if !keyword(s) {
                    return Err(Error::InvalidSchema);
                }
                required.push(s.clone());
            }
        }
    }
    let usable: Vec<(String, Value)> = props
        .iter()
        .filter(|(k, _)| keyword(k))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    for (n, (key, schema)) in usable.iter().enumerate() {
        let value = alternatives(schema, root);
        for state in [0u8, 1] {
            let prefix = if state == 1 { "\", \" " } else { "" };
            let item = format!("{prefix}\"{key}=\" ({value}) a_{tool}_{}_1", n + 1);
            let skip = if required.contains(key) {
                String::new()
            } else {
                format!(" | a_{tool}_{}_{state}", n + 1)
            };
            rules.push_str(&format!(
                "a_{tool}_{n}_{state} ::= {item}{skip}\n"
            ));
        }
    }
    for state in [0u8, 1] {
        rules.push_str(&format!(
            "a_{tool}_{}_{state} ::= \"\"\n",
            usable.len()
        ));
    }
    Ok(())
}

/// A keyword argument's name: Python's identifier, as the parser reads it.
fn keyword(k: &str) -> bool {
    let bytes = k.as_bytes();
    if bytes.is_empty() || bytes[0].is_ascii_digit() {
        return false;
    }
    if !bytes
        .iter()
        .all(|&c| c.is_ascii_alphanumeric() || c == b'_')
    {
        return false;
    }
    const RESERVED: [&str; 35] = [
        "False", "None", "True", "and", "as", "assert", "async", "await", "break", "class",
        "continue", "def", "del", "elif", "else", "except", "finally", "for", "from", "global",
        "if", "import", "in", "is", "lambda", "nonlocal", "not", "or", "pass", "raise",
        "return", "try", "while", "with", "yield",
    ];
    !RESERVED.contains(&k)
}

/// What a value of this schema may be: its enum or const as literals, else a
/// rule per kind it names.
fn alternatives(schema: &Value, root: &Value) -> String {
    if let Some(text) = fixed(schema) {
        return text;
    }
    let Some(kinds) = tool_kinds::schema_kinds(schema, root) else {
        return "py_value".into();
    };
    let rules = [
        (Kind::String, "py_str"),
        (Kind::Integer, "py_int"),
        (Kind::Number, "py_num"),
        (Kind::Boolean, "py_bool"),
        (Kind::Null, "py_none"),
        (Kind::Array, "py_list"),
        (Kind::Object, "py_dict"),
    ];
    let mut out: Vec<&str> = Vec::new();
    for (kind, name) in rules {
        if !kinds.contains(kind) || (kind == Kind::Integer && kinds.contains(Kind::Number)) {
            continue;
        }
        out.push(name);
    }
    if out.is_empty() {
        "py_value".into()
    } else {
        out.join(" | ")
    }
}

/// A schema's enum or const of scalars as the literals Python spells them;
/// None when it has neither.
fn fixed(schema: &Value) -> Option<String> {
    let schema = schema.as_object()?;
    let values: Vec<&Value> = if let Some(Value::Array(e)) = schema.get("enum") {
        e.iter().collect()
    } else {
        vec![schema.get("const")?]
    };
    if values.is_empty() {
        return None;
    }
    let mut out: Vec<String> = Vec::new();
    for v in values {
        if let Value::String(s) = v {
            if plain_text(s) {
                let both = format!("\"{s}\"");
                let single = format!("'{s}'");
                out.push(format!("{} | {}", literal(&both), literal(&single)));
                continue;
            }
        }
        let text = match v {
            Value::String(_) => crate::json_write::dumps_with(
                v,
                &crate::json_write::Options {
                    ascii: false,
                    compact: false,
                },
            ),
            Value::Bool(b) => (if *b { "True" } else { "False" }).to_string(),
            Value::Null => "None".into(),
            Value::Number(_) => crate::json_write::dumps(v),
            _ => return None,
        };
        out.push(literal(&text));
    }
    Some(out.join(" | "))
}

/// Text that reads the same between single or double quotes: no quote,
/// backslash or control character.
fn plain_text(text: &str) -> bool {
    text.chars()
        .all(|c| c >= ' ' && c != '\x7f' && c != '"' && c != '\'' && c != '\\')
}

/// `text` as a quoted grammar literal.
fn literal(text: &str) -> String {
    let mut out = String::from("\"");
    for c in text.chars() {
        match c {
            '"' | '\\' => {
                out.push('\\');
                out.push(c);
            }
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 || c == '\x7f' => {
                out.push_str(&format!("\\x{:02x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOOLS_JSON: &str = r#"[{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{
"query":{"type":"string"},"limit":{"type":"integer"},"mode":{"enum":["fast","slow"]},"tags":{"type":"array"},
"opt":{"type":["number","null"]},"on":{"type":"boolean"},"bad-key":{"type":"string"}},"required":["query","limit"]}}},
 {"type":"function","name":"now"}]
"#;

    fn offered() -> Vec<Value> {
        serde_json::from_str(TOOLS_JSON).unwrap()
    }

    fn has(text: &str, part: &str) {
        assert!(text.contains(part), "missing [{part}] in:\n{text}\n");
    }

    /// Upstream: `tool_grammar_lfm2_test.zig:23  test "lfm2 grammar: a named tool, or the only offered one, is one call in one list with no more"`.
    #[test]
    fn lfm2_grammar_a_named_tool_or_the_only_offered_one_is_one_call_in_one_list_with_no_more() {
        let tools = offered();
        let text = ebnf(&tools[1..], false).unwrap();
        has(
            &text,
            "root ::= blank \"<|tool_call_start|>[\" call \"]<|tool_call_end|>\" blank\n",
        );
        has(&text, "call ::= call_0\n");
        has(
            &text,
            "call_0 ::= \"now(\" a_0_0_0 \")\"\na_0_0_0 ::= \"\"\n",
        );
        assert!(!text.contains("lookup"));
        assert!(!text.contains("call)*"));
    }

    /// Upstream: `tool_grammar_lfm2_test.zig:39  test "lfm2 grammar: required tools are alternatives, and without parallel_tool_calls=false calls repeat"`.
    #[test]
    fn lfm2_grammar_required_tools_are_alternatives_and_without_parallel_false_calls_repeat() {
        let tools = offered();
        let many = ebnf(&tools, true).unwrap();
        has(
            &many,
            "root ::= blank \"<|tool_call_start|>[\" call (\", \" call)* \"]<|tool_call_end|>\" blank\n",
        );
        has(&many, "call ::= call_0 | call_1\n");
        has(&many, "call_0 ::= \"lookup(\" a_0_0_0 \")\"\n");
        has(&many, "call_1 ::= \"now(\" a_1_0_0 \")\"\n");
        let single = ebnf(&tools, false).unwrap();
        has(&single, "call ::= call_0 | call_1\n");
        assert!(!single.contains("call)*"));
    }

    /// Upstream: `tool_grammar_lfm2_test.zig:55  test "lfm2 grammar: each argument is a keyword typed by its schema, required ones forced, a separator only after one"`.
    #[test]
    fn lfm2_grammar_each_argument_is_a_keyword_typed_by_its_schema_required_ones_forced_a_separator_only_after_one() {
        let text = ebnf(&offered(), true).unwrap();
        has(&text, "a_0_0_0 ::= \"query=\" (py_str) a_0_1_1\n");
        has(&text, "a_0_0_1 ::= \", \" \"query=\" (py_str) a_0_1_1\n");
        has(&text, "a_0_1_1 ::= \", \" \"limit=\" (py_int) a_0_2_1\n");
        has(
            &text,
            "a_0_2_0 ::= \"mode=\" (\"\\\"fast\\\"\" | \"'fast'\" | \"\\\"slow\\\"\" | \"'slow'\") a_0_3_1 | a_0_3_0\n",
        );
        has(
            &text,
            "a_0_3_1 ::= \", \" \"tags=\" (py_list) a_0_4_1 | a_0_4_1\n",
        );
        has(
            &text,
            "a_0_4_1 ::= \", \" \"opt=\" (py_num | py_none) a_0_5_1 | a_0_5_1\n",
        );
        has(
            &text,
            "a_0_5_1 ::= \", \" \"on=\" (py_bool) a_0_6_1 | a_0_6_1\n",
        );
        assert!(!text.contains("bad-key"));
        has(&text, "a_0_6_0 ::= \"\"\n");
    }

    /// Upstream: `tool_grammar_lfm2_test.zig:74  test "lfm2 grammar: the structural tag holds the grammar as its one format"`.
    #[test]
    fn lfm2_grammar_the_structural_tag_holds_the_grammar_as_its_one_format() {
        let tools = offered();
        let tag: Value = serde_json::from_str(&build(&tools, true).unwrap()).unwrap();
        assert_eq!(tag["type"], json!("structural_tag"));
        let format = &tag["format"];
        assert_eq!(format["type"], json!("grammar"));
        assert_eq!(format["grammar"], json!(ebnf(&tools, true).unwrap()));
    }

    /// Upstream: `tool_grammar_lfm2_test.zig:87  test "lfm2 grammar: only a template that writes the probe call in LFM2's form picks it"`.
    #[test]
    fn lfm2_grammar_only_a_template_that_writes_the_probe_call_in_lfm2s_form_picks_it() {
        let probe = "tfprobe_fn";
        let key = "tfprobe_k";
        assert!(is_style(
            "<|tool_call_start|>[tfprobe_fn(tfprobe_k='v')]<|tool_call_end|>",
            probe,
            key
        ));
        assert!(!is_style(
            "<tool_call>{\"name\": \"tfprobe_fn\", \"arguments\": {\"tfprobe_k\": \"v\"}}</tool_call>",
            probe,
            key
        ));
        assert!(!is_style(
            "<|tool_call>call:tfprobe_fn{tfprobe_k:<|\"|>v<|\"|>}<tool_call|>",
            probe,
            key
        ));
    }

    /// Upstream: `tool_grammar_lfm2_test.zig:97  test "lfm2 grammar: replies the grammar admits read through the parser as calls with typed arguments"`.
    #[test]
    fn lfm2_grammar_replies_the_grammar_admits_read_through_the_parser_as_calls_with_typed_arguments() {
        let tools = offered();
        let cases: [(&str, &[&str]); 4] = [
            (
                "[lookup(query='fast', limit=4)]",
                &["lookup {\"query\":\"fast\",\"limit\":4}"],
            ),
            (
                "[lookup(query=\"say \\\"hi\\\"\", limit=-12, mode='slow', opt=1.5e3, on=True)]",
                &["lookup {\"query\":\"say \\\"hi\\\"\",\"limit\":-12,\"mode\":\"slow\",\"opt\":1500.0,\"on\":true}"],
            ),
            (
                "[lookup(query='it\\'s', limit=0, tags=[1, 'a', None, {\"k\": [2.5]}]), now()]",
                &[
                    "lookup {\"query\":\"it's\",\"limit\":0,\"tags\":[1,\"a\",null,{\"k\":[2.5]}]}",
                    "now {}",
                ],
            ),
            ("[now()]", &["now {}"]),
        ];
        for (reply_body, want) in cases {
            let reply = format!(
                "\n{}{}{}\n",
                crate::tool_lfm2::OPEN,
                reply_body,
                crate::tool_lfm2::CLOSE
            );
            let dsml = crate::tool_lfm2::dsml(&reply, &tools, true);
            let r = crate::tool_parse::parse(&dsml, &tools, None);
            assert_eq!(r.content, "");
            let calls = r.calls.expect("calls");
            assert_eq!(calls.len(), want.len());
            for (expect, call) in want.iter().zip(&calls) {
                let f = &call["function"];
                let got = format!(
                    "{} {}",
                    f["name"].as_str().unwrap(),
                    f["arguments"].as_str().unwrap()
                );
                assert_eq!(&got, expect);
            }
        }
    }
}
