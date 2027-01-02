//! Closer-bound walks for `tool_parse`: a stray opener keeps its text and the
//! real Qwen call still parses.
//!
//! Upstream: `zig/src/server/tool_parse_bounds_test.zig` (58 lines, 3 walks).
//! Labelled adaptation: Rust `tool_parse::parse` returns `Parsed` directly
//! (no error union or arena) and `open_call` is the crate-internal host helper
//! the cut paths use; inputs and assertions follow upstream verbatim.

use crate::tool_parse::{close_call, open_call, parse};
use serde_json::{Value, json};

/// Upstream: `tool_parse_bounds_test.zig:8  test "a complete call survives an earlier <tool_call> opener that never closed"`.
#[test]
fn a_complete_call_survives_an_earlier_opener_that_never_closed() {
    let tools: Vec<Value> = vec![json!({
        "type": "function",
        "function": {
            "name": "pgrep",
            "parameters": {"properties": {"pattern": {"type": "string"}}}
        }
    })];
    let cases = [
        (
            "notes <tool_call>stray(no closer) <tool_call>pgrep<arg_key>pattern</arg_key><arg_value>micronucleus</arg_value></tool_call>",
            r#"{"pattern":"micronucleus"}"#,
        ),
        (
            "<tool_call>first<arg_key>pattern</arg_key><arg_value>a</arg_value></tool_call> mid <tool_call>pgrep<arg_key>pattern</arg_key><arg_value>micronucleus</arg_value></tool_call>",
            r#"{"pattern":"micronucleus"}"#,
        ),
    ];
    for (text, args) in cases {
        let r = parse(text, &tools, None);
        let calls = r.calls.expect("the real call parses");
        let last = calls.last().expect("at least one call");
        assert_eq!(last["function"]["arguments"], json!(args));
    }
    // an opener that never closes keeps its text and goes on counting nothing
    let r = parse(cases[0].0, &tools, None);
    assert_eq!(r.content, "notes <tool_call>stray(no closer)");
}

/// Upstream: `tool_parse_bounds_test.zig:34  test "a stray <tool_call> opener in prose no longer swallows the real call"`.
#[test]
fn a_stray_opener_in_prose_no_longer_swallows_the_real_call() {
    let tools: Vec<Value> = vec![json!({
        "type": "function",
        "function": {
            "name": "lookup",
            "parameters": {"properties": {"n": {"type": "integer"}}}
        }
    })];
    let reply = r#"Trying <tool_call> tags.<tool_call>{"name":"lookup"}"#;
    assert_eq!(close_call(reply, &tools), "</tool_call>");
    let text = format!("{reply}</tool_call>");
    let r = parse(&text, &tools, None);
    let calls = r.calls.expect("the appended closer completes the call");
    let last = calls.last().expect("at least one call");
    assert_eq!(last["function"]["arguments"], json!("{}"));
    assert_eq!(r.content, "Trying <tool_call> tags.");
}

/// Upstream: `tool_parse_bounds_test.zig:46  test "the reply's open call is the last unclosed opener, not the first (#6031's cut path)"`.
#[test]
fn the_replys_open_call_is_the_last_unclosed_opener_not_the_first() {
    let tools: Vec<Value> = vec![json!({
        "type": "function",
        "function": {
            "name": "lookup",
            "parameters": {"properties": {"q": {"type": "string"}}}
        }
    })];
    // a stray opener's text ends where the real call's opener starts: the cut call is the second one's
    let junked = "<tool_call>stray(no closer)<tool_call>lookup<arg_key>q</arg_key><arg_value>ok";
    assert_eq!(
        open_call(junked),
        Some(junked.find("<tool_call>lookup").expect("the real opener"))
    );
    assert_eq!(close_call(junked, &tools), "</arg_value></tool_call>");
    // a `<tool_call>` inside an open call's JSON string is data: the outer call is the open one
    let quoted = r#"<tool_call>{"name":"lookup","arguments":{"q":"<tool_call>oops"#;
    assert_eq!(open_call(quoted), Some(0));
}
