//! Tool envelope visibility: rejected calls stay content, quoted/fenced calls
//! stay prose, and streaming filters mirror the final parser.
//!
//! Mirrors the six walks of `zig/src/server/tool_parse_visibility_test.zig`
//! over the ported `tool_parse`, `tool_stream`, `reply_text`, `reply_tool_tail`
//! and `tool_lfm2` host modules. Labelled adaptations: owned `String`/`Vec`
//! replace Zig arena slices and direct calls replace error unions.

use crate::reply_text;
use crate::reply_tool_tail;
use crate::tool_lfm2;
use crate::tool_parse;
use crate::tool_stream::{Policy, Streamer, TextFilter};
use serde_json::Value;

fn tools(entries: &str) -> Vec<Value> {
    serde_json::from_str::<Value>(entries)
        .expect("tools json")
        .as_array()
        .expect("array")
        .clone()
}

fn lookup_tools() -> Vec<Value> {
    tools(r#"[{"type":"function","function":{"name":"lookup"}}]"#)
}

fn arguments(call: &Value) -> &str {
    call["function"]["arguments"].as_str().expect("arguments")
}

fn streamed_args(tools: &[Value], text: &str, split: usize) -> (usize, String) {
    let mut s = Streamer::new(tools);
    let mut out = Vec::new();
    s.feed(&text[..split], &mut out);
    s.finish_cut(text, &mut out);
    let mut headers = 0usize;
    let mut args = String::new();
    for delta in out {
        for one in delta["tool_calls"].as_array().into_iter().flatten() {
            if one.get("id").is_some() {
                headers += 1;
            }
            if let Some(part) = one["function"]["arguments"].as_str() {
                args.push_str(part);
            }
        }
    }
    (headers, args)
}

/// Mirrors `tool_parse_visibility_test.zig:37`.
#[test]
fn tool_visibility_first_unoffered_call_remains_content() {
    let tools = tools(r#"[{"type":"function","function":{"name":"execute"}}]"#);
    let forms = [
        "<tool_call><function=tools.session_move><parameter=folder>project</parameter></function></tool_call>",
        "<tool_call>{\"name\":\"tools.session_move\",\"arguments\":{}}</tool_call>",
        "<tool_call>not a tool payload</tool_call>",
    ];
    for text in forms {
        for limit in [None, Some(1)] {
            let result = tool_parse::parse(text, &tools, limit);
            assert!(result.calls.is_none());
            assert_eq!(result.rejected_envelopes, 1);
            assert_eq!(result.content, text);
        }
    }
}

/// Mirrors `tool_parse_visibility_test.zig:55`.
#[test]
fn tool_visibility_rejected_text_does_not_consume_a_valid_call() {
    let tools = tools(r#"[{"type":"function","function":{"name":"execute"}}]"#);
    let bad = "<tool_call>{\"name\":\"unknown\",\"arguments\":{}}</tool_call>";
    let good = "<tool_call>{\"name\":\"execute\",\"arguments\":{}}</tool_call>";
    let result = tool_parse::parse(&format!("{bad}{good}{good}"), &tools, Some(1));
    assert_eq!(result.content, bad);
    assert_eq!(result.rejected_envelopes, 1);
    let calls = result.calls.expect("calls");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["function"]["name"].as_str(), Some("execute"));
}

/// Mirrors `tool_parse_visibility_test.zig:69`.
#[test]
fn tool_visibility_quoted_openers_do_not_swallow_a_following_call() {
    let tools = lookup_tools();
    let call = "<tool_call>lookup<arg_key>q</arg_key><arg_value>ok</arg_value></tool_call>";
    let cases = [
        (
            format!("Raw `<tool_call>` markup before call.\n{call}"),
            "Raw `<tool_call>` markup before call.".to_string(),
        ),
        (
            format!("Doubled `` `<tool_call>` `` markup.\n{call}"),
            "Doubled `` `<tool_call>` `` markup.".to_string(),
        ),
        (
            format!("Fenced:\n```xml\n<tool_call>\n```\n{call}"),
            "Fenced:\n```xml\n<tool_call>\n```".to_string(),
        ),
        (
            format!("Tilde:\n~~~\n<|tool_call>call:lookup{{}}\n~~~\n{call}"),
            "Tilde:\n~~~\n<|tool_call>call:lookup{}\n~~~".to_string(),
        ),
        (
            format!(
                "Note `<\u{ff5c}DSML\u{ff5c}tool_calls><\u{ff5c}DSML\u{ff5c}invoke name=\"lookup\">` first.\n{call}"
            ),
            "Note `<\u{ff5c}DSML\u{ff5c}tool_calls><\u{ff5c}DSML\u{ff5c}invoke name=\"lookup\">` first."
                .to_string(),
        ),
    ];
    for (reply, content) in cases {
        let res = tool_parse::parse(&reply, &tools, None);
        assert_eq!(res.rejected_envelopes, 0);
        assert_eq!(res.content, content);
        let calls = res.calls.expect("calls");
        assert_eq!(calls.len(), 1);
        assert_eq!(arguments(&calls[0]), "{\"q\":\"ok\"}");
    }
    let nested = format!(
        "<tool_call>lookup<arg_key>q</arg_key><arg_value>```md\n<tool_call>\n</arg_value></tool_call>\n{call}"
    );
    let nested_res = tool_parse::parse(&nested, &tools, None);
    let calls = nested_res.calls.expect("calls");
    assert_eq!(calls.len(), 2);
    assert_eq!(arguments(&calls[0]), r#"{"q":"```md\n<tool_call>\n"}"#);
    assert_eq!(arguments(&calls[1]), "{\"q\":\"ok\"}");
    let cut = "Raw `<tool_call>` and `<\u{ff5c}DSML\u{ff5c}tool_calls>` before:\n<tool_call>lookup<arg_key>q</arg_key><arg_value>ok";
    assert_eq!(
        tool_parse::close_call(cut, &tools),
        "</arg_value></tool_call>"
    );
    let quoted_lfm = "Note `<|tool_call_start|>[lookup(q=\"x\")]<|tool_call_end|>` prose.";
    assert_eq!(tool_lfm2::dsml(quoted_lfm, &tools, true), quoted_lfm);
}

/// Mirrors `tool_parse_visibility_test.zig:101`.
#[test]
fn tool_visibility_streamed_quoted_glm_opener_stays_prose_at_every_boundary() {
    let call = "<tool_call>lookup<arg_key>q</arg_key><arg_value>ok</arg_value></tool_call>";
    let text = format!("The tag `<tool_call>lookup<arg_key>bad` broke; running:\n{call}");
    let want_prose = "The tag `<tool_call>lookup<arg_key>bad` broke; running:\n";
    let whole = reply_text::hide_tool_calls(&text, true);
    assert_eq!(whole, want_prose);
    for b in 0..=text.len() {
        let tools = lookup_tools();
        let partial = reply_text::hide_tool_calls(&text[..b], false);
        assert!(whole.starts_with(&partial));
        let (headers, args) = streamed_args(&tools, &text, b);
        assert_eq!(headers, 1);
        assert_eq!(args, "{\"q\":\"ok\"}");
    }
}

/// Mirrors `tool_parse_visibility_test.zig:122`.
#[test]
fn tool_visibility_complete_calls_inside_code_stay_prose_whole_and_streamed() {
    let cases = [
        "Use `<tool_call>lookup<arg_key>q</arg_key><arg_value>x</arg_value></tool_call>` here.",
        "Example:\n```xml\n<tool_call>lookup<arg_key>q</arg_key><arg_value>x</arg_value></tool_call>\n```\nDone.",
        "Example:\n~~~\n<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"x\"}}</tool_call>\n~~~",
        "Gemma form: `<|tool_call>call:lookup{q:<|\"|>x<|\"|>}<tool_call|>`.",
        "LFM form: `<|tool_call_start|>[lookup(q=\"x\")]<|tool_call_end|>`.",
    ];
    let single = Policy::new(true);
    for text in cases {
        let tools = lookup_tools();
        let res = tool_parse::parse(text, &tools, None);
        assert!(res.calls.is_none());
        assert_eq!(res.rejected_envelopes, 0);
        assert_eq!(res.content, text);
        assert_eq!(reply_text::hide_tool_calls(text, true), text);
        assert_eq!(reply_text::finished_prose(text), text);
        assert_eq!(single.parsed_content(text), text);
        for b in 0..=text.len() {
            let partial = reply_text::hide_tool_calls(&text[..b], false);
            assert!(text.starts_with(&partial));
        }
    }
    let tail = "Thought.\n```xml\n<tool_call>lookup<arg_key>q</arg_key><arg_value>x</arg_value></tool_call>\n```";
    assert!(reply_tool_tail::start(tail, reply_tool_tail::shared_openers()).is_none());
}

/// Mirrors `tool_parse_visibility_test.zig:152`.
#[test]
fn tool_visibility_text_filter_keeps_unclosed_quoted_openers_and_stray_backtick() {
    let prose =
        "Prose quotes `<tool_call>` and `<TOOL_CALL>` and `<ns:tool_call>` and keeps going.";
    let mut f = TextFilter::default();
    let mut joined = String::new();
    for i in 0..prose.len() {
        joined.push_str(&f.feed(&prose[i..i + 1]));
    }
    joined.push_str(&f.finish());
    assert_eq!(joined, prose);
    let single = Policy::new(true);
    assert_eq!(single.parsed_content(prose), prose);
    let stray_cases = [
        (
            "Format is `<tool_call>lookup<arg_key>q</arg_key><arg_value>ok</arg_value></tool_call>",
            "Format is `",
        ),
        (
            "Format is `\n\n<tool_call>lookup<arg_key>q</arg_key><arg_value>ok</arg_value></tool_call>",
            "Format is `\n\n",
        ),
    ];
    for (reply, prose) in stray_cases {
        let tools = lookup_tools();
        let res = tool_parse::parse(reply, &tools, None);
        let calls = res.calls.expect("calls");
        assert_eq!(calls.len(), 1);
        assert_eq!(res.content, prose.trim_end_matches('\n'));
        assert_eq!(reply_text::hide_tool_calls(reply, true), prose);
        for b in 0..=reply.len() {
            let partial = reply_text::hide_tool_calls(&reply[..b], false);
            assert!(prose.starts_with(&partial));
            let (headers, args) = streamed_args(&tools, reply, b);
            assert_eq!(headers, 1);
            assert_eq!(args, "{\"q\":\"ok\"}");
        }
    }
}
