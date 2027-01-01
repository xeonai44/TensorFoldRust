//! Host mirrors of the deterministic walks in `zig/src/server/tool_parse_test.zig`
//! that `tool_parse.rs`'s own test module does not yet carry: family markup,
//! whole-reply close-call helpers, DSML nesting and GLM repair/close edges.
//!
//! Excluded (labelled in the tranche map): the four timing walks
//! (`tool_parse_test.zig:96`, `:236`, `:295`, `:504`), the internal closer-order
//! walk (`:312`, needs `tool_closers.Closers`), `putBack` (`:520`, private
//! helper) and the 20,000-iteration GLM cached-pair fuzz (`:539`).

use crate::tool_parse::{close_call, parse, repair_glm_keys};
use serde_json::{Value, json};

fn lookup_tools() -> Vec<Value> {
    vec![json!({
        "type": "function",
        "function": {"name": "lookup", "parameters": {"properties": {"n": {"type": "integer"}}}}
    })]
}

fn arguments(call: &Value) -> &str {
    call["function"]["arguments"].as_str().expect("arguments")
}

/// Upstream: `tool_parse_test.zig:12` "families".
#[test]
fn tool_parse_walks_families() {
    let tools = lookup_tools();
    let cases: &[(&str, &str)] = &[
        (
            "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"x\"}}</tool_call>",
            "{\"q\":\"x\"}",
        ),
        (
            "<tool_call>\n<function=lookup>\n<parameter=n>\n5\n</parameter>\n</function>\n</tool_call>",
            "{\"n\":5}",
        ),
        (
            "<tool_call>lookup<arg_key>n</arg_key><arg_value>7</arg_value></tool_call>",
            "{\"n\":7}",
        ),
        (
            "<|tool_call>call:lookup{q:<|\"|>hi, there<|\"|>,n:3}<tool_call|>",
            "{\"q\":\"hi, there\",\"n\":3}",
        ),
        (
            "{\"tool\":\"lookup\",\"query\":\"ping\"}",
            "{\"query\":\"ping\"}",
        ),
    ];
    for (text, want) in cases {
        let r = parse(text, &tools, None);
        let calls = r.calls.expect("a call");
        assert_eq!(arguments(&calls[0]), *want, "{text}");
    }
    let kept = parse(
        "hi <tool_call>{\"name\":\"other tool\"}</tool_call>",
        &tools,
        None,
    );
    assert!(kept.calls.is_none());
    assert_eq!(
        kept.content,
        "hi <tool_call>{\"name\":\"other tool\"}</tool_call>"
    );
}

/// Upstream: `tool_parse_test.zig:125` "a call the end token left open closes when it parses whole".
#[test]
fn tool_parse_walks_a_call_the_end_token_left_open_closes_when_it_parses_whole() {
    let tools = lookup_tools();
    let cases: &[(&str, &str, &str, &str)] = &[
        (
            "Looking.<tool_call>\n{\"name\":\"lookup\",\"arguments\":{\"q\":\"x\"}}\n",
            "</tool_call>",
            "{\"q\":\"x\"}",
            "Looking.",
        ),
        (
            "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":[\"x\"",
            "]}}</tool_call>",
            "{\"q\":[\"x\"]}",
            "",
        ),
        (
            "<tool_call>\n<function=lookup>\n<parameter=n>\n5\n</parameter>\n",
            "</function></tool_call>",
            "{\"n\":5}",
            "",
        ),
        (
            "<tool_call>\n<function=lookup>\n",
            "</function></tool_call>",
            "{}",
            "",
        ),
        (
            "<tool_call>\n<function=lookup>\n<parameter=n>\n5\n</parameter>\n</function>\n",
            "</tool_call>",
            "{\"n\":5}",
            "",
        ),
        (
            "<tool_call>lookup<arg_key>n</arg_key><arg_value>7</arg_value>",
            "</tool_call>",
            "{\"n\":7}",
            "",
        ),
        (
            "Trying.<tool_call>lookup<arg_key>n</arg_key><arg_value>7",
            "</arg_value></tool_call>",
            "{\"n\":7}",
            "Trying.",
        ),
        (
            "<tool_call>{\"name\":\"lookup\"}</tool_call>\n<tool_call>{\"name\":\"lookup\",\"arguments\":{\"n\":2}",
            "}</tool_call>",
            "{\"n\":2}",
            "",
        ),
        (
            "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"<tool_call>\"}",
            "}</tool_call>",
            "{\"q\":\"<tool_call>\"}",
            "",
        ),
    ];
    for (text, want_close, want_args, want_content) in cases {
        let close = close_call(text, &tools);
        assert_eq!(close, *want_close, "{text}");
        let whole = format!("{text}{close}");
        let r = parse(&whole, &tools, None);
        let calls = r.calls.expect("a call");
        assert_eq!(arguments(calls.last().unwrap()), *want_args, "{text}");
        assert_eq!(r.content, *want_content, "{text}");
    }
}

/// Upstream: `tool_parse_test.zig:150` "a call left open that would not parse whole stays the reply's text".
#[test]
fn tool_parse_walks_a_call_left_open_that_would_not_parse_whole_stays_the_replys_text() {
    let tools = lookup_tools();
    let replies: &[&str] = &[
        "Trying.<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"fast ca",
        "Trying.<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":",
        "Trying.<tool_call>\n<function=lookup>\n<parameter=q>\nfast ca",
        "Trying.<tool_call>\n<function=lookup>\n<parameter=n>\n5\n",
        "Trying.<tool_call>{\"name\":\"launch rocket!\",\"arguments\":{}}",
        "Trying.<tool_call>",
    ];
    for text in replies {
        assert_eq!(close_call(text, &tools), "", "{text}");
        let r = parse(text, &tools, None);
        assert!(r.calls.is_none(), "{text}");
        assert_eq!(r.content, *text, "{text}");
    }
}

/// Upstream: `tool_parse_test.zig:171` "replies that end outside a call close nothing".
#[test]
fn tool_parse_walks_replies_that_end_outside_a_call_close_nothing() {
    let tools = lookup_tools();
    let replies: &[&str] = &[
        "Done.",
        "<tool_call>{\"name\":\"lookup\"}</tool_call>",
        "<tool_call>\n<function=lookup>\n</function>\n</tool_call> Done.",
    ];
    for text in replies {
        assert_eq!(close_call(text, &tools), "", "{text}");
    }
}

/// Upstream: `tool_parse_test.zig:184` "a call to a tool the request did not declare stays text".
#[test]
fn tool_parse_walks_a_call_to_a_tool_the_request_did_not_declare_stays_text() {
    let tools = lookup_tools();
    let whole: &[&str] = &[
        "<tool_call><function=launch><parameter=when>now</parameter></function></tool_call>",
        "<tool_call>{\"name\": \"launch rocket!\", \"arguments\": {\"when\": \"now\"}}</tool_call>",
        "<tool_call>{\"name\": \"launch\", \"arguments\": {\"when\": NaN}}</tool_call>",
    ];
    for text in whole {
        let parallel = parse(text, &tools, None);
        assert!(parallel.calls.is_none(), "{text}");
        assert_eq!(parallel.content, *text, "{text}");
        let single = parse(text, &tools, Some(1));
        assert!(single.calls.is_none(), "{text}");
        assert_eq!(single.content, *text, "{text}");
    }
    let open = "<tool_call>{\"name\":\"launch\",\"arguments\":{\"when\":\"now\"}";
    for max_calls in [None, Some(1)] {
        let k = parse(open, &tools, max_calls);
        assert!(k.calls.is_none());
        assert_eq!(k.content, open);
    }
    let prose = "Launching. <tool_call><function=launch><parameter=when>now</function></tool_call>";
    assert_eq!(parse(prose, &tools, Some(1)).content, prose);
    let offered = parse("<tool_call>{\"name\":\"LOOKUP\"}</tool_call>", &tools, None);
    assert_eq!(offered.calls.unwrap()[0]["function"]["name"], "lookup");
    assert!(
        parse("{\"name\":\"launch\",\"arguments\":{}}", &tools, None)
            .calls
            .is_none()
    );
}

/// Upstream: `tool_parse_test.zig:252` "GLM calls keep a declared name with spaces, dots, colons or unicode; an undeclared one stays text".
#[test]
fn tool_parse_walks_glm_calls_keep_declared_names_with_spaces_dots_colons_or_unicode() {
    let tools = vec![
        json!({"type": "function", "function": {"name": "Get Classes List"}}),
        json!({"type": "function", "function": {"name": "search.web"}}),
        json!({"type": "function", "function": {"name": "ns:lookup"}}),
        json!({"type": "function", "function": {"name": "Café Lookup"}}),
    ];
    let cases: &[(&str, &str, &str)] = &[
        (
            "<tool_call>Get Classes List<arg_key>class_type</arg_key><arg_value>ACTIVE</arg_value></tool_call>",
            "Get Classes List",
            "{\"class_type\":\"ACTIVE\"}",
        ),
        (
            "<tool_call>get classes list<arg_key>n</arg_key><arg_value>2</arg_value></tool_call>",
            "Get Classes List",
            "{\"n\":\"2\"}",
        ),
        (
            "<tool_call>search.web<arg_key>q</arg_key><arg_value>x</arg_value></tool_call>",
            "search.web",
            "{\"q\":\"x\"}",
        ),
        (
            "<tool_call>ns:lookup<arg_key>q</arg_key><arg_value>y</arg_value></tool_call>",
            "ns:lookup",
            "{\"q\":\"y\"}",
        ),
        (
            "<tool_call>Café Lookup<arg_key>q</arg_key><arg_value>z</arg_value></tool_call>",
            "Café Lookup",
            "{\"q\":\"z\"}",
        ),
    ];
    for (text, name, args) in cases {
        for max_calls in [None, Some(1)] {
            let r = parse(text, &tools, max_calls);
            let f = &r.calls.expect("a call")[0]["function"];
            assert_eq!(f["name"], *name, "{text}");
            assert_eq!(f["arguments"], *args, "{text}");
            assert_eq!(r.content, "", "{text}");
        }
    }
    let open =
        "<tool_call>Get Classes List<arg_key>class_type</arg_key><arg_value>ACTIVE</arg_value>";
    assert_eq!(close_call(open, &tools), "</tool_call>");
    let other = "<tool_call>Get Other List<arg_key>n</arg_key><arg_value>1</arg_value></tool_call>";
    let kept = parse(other, &tools, None);
    assert!(kept.calls.is_none());
    assert_eq!(kept.content, other);
    let prose = "<tool_call>two\nlines<arg_key>n</arg_key><arg_value>1</arg_value></tool_call>";
    assert!(parse(prose, &tools, None).calls.is_none());
}

fn dsml() -> [(&'static str, &'static str); 2] {
    [
        (
            "<\u{ff5c}DSML\u{ff5c}tool_calls><\u{ff5c}DSML\u{ff5c}invoke name=\"lookup\"><\u{ff5c}DSML\u{ff5c}parameter name=\"q\" string=\"true\">",
            "</\u{ff5c}DSML\u{ff5c}parameter></\u{ff5c}DSML\u{ff5c}invoke></\u{ff5c}DSML\u{ff5c}tool_calls>",
        ),
        (
            "<\u{ff5c}DSML\u{ff5c} calls><\u{ff5c}DSML\u{ff5c} invoke name=\"lookup\"><\u{ff5c}DSML\u{ff5c} parameter name=\"q\" string=\"true\">",
            "</\u{ff5c}DSML\u{ff5c} parameter></\u{ff5c}DSML\u{ff5c} invoke></\u{ff5c}DSML\u{ff5c} calls>",
        ),
    ]
}

fn nested_calls() -> [&'static str; 4] {
    [
        "<tool_call><function=lookup></function></tool_call>",
        "<tool_call><function=lookup></function>",
        "<tool_call>{\"name\":\"lookup\",\"arguments\":{}}</tool_call>",
        "<tool_call>{\"name\":\"lookup\",\"arguments\":{}",
    ]
}

/// Upstream: `tool_parse_test.zig:332` "DSML parameters contain complete and unfinished legacy calls without consuming adjacent calls".
#[test]
fn tool_parse_walks_dsml_parameters_contain_complete_and_unfinished_legacy_calls() {
    let tools = lookup_tools();
    let adjacent = "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"n\":7}}</tool_call>";
    for (prefix, suffix) in dsml() {
        for literal in nested_calls() {
            let text = format!("Before.{prefix}{literal}{suffix}{adjacent}After.");
            for quota in [None, Some(1)] {
                let parsed = parse(&text, &tools, quota);
                let calls = parsed.calls.expect("calls");
                assert_eq!(calls.len(), if quota.is_none() { 2 } else { 1 });
                let outer = &calls[0]["function"];
                assert_eq!(outer["name"], "lookup");
                let args: Value = serde_json::from_str(arguments(&calls[0])).unwrap();
                assert_eq!(args["q"], literal);
                if quota.is_none() {
                    assert_eq!(arguments(&calls[1]), "{\"n\":7}");
                }
                assert_eq!(parsed.content, "Before.After.");
                assert_eq!(close_call(&text, &tools), "");
            }
        }
    }
}

/// Upstream: `tool_parse_test.zig:356` "an unfinished DSML envelope never parses or autocompletes its nested legacy call".
#[test]
fn tool_parse_walks_an_unfinished_dsml_envelope_never_parses_or_autocompletes_its_nested_call() {
    let tools = lookup_tools();
    for (prefix, _) in dsml() {
        for literal in nested_calls() {
            let text = format!("Before.{prefix}{literal}");
            for quota in [None, Some(1)] {
                let parsed = parse(&text, &tools, quota);
                assert!(parsed.calls.is_none(), "{text}");
                assert_eq!(parsed.content, text);
            }
            assert_eq!(close_call(&text, &tools), "");
        }
    }
}

/// Upstream: `tool_parse_test.zig:372` "closeCall skips a closed DSML parameter's unfinished legacy opener and completes the adjacent call".
#[test]
fn tool_parse_walks_close_call_skips_a_closed_dsml_parameters_unfinished_legacy_opener() {
    let tools = lookup_tools();
    for (prefix, suffix) in dsml() {
        let text = format!(
            "{prefix}<tool_call><function=lookup></function>{suffix}<tool_call>{{\"name\":\"lookup\",\"arguments\":{{\"n\":7}}"
        );
        let tail = close_call(&text, &tools);
        assert_eq!(tail, "}</tool_call>");
        let parsed = parse(&format!("{text}{tail}"), &tools, None);
        let calls = parsed.calls.expect("calls");
        assert_eq!(calls.len(), 2);
        assert_eq!(arguments(&calls[1]), "{\"n\":7}");
    }
}

/// Upstream: `tool_parse_test.zig:387` "bare JSON calls keep literal unfinished DSML markers as argument data".
#[test]
fn tool_parse_walks_bare_json_calls_keep_literal_unfinished_dsml_markers() {
    let tools = lookup_tools();
    for opener in [
        "<\u{ff5c}DSML\u{ff5c}tool_calls>",
        "<\u{ff5c}DSML\u{ff5c} calls>",
    ] {
        let call = format!("{{\"name\":\"lookup\",\"arguments\":{{\"q\":\"{opener}\"}}}}");
        let fenced = format!("```json\n{call}\n```");
        let wrapped = format!("[{call}]");
        for text in [call.as_str(), wrapped.as_str(), fenced.as_str()] {
            for quota in [None, Some(1)] {
                let parsed = parse(text, &tools, quota);
                let calls = parsed.calls.expect("calls");
                assert_eq!(calls.len(), 1);
                let args: Value = serde_json::from_str(arguments(&calls[0])).unwrap();
                assert_eq!(args["q"], opener);
                assert_eq!(parsed.content, "");
            }
        }
    }
}

/// Upstream: `tool_parse_test.zig:405` "a GLM call whose <arg_key> the model wrote as whitespace gets it back".
#[test]
fn tool_parse_walks_a_glm_call_whose_arg_key_was_written_as_whitespace_gets_it_back() {
    let repaired: &[(&str, &str)] = &[
        (
            "read_file path</arg_key><arg_value>/x</arg_value>",
            "read_file <arg_key>path</arg_key><arg_value>/x</arg_value>",
        ),
        (
            "read_file\npath</arg_key><arg_value>/x</arg_value>",
            "read_file\n<arg_key>path</arg_key><arg_value>/x</arg_value>",
        ),
        (
            "read_file<arg_key>path</arg_key><arg_value>/x</arg_value>\nlimit</arg_key><arg_value>3</arg_value>",
            "read_file<arg_key>path</arg_key><arg_value>/x</arg_value>\n<arg_key>limit</arg_key><arg_value>3</arg_value>",
        ),
        (
            "read_file path</arg_key><arg_value>/x</arg_value> limit</arg_key><arg_value>3</arg_value>",
            "read_file <arg_key>path</arg_key><arg_value>/x</arg_value> <arg_key>limit</arg_key><arg_value>3</arg_value>",
        ),
    ];
    for (input, want) in repaired {
        assert_eq!(repair_glm_keys(input), *want, "{input}");
        assert_eq!(repair_glm_keys(want), *want, "{want}");
    }
    let unchanged: &[&str] = &[
        "read_file<arg_key>path</arg_key><arg_value>/x</arg_value>",
        "read_file",
        "read_filepath</arg_key><arg_value>/x</arg_value>",
        " path</arg_key><arg_value>/x</arg_value>",
        "{\"name\": \"run\", \"arguments\": {\"command\": \"ls\"}}",
    ];
    for block in unchanged {
        assert_eq!(repair_glm_keys(block), *block, "{block}");
    }
}

/// Upstream: `tool_parse_test.zig:429` "a repaired GLM call parses, in both modes and once the end token closed it".
#[test]
fn tool_parse_walks_a_repaired_glm_call_parses_in_both_modes_and_after_close() {
    let tools = vec![json!({
        "type": "function",
        "function": {
            "name": "read_file",
            "parameters": {"properties": {"filePath": {"type": "string"}, "limit": {"type": "integer"}}}
        }
    })];
    let cases: &[(&str, &str)] = &[
        (
            "<tool_call>read_file filePath</arg_key><arg_value>/home/a/main.go</arg_value></tool_call>",
            "{\"filePath\":\"/home/a/main.go\"}",
        ),
        (
            "<tool_call>read_file<arg_key>filePath</arg_key><arg_value>/a</arg_value>\nlimit</arg_key><arg_value>3</arg_value></tool_call>",
            "{\"filePath\":\"/a\",\"limit\":3}",
        ),
    ];
    for (text, want) in cases {
        for max_calls in [None, Some(1)] {
            let r = parse(text, &tools, max_calls);
            let calls = r.calls.expect("a call");
            assert_eq!(arguments(&calls[0]), *want, "{text}");
            assert_eq!(r.content, "");
        }
    }
    let open = "<tool_call>read_file filePath</arg_key><arg_value>/x</arg_value>";
    assert_eq!(close_call(open, &tools), "</tool_call>");
}

/// Upstream: `tool_parse_test.zig:448` "a GLM value that runs into the next pair is text, not a call".
#[test]
fn tool_parse_walks_a_glm_value_that_runs_into_the_next_pair_is_text() {
    let tools = vec![json!({
        "type": "function",
        "function": {
            "name": "session_search",
            "parameters": {"properties": {"query": {"type": "string"}, "arguments": {"type": "string"}}}
        }
    })];
    let cases: &[(&str, &str)] = &[
        (
            "<tool_call>session_search<arg_key>query</arg_key><arg_value>decided<arg_key>arguments</arg_key><arg_value>{\"query\": \"decided\", \"limit\": 10}</arg_value></tool_call>",
            "",
        ),
        (
            "<tool_call>session_search<arg_key>query</arg_key><arg_value>decided</arg_value><arg_key>arguments</arg_key><arg_value>{\"limit\": 10}</tool_call>",
            "",
        ),
        (
            "<tool_call>session_search<arg_key>query</arg_key><arg_value>2 < 3</arg_value></tool_call>",
            "{\"query\":\"2 < 3\"}",
        ),
    ];
    for (text, want) in cases {
        let r = parse(text, &tools, None);
        if want.is_empty() {
            assert!(r.calls.is_none(), "{text}");
            assert_eq!(r.content, *text);
        } else {
            let calls = r.calls.expect("a call");
            assert_eq!(arguments(&calls[0]), *want, "{text}");
        }
    }
}

/// Upstream: `tool_parse_test.zig:468` "a GLM call the end token left open closes as #285 closed it".
#[test]
fn tool_parse_walks_a_glm_call_the_end_token_left_open_closes_as_285_closed_it() {
    let tools = vec![
        json!({
            "type": "function",
            "function": {
                "name": "read_file",
                "parameters": {"properties": {"path": {"type": "string"}, "limit": {"type": "integer"}}}
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "run",
                "parameters": {"properties": {"command": {"type": "string"}}}
            }
        }),
        json!({"type": "function", "function": {"name": "now", "parameters": {"properties": {}}}}),
    ];
    let closes: &[(&str, &str, &str)] = &[
        (
            "<tool_call>read_file<arg_key>path</arg_key><arg_value>x</arg_value>",
            "</tool_call>",
            "read_file",
        ),
        (
            "<tool_call>run<arg_key>command</arg_key><arg_value>ls -la",
            "</arg_value></tool_call>",
            "run",
        ),
        ("Let me look:<tool_call>now", "</tool_call>", "now"),
        (
            "<tool_call>now</tool_call>\n<tool_call>read_file<arg_key>path</arg_key><arg_value>x</arg_value>\n",
            "</tool_call>",
            "read_file",
        ),
        (
            "<tool_call>read_file path</arg_key><arg_value>x",
            "</arg_value></tool_call>",
            "read_file",
        ),
    ];
    for (text, want_close, want_name) in closes {
        let close = close_call(text, &tools);
        assert_eq!(close, *want_close, "{text}");
        let r = parse(&format!("{text}{close}"), &tools, None);
        let calls = r.calls.expect("a call");
        assert_eq!(
            calls.last().unwrap()["function"]["name"],
            *want_name,
            "{text}"
        );
    }
    let left_open: &[&str] = &[
        "no call at all",
        "<tool_call>now</tool_call>",
        "<tool_call>launch<arg_key>x</arg_key><arg_value>1",
        "<tool_call>run<arg_key>comm",
        "<tool_call>run<arg_key>command</arg_key>",
        "<tool_call>run command=ls",
        "<tool_call>",
        "<tool_call>now</think>The answer.",
        "<tool_call>run<arg_key>command</arg_key><arg_value>ls</arg_value> and then",
    ];
    for text in left_open {
        assert_eq!(close_call(text, &tools), "", "{text}");
    }
}
