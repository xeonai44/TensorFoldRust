//! The pure host helpers of the stream scan benchmark.
//!
//! Port of `zig/src/server/stream_scan_bench.zig` (377 lines, 4 tests): request
//! body builders, route frame readers, token placement (`token_at`, `earlier`),
//! per-chunk timing math (`one_chunk`, `per_chunk`, `per`), `Case` and `CASES`.
//!
//! Gap, not faked: the live harness (`Script`, `Capture`, `faults`, `once`,
//! `measure`, `boundedArena` and its three live tests) drives the real stream
//! routes through `Server` with a scripted engine and a timed connection; this
//! port does not build a live server harness here, so those parts are not
//! ported. Port-added unit tests cover the pure helpers above.

use crate::stream_scan_text as scan;
use serde_json::Value;

const SCHEMA: &str =
    r#"{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}}}"#;

/// The three streaming routes the benchmark drives.
/// Upstream: `stream_scan_bench.zig:76  pub const Route`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Route {
    Chat,
    Messages,
    Responses,
}

/// The phase a streamed frame carries. Upstream: `stream_scan_bench.zig:84  const Kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Reasoning,
    Content,
    Value,
}

/// One run's measures: each frame's reply token and write time, and the
/// request's own totals. Upstream: `stream_scan_bench.zig:87  const Run`.
#[derive(Clone, Debug, Default)]
pub struct Run {
    pub at: Vec<usize>,
    pub ns: Vec<i64>,
    pub handler_ns: i64,
    pub arena_bytes: usize,
    pub faults: isize,
    pub reasoning: String,
    pub content: String,
    pub arguments: String,
    pub names: usize,
}

/// The request body for `route`. Upstream: `stream_scan_bench.zig:99  fn body`.
pub fn body(route: Route, tools: bool, probs: bool, max: usize) -> String {
    let mut out = match route {
        Route::Chat => format!(
            "{{\"model\":\"m\",\"stream\":true,{}\"max_tokens\":{max},\"messages\":[{{\"role\":\"user\",\"content\":\"x\"}}]",
            if probs {
                "\"logprobs\":true,\"top_logprobs\":1,"
            } else {
                ""
            }
        ),
        Route::Messages => format!(
            "{{\"model\":\"m\",\"stream\":true,\"max_tokens\":{max},\"thinking\":{{\"type\":\"adaptive\"}},\"messages\":[{{\"role\":\"user\",\"content\":\"x\"}}]"
        ),
        Route::Responses => format!(
            "{{\"model\":\"m\",\"stream\":true,\"store\":false,\"max_output_tokens\":{max},\"input\":\"x\""
        ),
    };
    if tools {
        match route {
            Route::Chat => out.push_str(&format!(
                ",\"tools\":[{{\"type\":\"function\",\"function\":{{\"name\":\"write_file\",\"parameters\":{SCHEMA}}}}}]"
            )),
            Route::Messages => out.push_str(&format!(
                ",\"tools\":[{{\"name\":\"write_file\",\"input_schema\":{SCHEMA}}}]"
            )),
            Route::Responses => out.push_str(&format!(
                ",\"tools\":[{{\"type\":\"function\",\"name\":\"write_file\",\"parameters\":{SCHEMA}}}]"
            )),
        }
    }
    out.push('}');
    out
}

fn str_field<'a>(v: &'a Value, key: &str) -> Option<&'a str> {
    v.get(key).and_then(Value::as_str)
}

fn type_is(v: &Value, t: &str) -> bool {
    str_field(v, "type") == Some(t)
}

/// The phase text a frame carries, read from the route's own event shape.
/// Upstream: `stream_scan_bench.zig:117  fn pieces`.
pub fn pieces(frame: &Value, route: Route, run: &mut Run) -> Option<Kind> {
    let mut kind: Option<Kind> = None;
    match route {
        Route::Chat => {
            let choices = frame.get("choices")?;
            let d = choices.as_array()?.first()?.get("delta")?;
            if let Some(s) = str_field(d, "reasoning_content") {
                if !s.is_empty() {
                    run.reasoning.push_str(s);
                    kind = Some(Kind::Reasoning);
                }
            }
            if let Some(s) = str_field(d, "content") {
                if !s.is_empty() {
                    run.content.push_str(s);
                    kind = Some(Kind::Content);
                }
            }
            if let Some(calls) = d.get("tool_calls").and_then(Value::as_array) {
                for call in calls {
                    let Some(f) = call.get("function") else {
                        continue;
                    };
                    if str_field(f, "name").is_some() {
                        run.names += 1;
                    }
                    if let Some(s) = str_field(f, "arguments") {
                        run.arguments.push_str(s);
                    }
                    kind = Some(Kind::Value);
                }
            }
        }
        Route::Messages => {
            if frame
                .get("content_block")
                .is_some_and(|b| type_is(b, "tool_use"))
            {
                run.names += 1;
            }
            let d = frame.get("delta")?;
            if let Some(s) = str_field(d, "thinking") {
                run.reasoning.push_str(s);
            } else if let Some(s) = str_field(d, "text") {
                run.content.push_str(s);
            } else {
                let s = str_field(d, "partial_json")?;
                run.arguments.push_str(s);
            }
            kind = Some(if type_is(d, "thinking_delta") {
                Kind::Reasoning
            } else if type_is(d, "text_delta") {
                Kind::Content
            } else {
                Kind::Value
            });
        }
        Route::Responses => {
            let t = str_field(frame, "type")?;
            if t == "response.output_item.added"
                && frame.get("item").is_some_and(|i| type_is(i, "function_call"))
            {
                run.names += 1;
            }
            let s = str_field(frame, "delta")?;
            kind = Some(if t.ends_with("reasoning_text.delta") {
                Kind::Reasoning
            } else if t.ends_with("output_text.delta") {
                Kind::Content
            } else if t.ends_with("arguments.delta") {
                Kind::Value
            } else {
                return None;
            });
            match kind.expect("kind was set") {
                Kind::Reasoning => run.reasoning.push_str(s),
                Kind::Content => run.content.push_str(s),
                Kind::Value => run.arguments.push_str(s),
            }
        }
    }
    kind
}

/// The reply token whose text ends at or after `bytes` of its phase.
/// Upstream: `stream_scan_bench.zig:163  fn tokenAt`.
pub fn token_at(ends: &[usize], bytes: usize) -> usize {
    ends.partition_point(|&e| e < bytes)
}

/// The last frame before `i` at an earlier reply token.
/// Upstream: `stream_scan_bench.zig:229  fn earlier`.
pub fn earlier(run: &Run, i: usize) -> usize {
    let mut j = i - 1;
    while j > 0 && run.at[j] >= run.at[i] {
        j -= 1;
    }
    j
}

/// One chunk's time in microseconds; None across silent chunks.
/// Upstream: `stream_scan_bench.zig:236  fn oneChunk`.
pub fn one_chunk(run: &Run, i: usize, stride: usize) -> Option<f64> {
    if run.at[i] != run.at[i - 1] + stride {
        return None;
    }
    Some(per(run.ns[i] - run.ns[i - 1], 1e3))
}

/// Per-chunk timing around a reply token. Upstream: `stream_scan_bench.zig:242  fn perChunk`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PerChunk {
    pub us: f64,
    pub worst_us: f64,
}

/// The request thread's time a chunk around reply token `mid`: frames `half`
/// tokens either side, per chunk. Upstream: `stream_scan_bench.zig:242  fn perChunk`.
pub fn per_chunk(run: &Run, mid: usize, half: usize, stride: usize) -> Option<PerChunk> {
    let mut first: Option<usize> = None;
    let mut last = 0usize;
    let mut worst = 0.0f64;
    for (i, &t) in run.at.iter().enumerate() {
        if t + half >= mid && t <= mid + half {
            if first.is_some() {
                worst = worst.max(one_chunk(run, i, stride).unwrap_or(0.0));
            }
            if first.is_none() {
                first = Some(i);
            }
            last = i;
        }
    }
    let f = first?;
    let tokens = run.at[last] - run.at[f];
    if tokens == 0 {
        return None;
    }
    let chunks = per(tokens as i64, stride as f64);
    Some(PerChunk {
        us: per(run.ns[last] - run.ns[f], 1e3 * chunks),
        worst_us: worst,
    })
}

/// One measured case. Upstream: `stream_scan_bench.zig:258  pub const Case`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Case {
    pub family: scan::Family,
    pub route: Route,
    pub stride: usize,
    pub probs: bool,
}

/// `n` over `unit`, for printing. Upstream: `stream_scan_bench.zig:261  fn per`.
pub fn per(n: i64, unit: f64) -> f64 {
    n as f64 / unit
}

/// The measured cases: Qwen on every route, then GLM, DSML, Kimi and no tools
/// on chat, one and two tokens a chunk.
/// Upstream: `stream_scan_bench.zig:315  pub const cases`.
pub const CASES: [Case; 9] = [
    Case {
        family: scan::Family::Qwen,
        route: Route::Chat,
        stride: 1,
        probs: false,
    },
    Case {
        family: scan::Family::Qwen,
        route: Route::Chat,
        stride: 2,
        probs: false,
    },
    Case {
        family: scan::Family::Qwen,
        route: Route::Messages,
        stride: 1,
        probs: false,
    },
    Case {
        family: scan::Family::Qwen,
        route: Route::Responses,
        stride: 1,
        probs: false,
    },
    Case {
        family: scan::Family::Glm,
        route: Route::Chat,
        stride: 1,
        probs: false,
    },
    Case {
        family: scan::Family::Dsml,
        route: Route::Chat,
        stride: 1,
        probs: false,
    },
    Case {
        family: scan::Family::Kimi,
        route: Route::Chat,
        stride: 1,
        probs: false,
    },
    Case {
        family: scan::Family::None,
        route: Route::Chat,
        stride: 1,
        probs: false,
    },
    Case {
        family: scan::Family::None,
        route: Route::Chat,
        stride: 1,
        probs: true,
    },
];

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Port-added: every route's body has its required shape and optional tools/probs.
    #[test]
    fn port_added_body_builds_each_route_with_tools_and_logprobs() {
        let chat: Value = serde_json::from_str(&body(Route::Chat, true, true, 42)).unwrap();
        assert_eq!(chat["stream"], true);
        assert_eq!(chat["max_tokens"], 42);
        assert_eq!(chat["logprobs"], true);
        assert_eq!(chat["top_logprobs"], 1);
        assert_eq!(chat["tools"][0]["function"]["name"], "write_file");
        assert_eq!(
            chat["tools"][0]["function"]["parameters"]["properties"]["path"]["type"],
            "string"
        );
        let plain_chat: Value = serde_json::from_str(&body(Route::Chat, false, false, 7)).unwrap();
        assert!(plain_chat.get("tools").is_none());
        assert!(plain_chat.get("logprobs").is_none());

        let messages: Value = serde_json::from_str(&body(Route::Messages, true, false, 9)).unwrap();
        assert_eq!(messages["thinking"]["type"], "adaptive");
        assert_eq!(messages["tools"][0]["name"], "write_file");
        assert_eq!(
            messages["tools"][0]["input_schema"]["properties"]["content"]["type"],
            "string"
        );

        let responses: Value =
            serde_json::from_str(&body(Route::Responses, true, false, 11)).unwrap();
        assert_eq!(responses["store"], false);
        assert_eq!(responses["max_output_tokens"], 11);
        assert_eq!(responses["tools"][0]["type"], "function");
        assert_eq!(
            responses["tools"][0]["parameters"]["properties"]["path"]["type"],
            "string"
        );
    }

    /// Port-added: chat frames accumulate reasoning, content and tool calls.
    #[test]
    fn port_added_pieces_reads_chat_frames() {
        let mut run = Run::default();
        let f1 = json!({"choices":[{"delta":{"reasoning_content":"think"}}]});
        assert_eq!(pieces(&f1, Route::Chat, &mut run), Some(Kind::Reasoning));
        let f2 = json!({"choices":[{"delta":{"content":"hi"}}]});
        assert_eq!(pieces(&f2, Route::Chat, &mut run), Some(Kind::Content));
        let f3 = json!({"choices":[{"delta":{"content":"","tool_calls":[{"function":{"name":"write_file","arguments":"{\"x\":"}}]}}]});
        assert_eq!(pieces(&f3, Route::Chat, &mut run), Some(Kind::Value));
        let f4 = json!({"choices":[]});
        assert_eq!(pieces(&f4, Route::Chat, &mut run), None);
        assert_eq!(run.reasoning, "think");
        assert_eq!(run.content, "hi");
        assert_eq!(run.arguments, "{\"x\":");
        assert_eq!(run.names, 1);
    }

    /// Port-added: messages frames read thinking/text/partial_json and tool_use heads.
    #[test]
    fn port_added_pieces_reads_messages_frames() {
        let mut run = Run::default();
        let t = json!({"type":"content_block_start","content_block":{"type":"tool_use","name":"write_file"}});
        assert_eq!(pieces(&t, Route::Messages, &mut run), None);
        let a = json!({"delta":{"type":"thinking_delta","thinking":"a"}});
        assert_eq!(pieces(&a, Route::Messages, &mut run), Some(Kind::Reasoning));
        let b = json!({"delta":{"type":"text_delta","text":"b"}});
        assert_eq!(pieces(&b, Route::Messages, &mut run), Some(Kind::Content));
        let c = json!({"delta":{"type":"input_json_delta","partial_json":"{}"}});
        assert_eq!(pieces(&c, Route::Messages, &mut run), Some(Kind::Value));
        assert_eq!(pieces(&json!({"delta":{}}), Route::Messages, &mut run), None);
        assert_eq!(run.names, 1);
        assert_eq!(run.reasoning, "a");
        assert_eq!(run.content, "b");
        assert_eq!(run.arguments, "{}");
    }

    /// Port-added: responses frames read item heads and delta kinds.
    #[test]
    fn port_added_pieces_reads_responses_frames() {
        let mut run = Run::default();
        let item = json!({"type":"response.output_item.added","item":{"type":"function_call"}});
        assert_eq!(pieces(&item, Route::Responses, &mut run), None);
        assert_eq!(run.names, 1);
        let r = json!({"type":"response.reasoning_text.delta","delta":"r"});
        assert_eq!(pieces(&r, Route::Responses, &mut run), Some(Kind::Reasoning));
        let c = json!({"type":"response.output_text.delta","delta":"c"});
        assert_eq!(pieces(&c, Route::Responses, &mut run), Some(Kind::Content));
        let v = json!({"type":"response.function_call_arguments.delta","delta":"{}"});
        assert_eq!(pieces(&v, Route::Responses, &mut run), Some(Kind::Value));
        let unknown = json!({"type":"response.completed","delta":"x"});
        assert_eq!(pieces(&unknown, Route::Responses, &mut run), None);
        assert_eq!(run.reasoning, "r");
        assert_eq!(run.content, "c");
        assert_eq!(run.arguments, "{}");
    }

    /// Port-added: token_at is a lower bound over phase ends.
    #[test]
    fn port_added_token_at_finds_the_first_end_at_or_after_bytes() {
        let ends = [5usize, 10, 15];
        assert_eq!(token_at(&ends, 0), 0);
        assert_eq!(token_at(&ends, 5), 0);
        assert_eq!(token_at(&ends, 6), 1);
        assert_eq!(token_at(&ends, 10), 1);
        assert_eq!(token_at(&ends, 11), 2);
        assert_eq!(token_at(&ends, 15), 2);
        assert_eq!(token_at(&ends, 16), 3);
    }

    /// Port-added: earlier skips frames at the same or later token.
    #[test]
    fn port_added_earlier_finds_the_last_earlier_token() {
        let run = Run {
            at: vec![1, 2, 3, 3, 3, 4],
            ..Run::default()
        };
        assert_eq!(earlier(&run, 1), 0);
        assert_eq!(earlier(&run, 3), 1);
        assert_eq!(earlier(&run, 4), 1);
        assert_eq!(earlier(&run, 5), 4);
        let same = Run {
            at: vec![1, 1],
            ..Run::default()
        };
        assert_eq!(earlier(&same, 1), 0);
    }

    /// Port-added: per and one_chunk convert ns differences to microseconds.
    #[test]
    fn port_added_per_and_one_chunk_convert_nanoseconds() {
        assert_eq!(per(1500, 1e3), 1.5);
        let run = Run {
            at: vec![1, 2, 4],
            ns: vec![0, 1000, 2500],
            ..Run::default()
        };
        assert_eq!(one_chunk(&run, 1, 1), Some(1.0));
        assert_eq!(one_chunk(&run, 2, 1), None);
        assert_eq!(one_chunk(&run, 2, 2), Some(1.5));
    }

    /// Port-added: per_chunk averages chunks in the window and keeps the worst.
    #[test]
    fn port_added_per_chunk_averages_and_reports_the_worst_chunk() {
        let run = Run {
            at: vec![0, 1, 2, 3, 4],
            ns: vec![0, 1000, 2000, 3000, 4000],
            ..Run::default()
        };
        let p = per_chunk(&run, 2, 1, 1).expect("window has chunks");
        assert!((p.us - 1.0).abs() < 1e-12);
        assert!((p.worst_us - 1.0).abs() < 1e-12);
        assert_eq!(per_chunk(&run, 100, 1, 1), None);
        let flat = Run {
            at: vec![5, 5],
            ns: vec![0, 100],
            ..Run::default()
        };
        assert_eq!(per_chunk(&flat, 5, 0, 1), None);
    }

    /// Port-added: CASES mirrors upstream's nine measured combinations.
    #[test]
    fn port_added_cases_list_the_nine_measured_combinations() {
        assert_eq!(CASES.len(), 9);
        assert_eq!(CASES[1].stride, 2);
        assert_eq!(CASES[2].route, Route::Messages);
        assert_eq!(CASES[3].route, Route::Responses);
        assert_eq!(CASES[6].family, scan::Family::Kimi);
        assert!(CASES[8].probs);
        assert_eq!(CASES[8].family, scan::Family::None);
    }
}
