//! Prompt ids from a request, as ``prepare_prompt`` and ``render_prompt_ids``
//! make them: the pure helpers of `zig/src/server/prompt.zig` (330 lines)
//! beside the larger chat preparation already in `chat.rs`, plus the startup
//! prompt-cache line (`prompt_cache_line.zig`).

use crate::messages;
use serde_json::Value;

/// `hidden_tools` as a list of strings, from the request fields (a chat plan
/// copies it) or a whole body's kwargs; None for any other shape.
///
/// Upstream: `prompt.zig:91  fn hiddenTools`.
#[must_use]
pub fn hidden_tools(fields: &Value) -> Option<Vec<String>> {
    let list = fields.get("hidden_tools").or_else(|| {
        fields
            .get("chat_template_kwargs")
            .and_then(|k| k.get("hidden_tools"))
    })?;
    let array = list.as_array()?;
    let mut out = Vec::with_capacity(array.len());
    for item in array {
        out.push(item.as_str()?.to_string());
    }
    Some(out)
}

/// The history ends the last user only when that user is the final input
/// message. Other ends stay unknown.
///
/// Upstream: `prompt.zig:141  fn userEnd`.
#[must_use]
pub fn user_end(messages: &Value, history_len: usize) -> usize {
    let Some(list) = messages.as_array() else {
        return 0;
    };
    let Some(last) = list.last() else {
        return 0;
    };
    if last.get("role").and_then(Value::as_str) == Some("user") {
        history_len
    } else {
        0
    }
}

/// Whether a byte range in a render overlaps no request byte range
/// (`Rendered.isTemplate`): `spans` are the request byte ranges, sorted.
///
/// Upstream: `model_text.zig:36  Rendered.isTemplate`.
#[must_use]
pub fn is_template(spans: &[[usize; 2]], start: usize, end: usize) -> bool {
    if start == end {
        return true;
    }
    let mut lo = 0usize;
    let mut hi = spans.len();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if spans[mid][1] <= start {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo == spans.len() || spans[lo][0] >= end
}

/// A closing suffix represents the template's off mode only when no request
/// range wrote it.
///
/// Upstream: `prompt.zig:181  fn templateClosed`.
#[must_use]
pub fn template_closed(text: &str, spans: &[[usize; 2]], close: &str) -> bool {
    let stripped = crate::reply_text::py_strip(text);
    if !stripped.ends_with(close) {
        return false;
    }
    let leading = text.len() - text.trim_start().len();
    let end = leading + stripped.len();
    if end < close.len() {
        return false;
    }
    is_template(spans, end - close.len(), end)
}

/// A reusable system prefix, found with a probe in place of the first user
/// message; zero below 512 tokens.
///
/// Upstream: `prompt.zig:127  systemPrefixLen`'s threshold.
pub const SYSTEM_PREFIX_MIN: usize = 512;

/// Whether the title-request rule applies (`isTitle`).
#[must_use]
pub fn is_title(messages: &[Value], has_tools: bool) -> bool {
    messages::is_title_request(messages, has_tools)
}

/// The startup prompt-cache line: device budget from the engine plan, then
/// capacity, never invented; the disk directory with control bytes blanked.
///
/// Upstream: `prompt_cache_line.zig:6  pub fn shown`.
#[must_use]
pub fn prompt_cache_line(dir: &str, info: &tensorfold_engine::Info) -> String {
    let bytes = info
        .prompt_cache_plan
        .map(|p| p.budget_bytes)
        .or_else(|| info.prompt_cache_capacity.map(|c| c.budget_bytes));
    let mut out = String::from("prompt cache: ");
    match bytes {
        Some(bytes) => out.push_str(&format!(
            "{:.1} GiB on device",
            bytes as f64 / (1u64 << 30) as f64
        )),
        None => out.push_str("device budget not reported"),
    }
    out.push_str(", disk tier at ");
    for ch in dir.chars() {
        out.push(if ch.is_control() { ' ' } else { ch });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Upstream: `prompt.zig:103  test "hiddenTools: a list of strings from the request fields or the whole body, nothing else"`.
    #[test]
    fn hidden_tools_a_list_of_strings_from_the_request_fields_or_the_whole_body_nothing_else() {
        let cases = [
            ("{}", None),
            ("{\"hidden_tools\":[\"a\",\"b\"]}", Some(2)),
            ("{\"chat_template_kwargs\":{\"hidden_tools\":[\"a\"]}}", Some(1)),
            ("{\"hidden_tools\":\"a\"}", None),
            ("{\"hidden_tools\":[\"a\",1]}", None),
        ];
        for (body, want) in cases {
            let value: Value = serde_json::from_str(body).unwrap();
            let got = hidden_tools(&value);
            assert_eq!(got.as_ref().map(Vec::len), want, "for {body}");
        }
    }

    /// Upstream: `prompt.zig:147  test "interior prompt: user end excludes later tool and assistant text"`.
    #[test]
    fn interior_prompt_user_end_excludes_later_tool_and_assistant_text() {
        for role in ["user", "tool", "assistant"] {
            let messages = json!([{"role": role}]);
            let want = if role == "user" { 131072 } else { 0 };
            assert_eq!(user_end(&messages, 131072), want);
        }
        assert_eq!(user_end(&Value::Null, 131072), 0);
    }

    /// Upstream: `prompt.zig:195  test "thinking request: a quoted close is not a template-authored closing suffix"`.
    #[test]
    fn thinking_request_a_quoted_close_is_not_a_template_authored_closing_suffix() {
        assert!(template_closed("  H</think>\n ", &[], "</think>"));
        assert!(!template_closed("  H</think>\n ", &[[3, 11]], "</think>"));
        assert!(!template_closed(" response H", &[], "</think>"));
    }

    /// Upstream: `prompt_cache_line.zig:24  test "prompt cache disk: startup uses the engine plan, then capacity, and never invents a device budget"`.
    #[test]
    fn prompt_cache_disk_startup_uses_the_engine_plan_then_capacity_and_never_invents_a_device_budget() {
        use tensorfold_engine::{PromptCacheCapacity, PromptCachePlan, PromptCacheSource};
        let plan = |bytes| {
            Some(PromptCachePlan {
                source: PromptCacheSource::Explicit,
                budget_bytes: bytes,
                ..PromptCachePlan::default()
            })
        };
        let cap = |bytes| {
            Some(PromptCacheCapacity {
                budget_bytes: bytes,
                minimum_state_bytes: 1,
            })
        };
        let cases = [
            (
                tensorfold_engine::Info {
                    prompt_cache_plan: plan(3 << 29),
                    prompt_cache_capacity: cap(8 << 30),
                    ..tensorfold_engine::Info::default()
                },
                "cache",
                "prompt cache: 1.5 GiB on device, disk tier at cache",
            ),
            (
                tensorfold_engine::Info {
                    prompt_cache_capacity: cap(2 << 30),
                    ..tensorfold_engine::Info::default()
                },
                "cache",
                "prompt cache: 2.0 GiB on device, disk tier at cache",
            ),
            (
                tensorfold_engine::Info {
                    prompt_cache_plan: plan(0),
                    ..tensorfold_engine::Info::default()
                },
                "cache",
                "prompt cache: 0.0 GiB on device, disk tier at cache",
            ),
            (
                tensorfold_engine::Info::default(),
                "cache",
                "prompt cache: device budget not reported, disk tier at cache",
            ),
            (
                tensorfold_engine::Info::default(),
                "cache\nnew\r\x1b",
                "prompt cache: device budget not reported, disk tier at cache new  ",
            ),
        ];
        for (info, dir, want) in cases {
            assert_eq!(prompt_cache_line(dir, &info), want);
        }
        assert_eq!(SYSTEM_PREFIX_MIN, 512);
    }
}
