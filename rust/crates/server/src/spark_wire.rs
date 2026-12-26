//! The Spark stats wire: the Spark server's ``tensorfold`` keys, beside a
//! reply's own for DeepSeek-V4 checkpoints.
//!
//! Port of `zig/src/server/spark_wire.zig` (57 lines).

use crate::chat::Reply;
use serde_json::{json, Value};

/// Whether replies carry the Spark keys: TENSORFOLD_WIRE spark or native
/// (tensorfold) wins, else the family decides.
///
/// Upstream: `enabled` (spark_wire.zig:9).
#[must_use]
pub fn enabled(model_type: &str, setting: Option<&str>) -> Option<bool> {
    let t = setting.unwrap_or("").trim_matches([' ', '\t']);
    if t.is_empty() {
        return Some(model_type == "deepseek_v41" || model_type == "deepseek_v4");
    }
    if t.eq_ignore_ascii_case("spark") {
        return Some(true);
    }
    if t.eq_ignore_ascii_case("native") || t.eq_ignore_ascii_case("tensorfold") {
        return Some(false);
    }
    None
}

/// The Spark server's prompt, cached, ttft_s, finish, completion, prefill_s,
/// decode_s and draft counters, in its order.
///
/// Upstream: `add` (spark_wire.zig:18).
pub fn add(reply: &mut Reply) {
    let ttft = seconds_of(reply.runtime.get("time_to_first_token"));
    let prefill = seconds_of(reply.runtime.get("prefill_seconds"));
    let decode = seconds_of(reply.runtime.get("seconds"));
    let Value::Object(o) = &mut reply.runtime else {
        return;
    };
    o.insert("prompt".into(), json!(reply.prompt_tokens));
    o.insert("cached".into(), json!(reply.cached_tokens));
    if let Some(t) = ttft {
        o.insert("ttft_s".into(), json!(round4(t)));
    }
    o.insert(
        "finish".into(),
        json!(if reply.finish_reason == "cancelled" {
            "cancelled"
        } else {
            "done"
        }),
    );
    o.insert("completion".into(), json!(reply.completion_tokens));
    if let Some(p) = prefill {
        o.insert("prefill_s".into(), json!(round4(p)));
    }
    if let Some(d) = decode {
        o.insert("decode_s".into(), json!(round4(d)));
    }
    for k in ["rounds", "drafted", "accepted"] {
        o.insert(k.into(), json!(count(&reply.speculative, k)));
    }
}

fn seconds_of(v: Option<&Value>) -> Option<f64> {
    v.and_then(Value::as_f64)
}

fn count(spec: &Value, key: &str) -> i64 {
    spec.get(key).and_then(Value::as_i64).unwrap_or(0)
}

/// Python's ``round(x, 4)``, as the Spark server rounds its seconds.
///
/// Upstream: `round4` (spark_wire.zig:43) — format to four decimal places
/// and parse back.
fn round4(x: f64) -> f64 {
    match format!("{x:.4}").parse::<f64>() {
        Ok(v) => v,
        Err(_) => x,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `spark_wire.zig:49  test "TENSORFOLD_WIRE overrides the
    /// family's default"`.
    #[test]
    fn tensorfold_wire_overrides_the_familys_default() {
        assert_eq!(enabled("deepseek_v41", None), Some(true));
        assert_eq!(enabled("deepseek_v4", Some("")), Some(true));
        assert_eq!(enabled("qwen3", None), Some(false));
        assert_eq!(enabled("qwen3", Some("spark")), Some(true));
        assert_eq!(enabled("deepseek_v41", Some("native")), Some(false));
        assert_eq!(enabled("deepseek_v41", Some(" tensorfold ")), Some(false));
        assert_eq!(enabled("deepseek_v41", Some("sparks")), None);
    }

    /// Port-added: `add` writes the Spark keys in upstream's order, with the
    /// four-decimal seconds and draft counters read from the reply.
    #[test]
    fn add_writes_the_spark_keys_in_upstream_order() {
        let mut reply = Reply {
            reasoning: String::new(),
            content: String::new(),
            tool_calls: None,
            finish_reason: "stop",
            thinking: false,
            effort: None,
            prompt_tokens: 12,
            cached_tokens: 4,
            completion_tokens: 7,
            reasoning_tokens: 0,
            failed: None,
            usage: None,
            stop_sequence: None,
            logprobs: None,
            runtime: json!({
                "time_to_first_token": 0.123456,
                "prefill_seconds": 0.25,
                "seconds": 1.5,
            }),
            speculative: json!({"rounds": 2, "drafted": 5, "accepted": 3}),
            prompt_logprobs: None,
            prompt_rows: None,
        };
        add(&mut reply);
        let o = reply.runtime.as_object().unwrap();
        let keys: Vec<&str> = o.keys().map(String::as_str).collect();
        assert_eq!(
            keys,
            vec![
                "time_to_first_token",
                "prefill_seconds",
                "seconds",
                "prompt",
                "cached",
                "ttft_s",
                "finish",
                "completion",
                "prefill_s",
                "decode_s",
                "rounds",
                "drafted",
                "accepted",
            ]
        );
        assert_eq!(o["prompt"], 12);
        assert_eq!(o["cached"], 4);
        assert_eq!(o["ttft_s"], 0.1235);
        assert_eq!(o["finish"], "done");
        assert_eq!(o["completion"], 7);
        assert_eq!(o["prefill_s"], 0.25);
        assert_eq!(o["decode_s"], 1.5);
        assert_eq!(o["rounds"], 2);
        assert_eq!(o["drafted"], 5);
        assert_eq!(o["accepted"], 3);
    }
}
