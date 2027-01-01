//! The chat route's sampling and grammar passthrough field set.
//!
//! Host port of `zig/src/server/openai.zig:107`-`:112` (`copiedFields`).
//! `failStatus` (`openai.zig:79`-`:82`) is concurrent work in
//! `openai_prepare.rs`; `errorBody`/`wrapError` live in `errors.rs` and
//! `replyModel` in `chat.rs`. This module carries only the remaining helper:
//! the first fields the chat route renders and samples with.

use crate::grammar::FIELDS as GRAMMAR_FIELDS;
use serde_json::{Map, Value};

/// The sampling-ish fields before the grammar fields (`openai.zig:110`).
pub const SAMPLING_FIELDS: [&str; 17] = [
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "presence_penalty",
    "frequency_penalty",
    "seed",
    "priority",
    "model",
    "draft",
    "thinking_budget",
    "ignore_eos",
    "return_token_ids",
    "return_progress",
    "stop",
    "grammar_budget",
    "deadline_s",
];

/// The body's sampling and grammar fields in upstream order.
///
/// Upstream: `copiedFields(cx, body)` (`openai.zig:108`) copies every listed
/// key present in `body` with `body.get(k)` — which, unlike `field`, keeps a
/// key whose value is null. Rust's `Value` owns its values, so the copy is a
/// clone and the allocator error cannot occur.
#[must_use]
pub fn copied_fields(body: &Value) -> Map<String, Value> {
    let mut sampling = Map::new();
    for key in SAMPLING_FIELDS.iter().chain(GRAMMAR_FIELDS.iter()) {
        if let Some(value) = body.get(*key) {
            sampling.insert((*key).to_owned(), value.clone());
        }
    }
    sampling
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Port-added: every sampling and grammar field is copied with its value,
    /// including a present null (upstream `body.get`), while unrelated chat
    /// fields (`messages`, `tools`, `stream`, `logprobs`) stay out.
    #[test]
    fn copied_fields_copies_the_sampling_and_grammar_fields() {
        let mut body = serde_json::Map::new();
        body.insert("temperature".into(), json!(0.25));
        body.insert("top_p".into(), json!(0.9));
        body.insert("top_k".into(), json!(40));
        body.insert("min_p".into(), json!(0.05));
        body.insert("presence_penalty".into(), json!(0.1));
        body.insert("frequency_penalty".into(), json!(-0.2));
        body.insert("seed".into(), json!(7));
        body.insert("priority".into(), json!(2));
        body.insert("model".into(), json!("served"));
        body.insert("draft".into(), json!(false));
        body.insert("thinking_budget".into(), json!(128));
        body.insert("ignore_eos".into(), json!(true));
        body.insert("return_token_ids".into(), json!(true));
        body.insert("return_progress".into(), json!(false));
        body.insert("stop".into(), json!(["END"]));
        body.insert("grammar_budget".into(), json!(64));
        body.insert("deadline_s".into(), json!(1.5));
        for key in GRAMMAR_FIELDS {
            body.insert(key.to_owned(), json!({"key": key}));
        }
        body.insert(
            "messages".into(),
            json!([{"role": "user", "content": "hi"}]),
        );
        body.insert("tools".into(), json!([]));
        body.insert("stream".into(), json!(true));
        body.insert("logprobs".into(), json!(true));

        let copied = copied_fields(&Value::Object(body));
        assert_eq!(copied.len(), SAMPLING_FIELDS.len() + GRAMMAR_FIELDS.len());
        for key in SAMPLING_FIELDS.iter().chain(GRAMMAR_FIELDS.iter()) {
            assert!(copied.contains_key(*key), "missing {key}");
        }
        assert_eq!(copied["temperature"], json!(0.25));
        assert_eq!(copied["presence_penalty"], json!(0.1));
        assert_eq!(copied["frequency_penalty"], json!(-0.2));
        assert_eq!(copied["return_token_ids"], json!(true));
        assert_eq!(copied["return_progress"], json!(false));
        assert_eq!(copied["grammar_budget"], json!(64));
        assert_eq!(copied["deadline_s"], json!(1.5));
        for key in GRAMMAR_FIELDS {
            assert_eq!(copied[key], json!({"key": key}));
        }
        for absent in ["messages", "tools", "stream", "logprobs"] {
            assert!(!copied.contains_key(absent), "copied {absent}");
        }
    }

    /// Port-added: a present null is copied (`body.get(k)`, not
    /// `body.field(k)`), absent keys are skipped, and a non-object body has
    /// no fields to copy.
    #[test]
    fn copied_fields_keeps_null_and_ignores_absent_keys_and_non_objects() {
        let body = json!({"temperature": null, "stop": null, "model": "m"});
        let copied = copied_fields(&body);
        assert_eq!(copied.len(), 3);
        assert_eq!(copied["temperature"], Value::Null);
        assert_eq!(copied["stop"], Value::Null);
        assert_eq!(copied["model"], json!("m"));
        assert!(!copied.contains_key("top_p"));

        assert!(copied_fields(&json!(null)).is_empty());
        assert!(copied_fields(&json!([1, 2, 3])).is_empty());
        assert!(copied_fields(&json!("text")).is_empty());
    }

    /// Port-added: the exact upstream order concatenates the sampling list
    /// with `grammar.fields`, with no duplicate names.
    #[test]
    fn field_order_is_sampling_then_grammar_without_duplicates() {
        let all: Vec<&str> = SAMPLING_FIELDS
            .iter()
            .chain(GRAMMAR_FIELDS.iter())
            .copied()
            .collect();
        assert_eq!(all.len(), 23);
        let mut sorted = all.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), all.len());
        assert_eq!(
            &all[17..],
            &[
                "response_format",
                "guided_json",
                "guided_regex",
                "guided_choice",
                "guided_grammar",
                "structured_outputs",
            ]
        );
    }
}
