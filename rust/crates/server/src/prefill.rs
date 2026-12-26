//! A reply that continues the final assistant message: the pure validation
//! and cut checks of `zig/src/server/prefill.zig` (136 lines).
//!
//! The route-level render/cut walk (`ids`, `prepare`, tokenizer re-encode
//! checks and the Messages prefill wiring) stays a documented gap; this
//! module carries the wording, the request validation (`asked`,
//! `continues`, `final`), the cut rule and `joined` with upstream's inline
//! `cut` test.

use serde_json::{Map, Value};

/// Written after the final message's text in a second render, to find where
/// the template puts that text.
///
/// Upstream: `prefill.zig:14  const probe`.
pub const PROBE: &str = "\u{2063}probe";

/// Upstream: `prefill.zig:16  pub const thinking_on`.
pub const THINKING_ON: &str = "this request enables thinking, and a reply that opens in a reasoning block cannot continue the final assistant message: leave thinking unset or send chat_template_kwargs {\"enable_thinking\": false} (on /v1/messages, no thinking or thinking {\"type\": \"disabled\"})";
/// Upstream: `prefill.zig:17  pub const rewritten`.
pub const REWRITTEN: &str = "this chat template does not end the final assistant message with its text as sent, so the reply cannot continue it";
/// Upstream: `prefill.zig:18  pub const calls`.
pub const CALLS: &str = "a final assistant message with tool calls cannot be continued: send its text alone";
/// Upstream: `prefill.zig:19  pub const not_assistant`.
pub const NOT_ASSISTANT: &str = "continue_final_message needs the last message to be an assistant message, which the reply continues";
/// Upstream: `prefill.zig:20  pub const with_generation`.
pub const WITH_GENERATION: &str = "continue_final_message needs add_generation_prompt false or unset: the reply continues the final message";
/// Upstream: `prefill.zig:21  pub const trailing`.
pub const TRAILING: &str = "final assistant content cannot end with trailing whitespace";

/// The final message's text, or the refusal naming why the conversation
/// cannot be continued.
///
/// Upstream: `prefill.zig:50  fn final`.
pub fn final_text(messages: &Value) -> Result<&str, String> {
    let list = messages.as_array().map(Vec::as_slice).unwrap_or(&[]);
    let Some(last) = list.last() else {
        return Err(NOT_ASSISTANT.into());
    };
    if last.get("role").and_then(Value::as_str) != Some("assistant") {
        return Err(NOT_ASSISTANT.into());
    }
    if last
        .get("tool_calls")
        .is_some_and(crate::pyrepr::truthy)
    {
        return Err(CALLS.into());
    }
    last.get("content")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            "the final assistant message's content must be text to be continued".into()
        })
}

/// A chat body's ``continue_final_message`` (``add_generation_prompt`` false
/// beside it): false when absent or false.
///
/// Upstream: `prefill.zig:24  pub fn asked`.
///
/// # Errors
/// The refusal wording for a non-boolean flag, a true generation prompt or
/// an invalid final message.
pub fn asked(body: &Value, messages: &Value) -> Result<bool, String> {
    let Some(flag) = body.get("continue_final_message") else {
        return Ok(false);
    };
    let Some(on) = flag.as_bool() else {
        return Err("continue_final_message must be a boolean".into());
    };
    if !on {
        return Ok(false);
    }
    if let Some(g) = body.get("add_generation_prompt") {
        if g.as_bool() != Some(false) {
            return Err(WITH_GENERATION.into());
        }
    }
    let _ = final_text(messages)?;
    Ok(true)
}

/// Whether a Messages conversation ends with the assistant's prefill, which
/// the reply continues, as Messages does.
///
/// Upstream: `prefill.zig:36  pub fn continues`.
///
/// # Errors
/// [`TRAILING`] when the final assistant text ends in whitespace.
pub fn continues(messages: &Value) -> Result<bool, String> {
    let list = messages.as_array().map(Vec::as_slice).unwrap_or(&[]);
    let Some(last) = list.last() else {
        return Ok(false);
    };
    if last.get("role").and_then(Value::as_str) != Some("assistant") {
        return Ok(false);
    }
    let mut text = String::new();
    match last.get("content") {
        Some(Value::String(s)) => text.push_str(s),
        Some(Value::Array(parts)) => {
            for part in parts {
                if let Some(s) = part.get("text").and_then(Value::as_str) {
                    text.push_str(s);
                }
            }
        }
        _ => {}
    }
    if crate::reply_text::py_rstrip(&text).len() != text.len() {
        return Err(TRAILING.into());
    }
    Ok(true)
}

/// Where the message's text ends in `whole`: the probe renders there, only
/// template text follows and the text ends. `template_tail` says whether
/// `whole[at..]` is template text (no request tokens follow).
///
/// Upstream: `prefill.zig:79  fn cut`.
#[must_use]
pub fn cut(whole: &str, marked: &str, text: &str, template_tail: bool) -> Option<usize> {
    let at = first_difference(whole.as_bytes(), marked.as_bytes())?;
    if marked.len() != whole.len() + PROBE.len() {
        return None;
    }
    if !marked.get(at..)?.starts_with(PROBE) {
        return None;
    }
    if marked.get(at + PROBE.len()..)? != &whole[at..] {
        return None;
    }
    if !template_tail {
        return None;
    }
    // a template may drop the leading whitespace, never the rest
    let kept = &whole[..at];
    if kept.ends_with(text) || kept.ends_with(crate::reply_text::py_lstrip(text)) {
        Some(at)
    } else {
        None
    }
}

fn first_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    let n = a.len().min(b.len());
    for i in 0..n {
        if a[i] != b[i] {
            return Some(i);
        }
    }
    if a.len() != b.len() {
        Some(n)
    } else {
        None
    }
}

/// The final message a continued reply extends in the next turn: its text,
/// then the reply's, as one assistant message.
///
/// Upstream: `prefill.zig:133  pub fn joined`.
#[must_use]
pub fn joined(final_message: &Value, reply: &Value) -> Value {
    let mut o: Map<String, Value> = final_message
        .as_object()
        .cloned()
        .unwrap_or_default();
    let content = format!(
        "{}{}",
        final_message
            .get("content")
            .and_then(Value::as_str)
            .unwrap_or(""),
        reply.get("content").and_then(Value::as_str).unwrap_or("")
    );
    o.insert("content".into(), Value::String(content));
    if let Some(calls) = reply.get("tool_calls") {
        o.insert("tool_calls".into(), calls.clone());
    }
    Value::Object(o)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Upstream: `prefill.zig:115`'s inline test "assistant prefill: the cut lies at the text's end, and a probe the template does not keep verbatim finds none".
    #[test]
    fn assistant_prefill_the_cut_lies_at_the_texts_end_and_a_probe_the_template_does_not_keep_verbatim_finds_none() {
        let whole = "<a>Sure<end>";
        let probe = PROBE;
        assert_eq!(
            cut(whole, &format!("<a>Sure{probe}<end>"), "Sure", true),
            Some(7)
        );
        assert_eq!(
            cut("<a>Sure", &format!("<a>Sure{probe}"), "\n Sure", true),
            Some(7)
        );
        assert_eq!(
            cut(whole, &format!("<a>SURE{probe}<end>"), "Sure", true),
            None
        );
        assert_eq!(
            cut(whole, &format!("<a>Sure {probe}<end>"), "Sure ", true),
            None
        );
        assert_eq!(cut(whole, whole, "Sure", true), None);
        assert_eq!(
            cut(whole, &format!("<a>Sure{probe}<end>"), "Shore", true),
            None
        );
        assert_eq!(
            cut(whole, &format!("<a>Sure{probe}<end>"), "Sure", false),
            None
        );
    }

    /// Upstream: `prefill_test.zig:159` / `188`'s validation outcomes: continuation flags and refusals.
    #[test]
    fn assistant_prefill_validation_names_why_the_final_message_cannot_be_continued() {
        let turns = json!([
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Sure: {"}
        ]);
        assert_eq!(asked(&json!({}), &turns), Ok(false));
        assert_eq!(
            asked(&json!({"continue_final_message": "yes"}), &turns),
            Err("continue_final_message must be a boolean".into())
        );
        assert_eq!(
            asked(
                &json!({"continue_final_message": true, "add_generation_prompt": true}),
                &turns
            ),
            Err(WITH_GENERATION.into())
        );
        assert_eq!(
            asked(&json!({"continue_final_message": true}), &turns),
            Ok(true)
        );
        let user_only = json!([{"role": "user", "content": "Hi"}]);
        assert_eq!(
            asked(&json!({"continue_final_message": true}), &user_only),
            Err(NOT_ASSISTANT.into())
        );
        let calls = json!([
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "look", "arguments": "{}"}}]}
        ]);
        assert_eq!(
            asked(&json!({"continue_final_message": true}), &calls),
            Err(CALLS.into())
        );
        assert_eq!(continues(&turns), Ok(true));
        let trailing = json!([
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Sure: "}
        ]);
        assert_eq!(continues(&trailing), Err(TRAILING.into()));
        let parts = json!([
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": [{"type": "text", "text": "Sure"}, {"type": "text", "text": "\n"}]}
        ]);
        assert_eq!(continues(&parts), Err(TRAILING.into()));
        assert_eq!(continues(&user_only), Ok(false));
    }

    /// Port-added: `joined` concatenates the continued message with the reply's text and keeps calls.
    #[test]
    fn assistant_prefill_joined_concatenates_text_and_keeps_reply_calls() {
        let final_message = json!({"role": "assistant", "content": "Sure: {"});
        let reply = json!({"content": " \"a\": 1}", "tool_calls": []});
        assert_eq!(
            joined(&final_message, &reply),
            json!({"role": "assistant", "content": "Sure: { \"a\": 1}", "tool_calls": []})
        );
    }
}

#[cfg(test)]
mod route_tests {
    use super::*;
    use axum::body::Body;
    use axum::http::{Request as HttpRequest, StatusCode};
    use serde_json::Value;
    use std::sync::{Arc, Mutex};
    use tower::util::ServiceExt;

    fn byte_tokenizer() -> tensorfold_core::Tokenizer {
        let mut cs: Vec<char> = Vec::with_capacity(256);
        let mut bs: Vec<u8> = Vec::with_capacity(256);
        for b in b'!'..=b'~' {
            bs.push(b);
        }
        for b in 0xA1..=0xACu8 {
            bs.push(b);
        }
        for b in 0xAE..=0xFFu8 {
            bs.push(b);
        }
        let mut n: u32 = 0;
        for b in 0u8..=255 {
            if bs.contains(&b) {
                cs.push(b as char);
            } else {
                bs.push(b);
                cs.push(char::from_u32(256 + n).unwrap());
                n += 1;
            }
        }
        let mut vocab = ahash::HashMap::<String, u32>::with_capacity_and_hasher(
            256,
            ahash::RandomState::default(),
        );
        for (b, c) in cs.iter().enumerate() {
            vocab.insert(c.to_string(), b as u32);
        }
        let bpe = tokenizers::models::bpe::BPE::builder()
            .vocab_and_merges(vocab, Vec::new())
            .build()
            .expect("the byte vocab builds");
        let mut inner = tokenizers::Tokenizer::new(bpe);
        inner.with_pre_tokenizer(Some(
            tokenizers::pre_tokenizers::byte_level::ByteLevel::new(false, false, false),
        ));
        inner.with_decoder(Some(
            tokenizers::pre_tokenizers::byte_level::ByteLevel::new(false, false, true),
        ));
        tensorfold_core::Tokenizer::for_tests(inner)
    }

    struct Capture {
        prompt: Arc<Mutex<Vec<u32>>>,
        reply: Vec<u32>,
    }

    impl tensorfold_engine::Engine for Capture {
        fn info(&self) -> tensorfold_engine::engine::Info {
            tensorfold_engine::engine::Info {
                context_window: 4096,
                reasoning: true,
                ..tensorfold_engine::engine::Info::default()
            }
        }
        fn submit(
            &self,
            id: tensorfold_engine::Id,
            request: Box<tensorfold_engine::request::Request<'static>>,
            mut sink: Box<dyn tensorfold_engine::engine::EventSink + Send>,
        ) -> Result<(), tensorfold_engine::engine::SubmitError> {
            *self.prompt.lock().unwrap() = request.prompt.to_vec();
            sink.event(id, tensorfold_engine::event::Event::Prefilled(0));
            if !self.reply.is_empty() {
                sink.event(id, tensorfold_engine::event::Event::Tokens(&self.reply));
            }
            sink.event(
                id,
                tensorfold_engine::event::Event::Finished(tensorfold_engine::event::Finished {
                    reason: tensorfold_engine::event::Reason::Stop,
                    stats: tensorfold_engine::event::Stats::default(),
                    message: String::new(),
                    failure_code: None,
                }),
            );
            Ok(())
        }
        fn cancel(&self, _id: tensorfold_engine::Id) {}
        fn status(&self, _s: &mut [u32]) -> tensorfold_engine::engine::Status {
            tensorfold_engine::engine::Status::default()
        }
        fn memory(&self, _r: bool) -> Option<tensorfold_engine::engine::Memory> {
            None
        }
    }

    fn fixture(tag: &str, reply_text: &str) -> (Arc<crate::AppState>, Arc<Mutex<Vec<u32>>>, std::path::PathBuf, tensorfold_core::Tokenizer) {
        let dir = std::env::temp_dir().join(format!(
            "tf-prefill-route-{tag}-{}-{}",
            std::process::id(),
            crate::clock::now_ns()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("chat_template.jinja"),
            "{% for m in messages %}<{{ m.role }}>{{ m.content }}{% endfor %}{% if add_generation_prompt %}<assistant>{% endif %}",
        )
        .unwrap();
        let tokenizer = byte_tokenizer();
        let template = tensorfold_core::ChatTemplate::open(&dir).unwrap();
        let text = Arc::new(crate::Text::read(byte_tokenizer(), template, vec![301]));
        let prompt = Arc::new(Mutex::new(Vec::new()));
        let engine: Arc<dyn tensorfold_engine::Engine> = Arc::new(Capture {
            prompt: Arc::clone(&prompt),
            reply: tokenizer.encode(reply_text),
        });
        let mut config = crate::Config::new("m".into());
        config.model_ids = vec!["m".into()];
        config.enable_thinking = false;
        config.use_drafts = false;
        let state = Arc::new(crate::AppState::new(config).with_engine(engine, text));
        (state, prompt, dir, tokenizer)
    }

    async fn post(state: Arc<crate::AppState>, path: &str, body: &str) -> (StatusCode, Value) {
        let app = crate::routes::router(state);
        let response = app
            .oneshot(
                HttpRequest::builder()
                    .method("POST")
                    .uri(path)
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = response.status();
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX).await.unwrap();
        (status, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
    }

    /// Upstream: `prefill_test.zig:149  test "assistant prefill: chat completions continue the final message only with continue_final_message"` (the continuation prompt and reply).
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn assistant_prefill_chat_completions_continue_the_final_message_only_with_continue_final_message() {
        let continuation = " \"a\": 1}";
        let turns = r#"[{"role":"user","content":"Hi"},{"role":"assistant","content":"Sure: {"}]"#;
        let (state, prompt, dir, tokenizer) = fixture("chat", continuation);
        let prefill_ids = tokenizer.encode("<user>Hi<assistant>Sure: {");
        let new_turn = tokenizer.encode("<user>Hi<assistant>Sure: {<assistant>");
        let cases = [
            ("", &new_turn),
            (",\"add_generation_prompt\":false", &new_turn),
            (",\"continue_final_message\":false", &new_turn),
            (",\"continue_final_message\":true", &prefill_ids),
            (",\"continue_final_message\":true,\"add_generation_prompt\":false", &prefill_ids),
        ];
        for (extra, want) in cases {
            let body = format!(
                "{{\"model\":\"m\",\"max_tokens\":16,\"messages\":{turns},\"chat_template_kwargs\":{{\"enable_thinking\":false}}{extra}}}"
            );
            let (status, reply) = post(Arc::clone(&state), "/v1/chat/completions", &body).await;
            assert_eq!(status, StatusCode::OK, "{reply}");
            assert_eq!(&*prompt.lock().unwrap(), want, "{extra}");
            assert_eq!(reply["choices"][0]["message"]["content"], continuation);
            assert_eq!(reply["usage"]["prompt_tokens"], want.len());
        }
        // Messages translates the continuing conversation and its count uses
        // the same prompt (anthropic_translate.zig:223, anthropic.zig:52).
        let messages = r#"{"model":"m","max_tokens":16,"messages":[{"role":"user","content":"Hi"},{"role":"assistant","content":"Sure: {"}]}"#;
        let (status, reply) = post(Arc::clone(&state), "/v1/messages", messages).await;
        assert_eq!(status, StatusCode::OK, "{reply}");
        assert_eq!(&*prompt.lock().unwrap(), &prefill_ids);
        assert_eq!(reply["content"][0]["text"], continuation);
        let (status, counted) = post(Arc::clone(&state), "/v1/messages/count_tokens", messages).await;
        assert_eq!(status, StatusCode::OK, "{counted}");
        assert_eq!(counted["input_tokens"], prefill_ids.len());
        let _ = std::fs::remove_dir_all(dir);
    }

    /// Upstream: `prefill_test.zig:181  test "assistant prefill: refusals name why the final message cannot be continued, before the engine sees it"` (the chat refusals).
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn assistant_prefill_refusals_name_why_before_the_engine_sees_it() {
        let (state, prompt, dir, _tokenizer) = fixture("refuse", "x");
        let flag = r#""continue_final_message":true"#;
        let off = r#""chat_template_kwargs":{"enable_thinking":false}"#;
        let cases = [
            (
                format!(r#"{{"model":"m","max_tokens":16,"messages":[{{"role":"user","content":"Hi"}}],{flag},{off}}}"#),
                NOT_ASSISTANT,
            ),
            (
                format!(r#"{{"model":"m","max_tokens":16,"messages":[{{"role":"user","content":"Hi"}},{{"role":"assistant","content":"Sure: {{"}}],{flag},"add_generation_prompt":true,{off}}}"#),
                WITH_GENERATION,
            ),
            (
                format!(r#"{{"model":"m","max_tokens":16,"messages":[{{"role":"user","content":"Hi"}},{{"role":"assistant","content":"Sure: {{"}}],"continue_final_message":"yes",{off}}}"#),
                "continue_final_message must be a boolean",
            ),
            (
                format!(r#"{{"model":"m","max_tokens":16,"messages":[{{"role":"user","content":"Hi"}},{{"role":"assistant","content":" "}}],{flag},{off}}}"#),
                TRAILING,
            ),
            (
                format!(r#"{{"model":"m","max_tokens":16,"messages":[{{"role":"user","content":"Hi"}},{{"role":"assistant","content":"","tool_calls":[{{"id":"c1","type":"function","function":{{"name":"look","arguments":"{{}}"}}}}]}}],{flag},{off}}}"#),
                CALLS,
            ),
            (
                format!(r#"{{"model":"m","max_tokens":16,"messages":[{{"role":"user","content":"Hi"}},{{"role":"assistant","content":"Sure: {{"}}],{flag},"chat_template_kwargs":{{"enable_thinking":true}}}}"#),
                THINKING_ON,
            ),
        ];
        for (body, message) in cases {
            let (status, reply) = post(Arc::clone(&state), "/v1/chat/completions", &body).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body}: {reply}");
            assert_eq!(reply["error"]["message"], message, "{body}");
        }
        assert!(prompt.lock().unwrap().is_empty());
        let _ = std::fs::remove_dir_all(dir);
    }
}
