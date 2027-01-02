//! Keyed tool-call ids through the production chat whole/stream routes and
//! choice fans: `tool_parse`/`tool_stream` mint placeholder ids which the
//! attachment and stream bridge renumber with `ids::Calls` (`openai_calls`).
//!
//! Mirrors the chat-route half of `zig/src/server/tool_call_ids_test.zig:206`
//! ("a replayed request names its tool calls as before, and its stream names
//! them as its whole reply does") and `:242` ("a chat reply's call ids are the
//! request's own derivation, call_ and 24 hex digits"), adapted to the axum
//! route, byte tokenizer and in-process engine; the choice-fan id walk is
//! port-added over `choices_test.zig:267`'s production path.

use crate::ids::{Calls, Key, TEST_KEY_TEXT};
use crate::state::{AppState, Text};
use axum::body::Body;
use axum::http::Request;
use serde_json::{Value, json};
use std::sync::Arc;
use tensorfold_engine::engine::{EventSink, Info, Status, SubmitError};
use tensorfold_engine::event::{Event, Finished, Reason, Stats};
use tensorfold_engine::request::Request as EngineRequest;
use tensorfold_engine::{Engine, Id};
use tower::util::ServiceExt as _;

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
    let mut vocab =
        ahash::HashMap::<String, u32>::with_capacity_and_hasher(256, ahash::RandomState::default());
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

fn template_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "tf-call-ids-{}-{}-{}",
        tag,
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn xml_reply(text: &str) -> Vec<u32> {
    text.bytes().map(u32::from).collect()
}

struct ReplyEngine {
    tokens: Vec<u32>,
}

impl Engine for ReplyEngine {
    fn info(&self) -> Info {
        Info {
            context_window: 4096,
            ..Info::default()
        }
    }
    fn submit(
        &self,
        id: Id,
        _request: Box<EngineRequest<'static>>,
        mut sink: Box<dyn EventSink + Send>,
    ) -> Result<(), SubmitError> {
        sink.event(id, Event::Prefilled(0));
        sink.event(id, Event::Tokens(&self.tokens));
        sink.event(
            id,
            Event::Finished(Finished {
                reason: Reason::Stop,
                stats: Stats::default(),
                message: String::new(),
                failure_code: None,
            }),
        );
        Ok(())
    }
    fn cancel(&self, _id: Id) {}
    fn status(&self, _tokens: &mut [u32]) -> Status {
        Status::default()
    }
    fn memory(&self, _reset_peak: bool) -> Option<tensorfold_engine::engine::Memory> {
        None
    }
}

fn make_state(tag: &str, tokens: &str) -> Arc<AppState> {
    let dir = template_dir(tag);
    std::fs::write(
        dir.join("chat_template.jinja"),
        "{% for m in messages %}{{ m['role'] }}:{{ m['content'] }}\n{% endfor %}{% if add_generation_prompt %}>{% endif %}",
    )
    .unwrap();
    let template = tensorfold_core::ChatTemplate::open(&dir).expect("the template");
    let text = Arc::new(Text::read(byte_tokenizer(), template, vec![]));
    let mut config = crate::Config::new("test-model".into());
    config.model_ids = vec!["test-model".into()];
    config.enable_thinking = false;
    config.use_drafts = false;
    let engine: Arc<dyn Engine> = Arc::new(ReplyEngine {
        tokens: xml_reply(tokens),
    });
    Arc::new(
        AppState::new(config)
            .with_tool_ids(Key::of(TEST_KEY_TEXT.as_bytes()))
            .with_engine(engine, text),
    )
}

async fn post_raw(state: Arc<AppState>, body: &Value) -> (u16, Vec<u8>) {
    let app = crate::routes::router(state);
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(serde_json::to_vec(body).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status().as_u16();
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    (status, bytes.to_vec())
}

/// Each JSON value `"prefix` + `n` lowercase hex + `"` in `bytes` once, first
/// seen first (upstream `tool_call_ids_test.zig:154 idsIn`).
fn ids_in(bytes: &[u8], prefix: &str, n: usize) -> Vec<String> {
    let text = String::from_utf8_lossy(bytes);
    let quoted = format!("\"{prefix}");
    let mut out = Vec::new();
    let mut at = 0;
    while let Some(rel) = text[at..].find(&quoted) {
        let q = at + rel;
        at = q + 1;
        let before = text[..q].trim_end_matches(' ');
        if !before.ends_with(':') {
            continue;
        }
        let start = q + 1;
        let end = start + prefix.len() + n;
        if end + 1 > text.len() {
            continue;
        }
        let id = &text[start..end];
        let digits = &id[prefix.len()..];
        if !digits
            .bytes()
            .all(|ch| ch.is_ascii_digit() || (b'a'..=b'f').contains(&ch))
        {
            continue;
        }
        if text.as_bytes().get(end) != Some(&b'"') {
            continue;
        }
        let id = id.to_string();
        if !out.contains(&id) {
            out.push(id);
        }
    }
    out
}

const XML_TWO_CALLS: &str = "<tool_call>\n<function=lookup>\n<parameter=q>\na\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=lookup>\n<parameter=q>\nb\n</parameter>\n</function>\n</tool_call>";

fn tools() -> Value {
    json!([{
        "type": "function",
        "function": {
            "name": "lookup",
            "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}
        }
    }])
}

fn chat_request(word: &str, stream: bool) -> Value {
    json!({
        "model": "test-model",
        "max_tokens": 200,
        "messages": [{"role": "user", "content": word}],
        "tools": tools(),
        "stream": stream,
    })
}

/// Mirrors `tool_call_ids_test.zig:206` (chat route) and `:242`: a replay
/// names its calls again, and the stream names them as the whole reply does.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn chat_replay_and_stream_use_the_derived_keyed_call_ids() {
    let state = make_state("chat-route", XML_TWO_CALLS);
    let body = chat_request("x", false);
    let key = Key::of(TEST_KEY_TEXT.as_bytes());
    let mut expected = Calls::new(&key, body.clone());
    let (status, whole) = post_raw(state.clone(), &body).await;
    assert_eq!(status, 200);
    let whole_ids = ids_in(&whole, "call_", 24);
    assert_eq!(whole_ids.len(), 2, "{whole:?}");
    for (i, id) in whole_ids.iter().enumerate() {
        assert_eq!(*id, expected.id(0, i as u64));
    }
    // a replay names its calls as before.
    let (_, replay) = post_raw(state.clone(), &body).await;
    assert_eq!(ids_in(&replay, "call_", 24), whole_ids);
    // the stream names them as its whole reply does, twice.
    let stream_body = chat_request("x", true);
    let (status, streamed) = post_raw(state.clone(), &stream_body).await;
    assert_eq!(status, 200);
    assert_eq!(ids_in(&streamed, "call_", 24), whole_ids, "{streamed:?}");
    let (_, streamed_again) = post_raw(state.clone(), &stream_body).await;
    assert_eq!(ids_in(&streamed_again, "call_", 24), whole_ids);
    assert_eq!(
        ids_in(&streamed, "call_", 24),
        ids_in(&streamed_again, "call_", 24)
    );

    // a different request has different ids.
    let other_body = chat_request("y", false);
    let (_, other) = post_raw(state.clone(), &other_body).await;
    let other_ids = ids_in(&other, "call_", 24);
    assert_eq!(other_ids.len(), 2);
    for x in &whole_ids {
        for y in &other_ids {
            assert_ne!(x, y);
        }
    }
    // the two calls in one reply have different ids.
    assert_ne!(whole_ids[0], whole_ids[1]);
}

/// Port-added: a chat choice fan numbers each choice's calls under that
/// choice's index, whole and streamed (`openai_calls.numbered`/`streamed`
/// with `plan.input.choice`).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn choice_fan_whole_and_streamed_call_ids_are_choice_specific() {
    let state = make_state("choices", XML_TWO_CALLS);
    let key = Key::of(TEST_KEY_TEXT.as_bytes());
    let mut body = chat_request("x", false);
    body["n"] = json!(2);
    let mut expected = Calls::new(&key, body.clone());
    let (status, whole) = post_raw(state.clone(), &body).await;
    assert_eq!(status, 200);
    let value: Value = serde_json::from_slice(&whole).unwrap();
    let choices = value["choices"].as_array().unwrap();
    assert_eq!(choices.len(), 2);
    for (choice, c) in choices.iter().enumerate() {
        let calls = c["message"]["tool_calls"].as_array().unwrap();
        assert_eq!(calls.len(), 2);
        for (i, call) in calls.iter().enumerate() {
            assert_eq!(
                call["id"].as_str().unwrap(),
                expected.id(choice as u32, i as u64)
            );
        }
    }
    // streamed fan: each choice's opening deltas carry its own keyed ids.
    body["stream"] = json!(true);
    let mut expected = Calls::new(&key, body.clone());
    let (status, streamed) = post_raw(state, &body).await;
    assert_eq!(status, 200);
    let text = String::from_utf8_lossy(&streamed);
    let mut seen: Vec<Vec<Option<String>>> = vec![Vec::new(), Vec::new()];
    for line in text.lines() {
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        if data == "[DONE]" {
            continue;
        }
        let event: Value = serde_json::from_str(data).unwrap();
        let Some(list) = event["choices"].as_array() else {
            continue;
        };
        for choice in list {
            let idx = choice["index"].as_u64().unwrap_or(0) as usize;
            let Some(calls) = choice["delta"]["tool_calls"].as_array() else {
                continue;
            };
            for call in calls {
                if let Some(id) = call["id"].as_str() {
                    let at = call["index"].as_u64().unwrap() as usize;
                    while seen[idx].len() <= at {
                        seen[idx].push(None);
                    }
                    if seen[idx][at].is_none() {
                        seen[idx][at] = Some(id.to_string());
                    }
                }
            }
        }
    }
    for (choice, ids) in seen.iter().enumerate() {
        assert_eq!(ids.len(), 2, "choice {choice}: {ids:?}");
        for (i, id) in ids.iter().enumerate() {
            assert_eq!(
                id.as_deref(),
                Some(expected.id(choice as u32, i as u64).as_str())
            );
        }
    }
}
