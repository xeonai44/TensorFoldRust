//! Retained prose and kept-call accounting on the chat route (whole and
//! streamed), from `zig/src/server/late_system_retained_test.zig` and the
//! whole-reply cases of `zig/src/server/late_system_test.zig`.

use crate::auth::Auth;
use crate::Config;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use serde_json::{json, Value};
use std::sync::Arc;
use tensorfold_engine::event::{Event, Reason, Stats};
use tower::util::ServiceExt as _;

fn byte_tokenizer() -> tensorfold_core::Tokenizer {
    // the GPT-2 bytes_char table as the whole vocab, no merges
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
    inner.with_pre_tokenizer(Some(tokenizers::pre_tokenizers::byte_level::ByteLevel::new(
        false, false, false,
    )));
    inner.with_decoder(Some(tokenizers::pre_tokenizers::byte_level::ByteLevel::new(
        false, false, true,
    )));
    tensorfold_core::Tokenizer::for_tests(inner)
}

fn fixture_dir(tag: &str) -> std::path::PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "tf-late-system-{}-{}-{}",
        tag,
        std::process::id(),
        n
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("chat_template.jinja"),
        "{% for m in messages %}{% if loop.first or m['role'] != 'system' %}[{{ m['role'] }}]{{ m['content'] }}\n{% endif %}{% endfor %}",
    )
    .unwrap();
    dir
}

/// The engine that replies the given bytes, one token an event.
struct ReplyEngine {
    reply: Vec<u8>,
}

impl tensorfold_engine::Engine for ReplyEngine {
    fn info(&self) -> tensorfold_engine::engine::Info {
        tensorfold_engine::engine::Info {
            context_window: 4096,
            ..tensorfold_engine::engine::Info::default()
        }
    }

    fn submit(
        &self,
        id: tensorfold_engine::Id,
        _request: Box<tensorfold_engine::request::Request<'static>>,
        mut sink: Box<dyn tensorfold_engine::engine::EventSink + Send>,
    ) -> Result<(), tensorfold_engine::engine::SubmitError> {
        sink.event(id, Event::Prefilled(0));
        for b in &self.reply {
            sink.event(id, Event::Tokens(&[*b as u32]));
        }
        sink.event(
            id,
            Event::Finished(tensorfold_engine::event::Finished {
                reason: Reason::Stop,
                stats: Stats::default(),
                message: String::new(),
                failure_code: None,
            }),
        );
        Ok(())
    }

    fn cancel(&self, _id: tensorfold_engine::Id) {}

    fn status(&self, _stream_tokens: &mut [u32]) -> tensorfold_engine::engine::Status {
        tensorfold_engine::engine::Status::default()
    }

    fn memory(&self, _reset_peak: bool) -> Option<tensorfold_engine::engine::Memory> {
        None
    }
}

fn state_with_reply(reply: &str, tag: &str) -> Arc<crate::AppState> {
    let template =
        tensorfold_core::ChatTemplate::open(&fixture_dir(tag)).expect("the fixture template");
    let text = Arc::new(crate::Text::read(
        byte_tokenizer(),
        template,
        vec![301],
    ));
    let mut config = Config::new("m".to_string());
    config.enable_thinking = false;
    config.use_drafts = false;
    let engine = Arc::new(ReplyEngine {
        reply: reply.as_bytes().to_vec(),
    });
    Arc::new(crate::AppState::new(config).with_engine(engine, text).with_auth(Auth::open()))
}

const PROSE_CALL: &str = "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"a\"}}</tool_call>";
const PROSE_REPLY: &str = "Before.\n<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"a\"}}</tool_call>\nAfter.";
const RETAINED_PROSE: &str = "Before.\n\nAfter.";
const CHAT_TOOLS: &str =
    "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"lookup\",\"parameters\":{\"type\":\"object\"}}}]";
fn prose_chat() -> String {
    format!(
        "{{\"model\":\"m\",\"max_tokens\":256,\"messages\":[{{\"role\":\"user\",\"content\":\"go\"}}],{CHAT_TOOLS}}}"
    )
}

async fn post(state: Arc<crate::AppState>, path: &str, body: &Value) -> (StatusCode, Value) {
    let response = crate::routes::router(state)
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(path)
                .header("content-type", "application/json")
                .body(Body::from(serde_json::to_vec(body).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    let value = serde_json::from_slice(&bytes)
        .unwrap_or_else(|_| Value::String(String::from_utf8_lossy(&bytes).into()));
    (status, value)
}

/// One streamed reply's chunks parsed as JSON (ignoring [DONE]).
async fn post_stream(state: Arc<crate::AppState>, path: &str, body: &Value) -> Vec<Value> {
    let response = crate::routes::router(state)
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(path)
                .header("content-type", "application/json")
                .body(Body::from(serde_json::to_vec(body).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    let text = String::from_utf8_lossy(&bytes);
    text.lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .map(|d| serde_json::from_str(d).expect("a JSON chunk"))
        .collect()
}

/// Upstream `late_system_retained_test.zig:119`: a stream ends with a call to
/// a tool the request did not offer as text, as the whole reply keeps it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stream_ends_with_a_call_to_a_tool_the_request_did_not_offer_as_text_as_the_whole_reply_keeps_it()
{
    let reply = "Checking the vault.\n<tool_call>\n<function=vault_list>\n<parameter=path>\nimported/\n</parameter>\n</function>\n</tool_call>";
    let state = state_with_reply(reply, "retained-unoffered");
    let whole = post(
        state.clone(),
        "/v1/chat/completions",
        &serde_json::from_str(&prose_chat()).unwrap(),
    )
    .await;
    assert_eq!(whole.0, StatusCode::OK);
    let message = &whole.1["choices"][0]["message"];
    assert!(message["tool_calls"].is_null(), "{whole:?}");
    assert_eq!(message["content"], reply);
    let mut body: Value = serde_json::from_str(&prose_chat()).unwrap();
    body["stream"] = json!(true);
    let chunks = post_stream(state, "/v1/chat/completions", &body).await;
    let mut prose = String::new();
    let mut finish = String::new();
    for chunk in &chunks {
        let Some(choice) = chunk["choices"].get(0) else {
            continue;
        };
        let delta = &choice["delta"];
        assert!(delta["tool_calls"].is_null(), "{delta}");
        if let Some(s) = delta["content"].as_str() {
            prose.push_str(s);
        }
        if let Some(f) = choice["finish_reason"].as_str() {
            finish = f.to_string();
        }
    }
    assert_eq!(finish, "stop");
    assert_eq!(prose.trim_matches([' ', '\n']), message["content"].as_str().unwrap());
}

fn lookup_reply() -> String {
    "<tool_call>{\"name\":\"lookup\",\"arguments\":{}}</tool_call>".to_string()
}
fn vault_reply() -> String {
    "<tool_call>{\"name\":\"vault_list\",\"arguments\":{}}</tool_call>".to_string()
}

fn stream_summary(chunks: &[Value]) -> (String, String, String, usize, usize, bool, String, Option<Value>) {
    // (prose, names, arguments, calls, finishes, role_seen, reasoning, kept)
    let mut prose = String::new();
    let mut names = String::new();
    let mut arguments = String::new();
    let mut calls = 0usize;
    let mut finishes = 0usize;
    let mut role_seen = false;
    let mut reasoning = String::new();
    let mut kept = None;
    for chunk in chunks {
        if let Some(k) = chunk.get("tensorfold").and_then(|t| t.get("kept_tool_calls")) {
            assert!(kept.is_none(), "kept_tool_calls appears once");
            assert!(
                chunk["choices"][0]["finish_reason"].is_string(),
                "kept_tool_calls rides the finish chunk"
            );
            kept = Some(k.clone());
        }
        let Some(choice) = chunk["choices"].get(0) else {
            continue;
        };
        if choice["finish_reason"].is_string() {
            finishes += 1;
        }
        let delta = &choice["delta"];
        if let Some(s) = delta["content"].as_str() {
            prose.push_str(s);
        }
        if let Some(r) = delta["role"].as_str() {
            assert_eq!(r, "assistant");
            role_seen = true;
        }
        if let Some(s) = delta["reasoning_content"].as_str() {
            reasoning.push_str(s);
        }
        if let Some(tc) = delta["tool_calls"].as_array() {
            for call in tc {
                assert_eq!(call["index"], 0);
                if let Some(id) = call["id"].as_str() {
                    assert!(!id.is_empty());
                    assert_eq!(call["type"], "function");
                    calls += 1;
                }
                let f = &call["function"];
                if let Some(n) = f["name"].as_str() {
                    names.push_str(n);
                }
                if let Some(a) = f["arguments"].as_str() {
                    arguments.push_str(a);
                }
            }
        }
    }
    (prose, names, arguments, calls, finishes, role_seen, reasoning, kept)
}

/// Upstream `late_system_retained_test.zig:102`'s walk: the whole reply and
/// the stream must agree on prose, calls and kept-call accounting.
async fn expect_stream_matches_whole_options(
    reply: &str,
    expected_call_count: Option<usize>,
    thinking: bool,
    expected_content: Option<&str>,
) -> Value {
    let template = tensorfold_core::ChatTemplate::open(&fixture_dir("replay")).unwrap();
    let text = Arc::new(crate::Text::read(byte_tokenizer(), template, vec![301]));
    let mut config = Config::new("m".to_string());
    config.enable_thinking = thinking;
    config.use_drafts = false;
    let engine = Arc::new(ReplyEngine {
        reply: reply.as_bytes().to_vec(),
    });
    let state = Arc::new(crate::AppState::new(config).with_engine(engine, text).with_auth(Auth::open()));
    let body: Value = serde_json::from_str(&prose_chat()).unwrap();
    let whole = post(state.clone(), "/v1/chat/completions", &body).await;
    assert_eq!(whole.0, StatusCode::OK);
    let message = &whole.1["choices"][0]["message"];
    let expected_calls = message["tool_calls"].as_array().cloned().unwrap_or_default();
    if let Some(count) = expected_call_count {
        assert_eq!(expected_calls.len(), count, "{message}");
    }
    if let Some(content) = expected_content {
        assert_eq!(message["content"].as_str().unwrap_or(""), content, "{message}");
    }
    let mut stream_body = body.clone();
    stream_body["stream"] = json!(true);
    let chunks = post_stream(state, "/v1/chat/completions", &stream_body).await;
    let (prose, names, arguments, calls, finishes, role_seen, reasoning, kept) =
        stream_summary(&chunks);
    if expected_content.is_some() && !prose.is_empty() {
        assert!(role_seen, "content comes after the role");
    }
    assert_eq!(calls, expected_calls.len(), "{chunks:?}");
    assert_eq!(finishes, 1);
    let expected_name = expected_calls
        .first()
        .and_then(|c| c["function"]["name"].as_str())
        .unwrap_or("");
    assert_eq!(names, expected_name);
    let expected_args = expected_calls
        .first()
        .and_then(|c| c["function"]["arguments"].as_str())
        .unwrap_or("");
    assert_eq!(arguments, expected_args);
    assert_eq!(prose, message["content"].as_str().unwrap_or(""), "{chunks:?}");
    if thinking {
        assert_eq!(reasoning, "Plan.");
    }
    let whole_kept = whole.1["tensorfold"].get("kept_tool_calls").cloned();
    assert_eq!(kept, whole_kept, "{whole:?} vs {chunks:?}");
    // stats for the caller
    json!({"whole": whole.1, "kept": kept})
}

/// Stream replay retains the unoffered envelope after an offered call.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stream_replay_retains_the_unoffered_envelope_after_an_offered_call() {
    expect_stream_matches_whole_options(
        &format!("Checking.{}", lookup_reply() + &vault_reply()),
        None,
        false,
        None,
    )
    .await;
}

/// Stream retained envelope preserves the leading newline.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stream_retained_envelope_preserves_the_leading_newline() {
    expect_stream_matches_whole_options(&format!("\nChecking.{}", vault_reply()), None, false, None)
        .await;
}

/// Stream retained envelope precedes later prose with the leading newline.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stream_retained_envelope_precedes_later_prose_with_the_leading_newline() {
    expect_stream_matches_whole_options(
        &format!("\nChecking.{}Tail.", vault_reply()),
        None,
        false,
        None,
    )
    .await;
}

/// Stream replays an offered call once before retained envelopes and later prose.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stream_replays_an_offered_call_once_before_retained_envelopes_and_later_prose() {
    expect_stream_matches_whole_options(
        &format!(
            "Checking.{}{}Tail.",
            lookup_reply(),
            vault_reply()
        ),
        None,
        false,
        None,
    )
    .await;
    expect_stream_matches_whole_options(
        &format!(
            "Checking.{}<tool_call>{{invalid}}</tool_call>Tail.",
            lookup_reply()
        ),
        None,
        false,
        None,
    )
    .await;
}

/// Stream replay with leading whitespace retains malformed envelope and later prose.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stream_replay_with_leading_whitespace_retains_malformed_envelope_and_later_prose() {
    expect_stream_matches_whole_options(
        &format!(
            "\nChecking.{}<tool_call>{{invalid}}</tool_call>Tail.",
            lookup_reply()
        ),
        Some(1),
        false,
        None,
    )
    .await;
}

/// Stream retains a malformed closed envelope with whitespace and later prose.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stream_retains_a_malformed_closed_envelope_with_whitespace_and_later_prose() {
    expect_stream_matches_whole_options(" \n\t<tool_call>{invalid}</tool_call>Tail.", None, false, None)
        .await;
}

/// Stream without accepted calls preserves a space after streamed reasoning.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stream_without_accepted_calls_preserves_a_space_after_streamed_reasoning() {
    expect_stream_matches_whole_options("Plan.</think> ", Some(0), true, Some(" ")).await;
}

/// Stream retains an unoffered closed envelope promoted from unclosed reasoning.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stream_retains_an_unoffered_closed_envelope_promoted_from_unclosed_reasoning() {
    let content = "<tool_call>{\"name\": \"other\", \"arguments\": {}}</tool_call> done";
    expect_stream_matches_whole_options(
        &format!("Plan.{content}"),
        Some(0),
        true,
        Some(content),
    )
    .await;
}

/// Stream without accepted calls sends the role before deferred leading-whitespace prose.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stream_without_accepted_calls_sends_the_role_before_deferred_leading_whitespace_prose() {
    expect_stream_matches_whole_options("\nPlain prose", Some(0), false, Some("\nPlain prose")).await;
}

/// Stream content and tool calls occur exactly once across all chunks.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stream_content_and_tool_calls_occur_exactly_once_across_all_chunks() {
    expect_stream_matches_whole_options(&lookup_reply(), None, false, None).await;
    expect_stream_matches_whole_options(
        &format!("Checking.{}{}", lookup_reply(), vault_reply()),
        None,
        false,
        None,
    )
    .await;
    expect_stream_matches_whole_options(&format!("\nChecking.{}", vault_reply()), None, false, None)
        .await;
}

fn expect_counts(kept: &Value, unoffered: usize, malformed: usize, names: &[&str]) {
    assert_eq!(kept["unoffered"], json!(unoffered), "{kept}");
    assert_eq!(kept["malformed"], json!(malformed), "{kept}");
    if names.is_empty() {
        assert!(kept.get("unoffered_names").is_none(), "{kept}");
        return;
    }
    let got: Vec<&str> = kept["unoffered_names"]
        .as_array()
        .expect("names")
        .iter()
        .map(|v| v.as_str().expect("string"))
        .collect();
    assert_eq!(got, names, "{kept}");
}

async fn expect_kept(body: &Value, reply: &str, unoffered: usize, malformed: usize, names: &[&str]) {
    let state = state_with_reply(reply, "kept");
    let whole = post(state.clone(), "/v1/chat/completions", body).await;
    assert_eq!(whole.0, StatusCode::OK);
    expect_counts(
        &whole.1["tensorfold"]["kept_tool_calls"],
        unoffered,
        malformed,
        names,
    );
    let mut stream_body = body.clone();
    stream_body["stream"] = json!(true);
    let chunks = post_stream(state, "/v1/chat/completions", &stream_body).await;
    let (_, _, _, _, finishes, _, _, kept) = stream_summary(&chunks);
    assert_eq!(finishes, 1);
    expect_counts(&kept.expect("kept_tool_calls on the finish chunk"), unoffered, malformed, names);
}

/// Tool visibility HTTP: kept calls split into unoffered and malformed on whole replies and streams.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tool_visibility_http_kept_calls_split_into_unoffered_and_malformed_on_whole_replies_and_streams()
{
    let body: Value = serde_json::from_str(&prose_chat()).unwrap();
    let malformed = "<tool_call>{\"arguments\":{}}</tool_call>";
    expect_kept(&body, &vault_reply(), 1, 0, &["vault_list"]).await;
    expect_kept(&body, malformed, 0, 1, &[]).await;
    expect_kept(
        &body,
        &format!("{}\n{}", vault_reply(), malformed),
        1,
        1,
        &["vault_list"],
    )
    .await;
}

/// Tool visibility HTTP: a clean reply has no kept-call fields.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tool_visibility_http_a_clean_reply_has_no_kept_call_fields() {
    let state = state_with_reply("hi", "kept-clean");
    let body: Value = serde_json::from_str(&prose_chat()).unwrap();
    let whole = post(state.clone(), "/v1/chat/completions", &body).await;
    assert_eq!(whole.0, StatusCode::OK);
    assert!(whole.1["tensorfold"].get("kept_tool_calls").is_none(), "{whole:?}");
    let mut stream_body = body;
    stream_body["stream"] = json!(true);
    let chunks = post_stream(state, "/v1/chat/completions", &stream_body).await;
    for chunk in &chunks {
        if let Some(tf) = chunk.get("tensorfold") {
            assert!(tf.get("kept_tool_calls").is_none(), "{chunk}");
        }
    }
}

/// Tool visibility HTTP: kept-call names cap at eight and 64 bytes.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tool_visibility_http_kept_call_names_cap_at_eight_and_64_bytes() {
    let long_name = format!("unknown_{}", "a".repeat(100));
    let cut = "unknown_".to_string() + &"a".repeat(56);
    let mut reply = String::new();
    reply.push_str(&format!(
        "<tool_call>{{\"name\":\"{long_name}\",\"arguments\":{{}}}}</tool_call>\n"
    ));
    for i in 0..9 {
        reply.push_str(&format!(
            "<tool_call>{{\"name\":\"tool_{i}\",\"arguments\":{{}}}}</tool_call>\n"
        ));
    }
    let mut body: Value = serde_json::from_str(&prose_chat()).unwrap();
    body["max_tokens"] = json!(2048);
    let expected = [
        cut.as_str(),
        "tool_0",
        "tool_1",
        "tool_2",
        "tool_3",
        "tool_4",
        "tool_5",
        "tool_6",
    ];
    expect_kept(&body, &reply, 10, 0, &expected).await;
}

/// Tool visibility HTTP: metrics count kept unoffered and malformed calls.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tool_visibility_http_metrics_count_kept_unoffered_and_malformed_calls() {
    let state = state_with_reply(&vault_reply(), "kept-metrics");
    let body: Value = serde_json::from_str(&prose_chat()).unwrap();
    let first = post(state.clone(), "/v1/chat/completions", &body).await;
    assert_eq!(first.0, StatusCode::OK);
    let malformed_state = state_with_reply("<tool_call>{\"arguments\":{}}</tool_call>", "kept-metrics2");
    let second = post(malformed_state.clone(), "/v1/chat/completions", &body).await;
    assert_eq!(second.0, StatusCode::OK);
    for s in [&state, &malformed_state] {
        let body = s.metrics.render(None, 0);
        if Arc::ptr_eq(s, &state) {
            assert!(body.contains("kept_tool_calls_unoffered_total 1"), "{body}");
            assert!(body.contains("kept_tool_calls_malformed_total 0"), "{body}");
        } else {
            assert!(body.contains("kept_tool_calls_malformed_total 1"), "{body}");
        }
    }
}

/// Single-call whole replies retain prose and tool-only replies still have null content.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn single_call_whole_replies_retain_prose_and_tool_only_replies_still_have_null_content() {
    let mut body: Value = serde_json::from_str(&prose_chat()).unwrap();
    body["parallel_tool_calls"] = json!(false);
    for (i, reply) in [PROSE_REPLY, PROSE_CALL].iter().enumerate() {
        let state = state_with_reply(reply, &format!("single-whole-{i}"));
        let got = post(state, "/v1/chat/completions", &body).await;
        assert_eq!(got.0, StatusCode::OK);
        let message = &got.1["choices"][0]["message"];
        if i == 0 {
            assert_eq!(message["content"], RETAINED_PROSE);
        } else {
            assert!(message["content"].is_null());
        }
        assert_eq!(message["tool_calls"].as_array().map(Vec::len), Some(1));
    }
}

/// Tool reply prose survives whole chat (with its call) as retained prose.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tool_reply_prose_survives_whole_chat_with_retained_prose() {
    let state = state_with_reply(PROSE_REPLY, "prose-whole");
    let body: Value = serde_json::from_str(&prose_chat()).unwrap();
    let got = post(state, "/v1/chat/completions", &body).await;
    assert_eq!(got.0, StatusCode::OK);
    let choice = &got.1["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls");
    assert_eq!(choice["message"]["content"], RETAINED_PROSE);
    let calls = choice["message"]["tool_calls"].as_array().unwrap();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["function"]["arguments"], "{\"q\":\"a\"}");
}

/// Legacy tool stream sends prose before and after exactly one call.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn legacy_tool_stream_sends_prose_before_and_after_exactly_one_call() {
    let state = state_with_reply(PROSE_REPLY, "prose-stream");
    let mut body: Value = serde_json::from_str(&prose_chat()).unwrap();
    body["stream"] = json!(true);
    let chunks = post_stream(state, "/v1/chat/completions", &body).await;
    let (prose, _, args, calls, finishes, _, _, _) = stream_summary(&chunks);
    assert_eq!(prose, RETAINED_PROSE, "{chunks:?}");
    assert_eq!(calls, 1);
    assert_eq!(args, "{\"q\":\"a\"}");
    assert_eq!(finishes, 1);
}
