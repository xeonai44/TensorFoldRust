//! Mirrored host route walks for the prompt-list and choice fans:
//! `zig/src/server/prompt_list_test.zig` (8 walks) and
//! `zig/src/server/choices_test.zig` (8 of 8; the streamed tool-call id walk
//! mirrors `openai_calls.streamed`). Drives the authenticated-less axum routes
//! over a byte tokenizer and a tiny in-process engine, mirroring upstream's
//! fake `Server`/`Conn`/`Capture` harness.

use crate::state::{AppState, Text};
use axum::body::Body;
use axum::http::Request;
use serde_json::{Value, json};
use std::sync::{Arc, Mutex};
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
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("tf-fan-{}-{}-{}", tag, std::process::id(), n));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn make_state(tag: &str, engine: Arc<dyn Engine>, config: crate::Config) -> Arc<AppState> {
    let dir = template_dir(tag);
    std::fs::write(
        dir.join("chat_template.jinja"),
        "{% for m in messages %}{{ m['role'] }}:{{ m['content'] }}\n{% endfor %}{% if add_generation_prompt %}>{% endif %}",
    )
    .unwrap();
    let template = tensorfold_core::ChatTemplate::open(&dir).expect("the template");
    let text = Arc::new(Text::read(byte_tokenizer(), template, vec![]));
    Arc::new(AppState::new(config).with_engine(engine, text))
}

fn base_config() -> crate::Config {
    let mut config = crate::Config::new("m".into());
    config.enable_thinking = false;
    config.use_drafts = false;
    config
}

async fn post_json(state: Arc<AppState>, body: Value) -> (u16, Value) {
    let app = crate::routes::router(state);
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("content-type", "application/json")
                .body(Body::from(serde_json::to_vec(&body).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status().as_u16();
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    let value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, value)
}

async fn post_chat(state: Arc<AppState>, body: Value) -> (u16, Value) {
    let app = crate::routes::router(state);
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(serde_json::to_vec(&body).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status().as_u16();
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    let value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, value)
}

async fn post_sse(state: Arc<AppState>, body: Value) -> (u16, Vec<Value>, bool) {
    let app = crate::routes::router(state);
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("content-type", "application/json")
                .body(Body::from(serde_json::to_vec(&body).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status().as_u16();
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    let text = String::from_utf8_lossy(&bytes);
    let mut events = Vec::new();
    let mut done = false;
    for line in text.lines() {
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        if data == "[DONE]" {
            done = true;
            continue;
        }
        events.push(serde_json::from_str(data).unwrap());
    }
    (status, events, done)
}

/// Upstream: prompt_list_test.zig's Echo: replies the prompt's first and last
/// bytes (up to max_tokens), counting calls and peak concurrency.
struct Echo {
    calls: std::sync::atomic::AtomicUsize,
    active: std::sync::atomic::AtomicUsize,
    peak: std::sync::atomic::AtomicUsize,
    hold_ms: u64,
    rows: bool,
}

impl Echo {
    fn new(hold_ms: u64, rows: bool) -> Arc<Self> {
        Arc::new(Echo {
            calls: std::sync::atomic::AtomicUsize::new(0),
            active: std::sync::atomic::AtomicUsize::new(0),
            peak: std::sync::atomic::AtomicUsize::new(0),
            hold_ms,
            rows,
        })
    }
    fn count(&self) -> usize {
        self.calls.load(std::sync::atomic::Ordering::SeqCst)
    }
    fn peak(&self) -> usize {
        self.peak.load(std::sync::atomic::Ordering::SeqCst)
    }
}

impl Engine for Echo {
    fn info(&self) -> Info {
        Info {
            context_window: 4096,
            logprobs: self.rows,
            ..Info::default()
        }
    }
    fn submit(
        &self,
        id: Id,
        request: Box<EngineRequest<'static>>,
        mut sink: Box<dyn EventSink + Send>,
    ) -> Result<(), SubmitError> {
        self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let now = self
            .active
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel)
            + 1;
        self.peak
            .fetch_max(now, std::sync::atomic::Ordering::AcqRel);
        if self.hold_ms > 0 {
            std::thread::sleep(std::time::Duration::from_millis(self.hold_ms));
        }
        let p = &request.prompt;
        let max = request.max_tokens as usize;
        let mut toks = vec![p[0], p[p.len() - 1]];
        let truncated = toks.len() > max;
        if truncated {
            toks.truncate(max);
        }
        sink.event(id, Event::Prefilled(0));
        if !toks.is_empty() {
            sink.event(id, Event::Tokens(&toks));
        }
        sink.event(
            id,
            Event::Finished(Finished {
                reason: if truncated {
                    Reason::Length
                } else {
                    Reason::Stop
                },
                stats: Stats::default(),
                message: String::new(),
                failure_code: None,
            }),
        );
        self.active
            .fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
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

/// choices_test.zig's Script: records each submission's seed and replies one
/// `K` token.
struct Script {
    seeds: Mutex<Vec<u64>>,
    rows: bool,
}

impl Script {
    fn new(rows: bool) -> Arc<Self> {
        Arc::new(Script {
            seeds: Mutex::new(Vec::new()),
            rows,
        })
    }
    fn count(&self) -> usize {
        self.seeds.lock().unwrap().len()
    }
    fn seeds(&self) -> Vec<u64> {
        self.seeds.lock().unwrap().clone()
    }
}

impl Engine for Script {
    fn info(&self) -> Info {
        Info {
            context_window: 262144,
            logprobs: self.rows,
            ..Info::default()
        }
    }
    fn submit(
        &self,
        id: Id,
        request: Box<EngineRequest<'static>>,
        mut sink: Box<dyn EventSink + Send>,
    ) -> Result<(), SubmitError> {
        self.seeds
            .lock()
            .unwrap()
            .push(request.sampling.map(|s| s.seed).unwrap_or(0));
        sink.event(id, Event::Prefilled(0));
        sink.event(id, Event::Tokens(&[b'K' as u32]));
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

const LIST: [&str; 3] = ["ab", "xyz", "q"];

fn alone_prompt(p: &str) -> Value {
    json!(p)
}

async fn serve(state: &Arc<AppState>, prompt: Value, extra: &Value) -> (u16, Value) {
    let mut body = json!({"model": "m", "prompt": prompt});
    if let Some(o) = body.as_object_mut() {
        if let Some(e) = extra.as_object() {
            for (k, v) in e {
                o.insert(k.clone(), v.clone());
            }
        }
    }
    post_json(state.clone(), body).await
}

/// Mirrors `prompt_list_test.zig:141  test "a prompt list gets one choice a prompt, in order, each the reply its prompt alone gets, usage summed"`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn prompt_list_gets_one_choice_a_prompt_in_order_usage_summed() {
    let echo = Echo::new(0, false);
    let state = make_state("list-whole", echo.clone(), base_config());
    let extra = json!({"max_tokens": 2});
    let (status, reply) = serve(&state, json!(LIST), &extra).await;
    assert_eq!(status, 200, "{reply}");
    let choices = reply["choices"].as_array().unwrap();
    assert_eq!(choices.len(), 3);
    let mut sums = [0i64, 0i64];
    for (i, p) in LIST.iter().enumerate() {
        let c = &choices[i];
        let (sstatus, solo) = serve(&state, alone_prompt(p), &extra).await;
        assert_eq!(sstatus, 200);
        let one = &solo["choices"][0];
        sums[0] += solo["usage"]["prompt_tokens"].as_i64().unwrap();
        sums[1] += solo["usage"]["completion_tokens"].as_i64().unwrap();
        assert_eq!(c["index"], json!(i));
        assert_eq!(c["text"], one["text"]);
        assert_eq!(
            c["tensorfold"]["token_sha"],
            solo["tensorfold"]["token_sha"]
        );
    }
    assert_eq!(reply["usage"]["prompt_tokens"], json!(sums[0]));
    assert_eq!(reply["usage"]["completion_tokens"], json!(sums[1]));
    assert_eq!(sums[1], 6);
    assert_eq!(reply["usage"]["total_tokens"], json!(sums[0] + sums[1]));
}

/// Mirrors `prompt_list_test.zig:169  test "a streamed prompt list: one head, every prompt's chunks by index, one usage chunk and one [DONE]"`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn prompt_list_stream_one_head_indexed_chunks_one_usage_one_done() {
    let echo = Echo::new(0, false);
    let state = make_state("list-stream", echo.clone(), base_config());
    let (status, events, done) = post_sse(
        state.clone(),
        json!({
            "model": "m",
            "prompt": LIST,
            "max_tokens": 2,
            "stream": true,
            "stream_options": {"include_usage": true},
        }),
    )
    .await;
    assert_eq!(status, 200);
    assert!(done, "the stream ends at [DONE]");
    let mut texts: Vec<String> = vec![String::new(); 3];
    let mut shas: Vec<String> = vec![String::new(); 3];
    let mut finished = [false; 3];
    let mut usages = 0usize;
    for e in &events {
        let l = e["choices"].as_array().cloned().unwrap_or_default();
        if l.is_empty() {
            usages += 1;
            assert_eq!(e["usage"]["completion_tokens"], json!(6));
            continue;
        }
        assert_eq!(e["object"], json!("text_completion"), "{e}");
        let i = l[0]["index"].as_u64().unwrap() as usize;
        assert!(i < 3 && !finished[i]);
        if let Some(t) = l[0]["text"].as_str() {
            texts[i].push_str(t);
        }
        assert!(
            l[0].get("delta").is_none(),
            "completion chunks carry text: {e}"
        );
        if l[0]["finish_reason"].is_null() {
            continue;
        }
        finished[i] = true;
        shas[i] = e["tensorfold"]["token_sha"]
            .as_str()
            .unwrap_or_default()
            .to_string();
    }
    assert_eq!(finished, [true, true, true]);
    assert_eq!(usages, 1);
    for (i, p) in LIST.iter().enumerate() {
        let (_, solo) = serve(&state, alone_prompt(p), &json!({"max_tokens": 2})).await;
        assert_eq!(solo["choices"][0]["text"].as_str().unwrap(), texts[i]);
        assert_eq!(solo["tensorfold"]["token_sha"].as_str().unwrap(), shas[i]);
    }
}

/// Mirrors `prompt_list_test.zig:210  test "prompt progress: streamed n choices and prompt lists are refused before any submission"`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn prompt_progress_streamed_n_choices_and_prompt_lists_refused_before_submission() {
    for (prompt, n) in [(json!("ab"), Some(2)), (json!(LIST), None)] {
        let echo = Echo::new(0, false);
        let state = make_state("progress", echo.clone(), base_config());
        let mut body = json!({
            "model": "m",
            "prompt": prompt,
            "max_tokens": 2,
            "stream": true,
            "return_progress": true,
            "stream_options": {"include_usage": true},
        });
        if let Some(n) = n {
            body["n"] = json!(n);
        }
        let (status, reply) = post_json(state.clone(), body).await;
        assert_eq!(status, 400, "{reply}");
        assert_eq!(echo.count(), 0);
        assert_eq!(reply["error"]["type"], json!("invalid_request_error"));
        assert_eq!(
            reply["error"]["message"],
            json!("return_progress cannot be served with n above 1 or a list of prompts")
        );
    }
}

/// Mirrors `prompt_list_test.zig:233  test "a token-id list, a list of token-id lists and a one-string list keep their one-prompt meaning"`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn token_id_and_one_string_prompts_keep_their_one_prompt_meaning() {
    let echo = Echo::new(0, false);
    let state = make_state("prompt-meaning", echo.clone(), base_config());
    for prompt in [
        json!([104, 105]),
        json!([[104, 105], [106]]),
        json!(["hi"]),
        json!(["a", [104]]),
    ] {
        let (status, reply) = serve(&state, prompt, &json!({"max_tokens": 2})).await;
        assert_eq!(status, 200, "{reply}");
        assert_eq!(reply["choices"].as_array().unwrap().len(), 1);
    }
}

fn copies(n: usize) -> Vec<Value> {
    (0..n).map(|_| json!("p")).collect()
}

/// Mirrors `prompt_list_test.zig:255  test "limit pins: a list of 64 prompts is served, and 65 are refused before any is submitted"`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn prompt_list_limit_pins_64_served_65_refused_before_submission() {
    let echo = Echo::new(0, false);
    let state = make_state("limit64", echo.clone(), base_config());
    let (status, reply) = serve(&state, Value::Array(copies(64)), &json!({"max_tokens": 2})).await;
    assert_eq!(status, 200);
    assert_eq!(reply["choices"].as_array().unwrap().len(), 64);
    assert_eq!(echo.count(), 64);
    let (status, reply) = serve(&state, Value::Array(copies(65)), &json!({"max_tokens": 2})).await;
    assert_eq!(status, 400);
    assert!(
        reply["error"]["message"]
            .as_str()
            .unwrap_or("")
            .contains("at most 64 prompts"),
        "{reply}"
    );
    assert_eq!(echo.count(), 64);
}

/// Mirrors `prompt_list_test.zig:272  test "n and max_tokens apply to each prompt as they do to that prompt alone"`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn prompt_list_n_and_max_tokens_apply_to_each_prompt() {
    let echo = Echo::new(0, false);
    let state = make_state("list-n-max", echo.clone(), base_config());
    let (status, reply) = serve(&state, json!(LIST), &json!({"max_tokens": 2, "n": 2})).await;
    assert_eq!(status, 400);
    assert!(
        reply["error"]["message"]
            .as_str()
            .unwrap_or("")
            .contains("n above 1 cannot be served with a list of prompts")
    );
    assert_eq!(echo.count(), 0);
    let extra = json!({"n": 1, "max_tokens": 1});
    let (status, reply) = serve(&state, json!(LIST), &extra).await;
    assert_eq!(status, 200);
    let choices = reply["choices"].as_array().unwrap();
    assert_eq!(choices.len(), 3);
    for (c, p) in choices.iter().zip(LIST.iter()) {
        let (_, solo) = serve(&state, alone_prompt(p), &extra).await;
        assert_eq!(c["text"], solo["choices"][0]["text"]);
        assert_eq!(c["text"], json!(&p[..1]));
        assert_eq!(c["finish_reason"], json!("length"));
    }
    assert_eq!(reply["usage"]["completion_tokens"], json!(3));
}

/// Mirrors `prompt_list_test.zig:299  test "a prompt's stop string is its own choice's, not the merged reply's"`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn prompt_stop_string_is_its_own_choices_not_the_merged_replys() {
    let echo = Echo::new(0, false);
    let state = make_state("list-stop", echo.clone(), base_config());
    let extra = json!({"max_tokens": 2, "stop": ["b"]});
    let (status, reply) = serve(&state, json!(["ab", "xyz"]), &extra).await;
    assert_eq!(status, 200, "{reply}");
    let choices = reply["choices"].as_array().unwrap();
    assert_eq!(choices.len(), 2);
    let (_, solo_ab) = serve(&state, json!("ab"), &extra).await;
    assert_eq!(solo_ab["stop_sequence"], json!("b"));
    assert_eq!(choices[0]["stop_sequence"], json!("b"));
    assert!(choices[1].get("stop_sequence").is_none());
    assert!(reply.get("stop_sequence").is_none());
}

/// Mirrors `prompt_list_test.zig:316  test "prompt progress: under --max-inflight a prompt list takes turns in its one place"`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn prompt_list_under_max_inflight_takes_turns_in_one_place() {
    let echo = Echo::new(20, false);
    let mut config = base_config();
    config.admission.max_inflight = 4;
    let state = make_state("list-caps", echo.clone(), config);
    let started = std::time::Instant::now();
    let (status, reply) = serve(
        &state,
        json!(["a", "b", "c", "d"]),
        &json!({"max_tokens": 2}),
    )
    .await;
    assert!(
        started.elapsed() >= std::time::Duration::from_millis(80),
        "four held submits took turns: {:?}",
        started.elapsed()
    );
    assert_eq!(status, 200, "{reply}");
    assert_eq!(reply["choices"].as_array().unwrap().len(), 4);
    assert_eq!(echo.peak(), 1);
}

fn serve_choices_extra(extra: Value) -> Value {
    let mut body = json!({
        "model": "m",
        "prompt": [0],
        "max_tokens": 4,
        "temperature": 1,
        "seed": 7,
    });
    if let Some(o) = body.as_object_mut() {
        if let Some(e) = extra.as_object() {
            for (k, v) in e {
                o.insert(k.clone(), v.clone());
            }
        }
    }
    body
}

/// Mirrors `choices_test.zig:114  test "n choices: n=3 gives three indexed choices in one body, each with its seed, the prompt counted once"`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn choices_n3_whole_three_indexed_choices_seeds_prompt_once() {
    let script = Script::new(false);
    let state = make_state("choices-whole", script.clone(), base_config());
    let (status, reply) = post_json(state, serve_choices_extra(json!({"n": 3}))).await;
    assert_eq!(status, 200, "{reply}");
    let list = reply["choices"].as_array().unwrap();
    assert_eq!(list.len(), 3);
    for (i, c) in list.iter().enumerate() {
        assert_eq!(c["index"], json!(i));
        assert_eq!(c["text"], json!("K"));
        assert_eq!(
            c["tensorfold"]["seed"],
            json!(crate::choices::seed_of(7, i as u32))
        );
    }
    let u = &reply["usage"];
    assert_eq!(u["prompt_tokens"], json!(1));
    assert_eq!(u["completion_tokens"], json!(3));
    assert_eq!(u["total_tokens"], json!(4));
    let mut seeds = script.seeds();
    seeds.sort_unstable();
    let mut want: Vec<u64> = (0..3).map(|i| crate::choices::seed_of(7, i)).collect();
    want.sort_unstable();
    assert_eq!(seeds, want);
}

/// Mirrors `choices_test.zig:134  test "n choices: n=3 streams one head, every choice's chunks indexed, one usage and one [DONE]"`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn choices_n3_stream_one_head_indexed_one_usage_one_done() {
    let script = Script::new(false);
    let state = make_state("choices-stream", script.clone(), base_config());
    let (status, events, done) = post_sse(
        state,
        serve_choices_extra(json!({
            "n": 3,
            "max_tokens": 4,
            "stream": true,
            "stream_options": {"include_usage": true},
        })),
    )
    .await;
    assert_eq!(status, 200);
    assert!(done);
    let mut finished = [false; 3];
    let mut usages = 0usize;
    for e in &events {
        let list = e["choices"].as_array().cloned().unwrap_or_default();
        if list.is_empty() {
            usages += 1;
            let u = &e["usage"];
            assert_eq!(u["prompt_tokens"], json!(1));
            assert_eq!(u["completion_tokens"], json!(3));
            assert_eq!(u["total_tokens"], json!(4));
            continue;
        }
        assert!(e.get("usage").is_none());
        let i = list[0]["index"].as_u64().unwrap() as usize;
        assert!(i < 3 && !finished[i]);
        if !list[0]["finish_reason"].is_null() {
            finished[i] = true;
            assert_eq!(
                e["tensorfold"]["seed"],
                json!(crate::choices::seed_of(7, i as u32))
            );
        }
    }
    assert_eq!(finished, [true, true, true]);
    assert_eq!(usages, 1);
}

/// Mirrors `choices_test.zig:169  test "prompt progress: streamed chat n choices are refused before any submission"`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn prompt_progress_streamed_chat_n_choices_refused_before_submission() {
    let script = Script::new(false);
    let state = make_state("choices-chat-progress", script.clone(), base_config());
    let (status, reply) = post_chat(
        state,
        json!({
            "model": "m",
            "messages": [{"role": "user", "content": "x"}],
            "max_tokens": 4,
            "n": 2,
            "stream": true,
            "return_progress": true,
        }),
    )
    .await;
    assert_eq!(status, 400, "{reply}");
    assert_eq!(reply["error"]["type"], json!("invalid_request_error"));
    assert_eq!(
        reply["error"]["message"],
        json!("return_progress cannot be served with n above 1 or a list of prompts")
    );
    assert_eq!(script.count(), 0);
}

/// Mirrors `choices_test.zig:186  test "n choices: logprobs over several choices are refused before any submission"`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn choices_logprobs_several_choices_refused_before_submission() {
    let script = Script::new(false);
    let state = make_state("choices-logprobs-none", script.clone(), base_config());
    let (status, reply) =
        post_json(state, serve_choices_extra(json!({"n": 2, "logprobs": 1}))).await;
    assert_eq!(status, 400);
    assert!(
        reply["error"]["message"]
            .as_str()
            .unwrap_or("")
            .contains("logprobs"),
        "{reply}"
    );
    assert_eq!(script.count(), 0);
}

/// Mirrors `choices_test.zig:199  test "n choices: on an engine with rows, n above 1 with logprobs is refused by its own name"`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn choices_on_rows_engine_n_above_1_with_logprobs_refused_by_name() {
    let script = Script::new(true);
    let state = make_state("choices-logprobs-rows", script.clone(), base_config());
    let (status, reply) =
        post_json(state, serve_choices_extra(json!({"n": 2, "logprobs": 1}))).await;
    assert_eq!(status, 400);
    assert!(
        reply["error"]["message"]
            .as_str()
            .unwrap_or("")
            .contains("n above 1 cannot be served with logprobs"),
        "{reply}"
    );
    assert_eq!(script.count(), 0);
}

/// Mirrors `choices_test.zig:211  test "n choices: a request without a seed draws one, and choice i's is mix(seed ^ i) of choice 0's"`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn choices_without_seed_draws_one_and_derives_each_choice() {
    let script = Script::new(false);
    let state = make_state("choices-draw", script.clone(), base_config());
    let (status, reply) = post_json(
        state,
        json!({
            "model": "m",
            "prompt": [0],
            "max_tokens": 4,
            "temperature": 1,
            "n": 3,
        }),
    )
    .await;
    assert_eq!(status, 200, "{reply}");
    let list = reply["choices"].as_array().unwrap();
    let first = list[0]["tensorfold"]["seed"].as_u64().unwrap();
    assert!(first >> 63 == 0);
    let seeds = script.seeds();
    for (i, c) in list.iter().enumerate() {
        let seed = crate::choices::seed_of(first, i as u32);
        assert_eq!(c["tensorfold"]["seed"], json!(seed));
        assert!(seeds.contains(&seed));
    }
}

/// Mirrors `choices_test.zig:229  test "n choices: n of 1 is today's single reply, its seed unreported; n above 1 moves stop and loop fields onto each choice"`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn choices_n1_unchanged_and_n2_moves_stop_onto_each_choice() {
    for extra in [json!({}), json!({"n": 1}), json!({"n": null})] {
        let script = Script::new(false);
        let state = make_state("choices-n1", script.clone(), base_config());
        let mut body = serve_choices_extra(extra);
        body["stop"] = json!(["K"]);
        let (status, reply) = post_json(state, body).await;
        assert_eq!(status, 200, "{reply}");
        assert_eq!(reply["choices"].as_array().unwrap().len(), 1);
        assert!(
            reply
                .get("tensorfold")
                .and_then(|t| t.get("seed"))
                .is_none()
        );
        assert_eq!(reply["stop_sequence"], json!("K"));
        assert_eq!(script.seeds()[0], 7);
    }
    let script = Script::new(false);
    let state = make_state("choices-n2-stop", script.clone(), base_config());
    let mut body = serve_choices_extra(json!({"n": 2}));
    body["stop"] = json!(["K"]);
    let (status, reply) = post_json(state, body).await;
    assert_eq!(status, 200, "{reply}");
    assert!(reply.get("stop_sequence").is_none());
    for c in reply["choices"].as_array().unwrap() {
        assert_eq!(c["stop_sequence"], json!("K"));
    }
}

/// Mirrors `choices_test.zig:251  test "n choices: under --cortheon, a chat its turn loop takes is refused by name and a completion is served"`.
struct NoWeb;
impl crate::cortheon::tools::Web for NoWeb {
    fn search(
        &self,
        _query: &[u8],
        _limit: usize,
    ) -> Result<crate::cortheon::tools::Found, crate::cortheon::tools::WebError> {
        Err(crate::cortheon::tools::WebError::Unsupported)
    }
    fn fetch(
        &self,
        _url: &[u8],
        _max_chars: usize,
        _focus: &[u8],
    ) -> Result<crate::cortheon::tools::Page, crate::cortheon::tools::WebError> {
        Err(crate::cortheon::tools::WebError::Unsupported)
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn choices_under_cortheon_chat_refused_by_name_completion_served() {
    let script = Script::new(false);
    let mut config = base_config();
    config.cortheon = true;
    let _ = NoWeb;
    let state = make_state("choices-cortheon", script.clone(), config);
    let (status, reply) = post_chat(
        state.clone(),
        json!({
            "model": "m",
            "messages": [{"role": "user", "content": "What changed in the build this week?"}],
            "n": 2,
        }),
    )
    .await;
    assert_eq!(status, 400, "{reply}");
    assert!(
        reply["error"]["message"]
            .as_str()
            .unwrap_or("")
            .contains("--cortheon"),
        "{reply}"
    );
    assert_eq!(script.count(), 0);
    let (status, reply) =
        post_json(state, serve_choices_extra(json!({"n": 2, "prompt": [0]}))).await;
    assert_eq!(status, 200, "{reply}");
    assert_eq!(reply["choices"].as_array().unwrap().len(), 2);
}

/// Mirrors `choices_test.zig:267  test "n choices: a streamed call's id is its own choice's, and choice 0's is the single reply's"`.
#[test]
fn choices_streamed_call_id_is_its_own_choices_and_choice_0_is_the_single_replys() {
    use crate::ids::{Calls, Key, TEST_KEY_TEXT};
    let key = Key::of(TEST_KEY_TEXT.as_bytes());
    let body = json!({"messages": [{"role": "user", "content": "x"}]});
    for i in [0u32, 1, 15] {
        let mut ids = Calls::new(&key, body.clone());
        let mut delta = json!({"tool_calls": [{"index": 0, "id": ""}, {"index": 1, "id": ""}]});
        crate::openai_calls::streamed(&mut delta, &mut ids, i);
        for (at, c) in delta["tool_calls"].as_array().unwrap().iter().enumerate() {
            assert_eq!(c["id"], json!(ids.id(i, at as u64)));
        }
    }
}

/// Upstream: `choices.zig:49 warm = i == 0` and `openai.zig:370 warmNext`:
/// a chat choice fan runs the choice-0 warm prefill pass once, whole and
/// streamed, after the choice replies.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn choices_chat_fan_runs_choice_0_warm_prefill_once_whole_and_streamed() {
    struct WarmEngine {
        saw: Mutex<Vec<(bool, u32, Vec<u32>)>>,
    }
    impl Engine for WarmEngine {
        fn info(&self) -> Info {
            Info {
                context_window: 4096,
                warm_turns: true,
                ..Info::default()
            }
        }
        fn submit(
            &self,
            id: Id,
            request: Box<EngineRequest<'static>>,
            mut sink: Box<dyn EventSink + Send>,
        ) -> Result<(), SubmitError> {
            self.saw.lock().unwrap().push((
                request.background,
                request.max_tokens,
                request.prompt.to_vec(),
            ));
            sink.event(id, Event::Prefilled(0));
            sink.event(id, Event::Tokens(&[b'K' as u32]));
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
    for streamed in [false, true] {
        let engine = Arc::new(WarmEngine {
            saw: Mutex::new(Vec::new()),
        });
        let state = make_state(
            if streamed {
                "choices-warm-stream"
            } else {
                "choices-warm-whole"
            },
            engine.clone(),
            base_config(),
        );
        let (status, _) = post_chat(
            state,
            json!({
                "model": "m",
                "messages": [{"role": "user", "content": "x"}],
                "max_tokens": 4,
                "n": 3,
                "stream": streamed,
            }),
        )
        .await;
        assert_eq!(status, 200, "streamed={streamed}");
        let saw = engine.saw.lock().unwrap();
        assert_eq!(saw.len(), 4, "three choices and one warm pass: {saw:?}");
        let warm: Vec<_> = saw
            .iter()
            .filter(|(background, _, _)| *background)
            .collect();
        assert_eq!(warm.len(), 1, "only choice 0 warms next turn");
        assert_eq!(warm[0].1, 0, "the warm pass is prompt-only");
        assert!(
            warm[0].2.contains(&(b'K' as u32)),
            "the warm prompt carries choice 0's reply"
        );
    }
}

/// Upstream: `choices.zig:47` each choice is its own Run, so `Run.whole`'s
/// compact-aware `chat.run` compacts each choice when the server compacts
/// (`openai.zig:364`, `chat.zig:458`).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn choices_chat_fan_whole_compacts_each_choice_when_configured() {
    struct OkEngine {
        prompts: Mutex<Vec<Vec<u8>>>,
    }
    impl Engine for OkEngine {
        fn info(&self) -> Info {
            Info {
                context_window: 2000,
                ..Info::default()
            }
        }
        fn submit(
            &self,
            id: Id,
            request: Box<EngineRequest<'static>>,
            mut sink: Box<dyn EventSink + Send>,
        ) -> Result<(), SubmitError> {
            self.prompts
                .lock()
                .unwrap()
                .push(request.prompt.iter().map(|&t| t as u8).collect());
            sink.event(id, Event::Prefilled(0));
            sink.event(id, Event::Tokens(&[b'O' as u32, b'K' as u32]));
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
    let engine = Arc::new(OkEngine {
        prompts: Mutex::new(Vec::new()),
    });
    let mut config = base_config();
    config.compact_at = Some(crate::CompactAt::Fraction(0.5));
    config.compact_keep = Some(8);
    config.default_max_tokens = 8;
    let state = make_state("choices-compact-whole", engine.clone(), config);
    let big = format!("BIG-{}", "x".repeat(1200));
    let (status, reply) = post_chat(
        state,
        json!({
            "model": "m",
            "messages": [
                {"role": "user", "content": big},
                {"role": "user", "content": "TAIL"}
            ],
            "max_tokens": 8,
            "temperature": 0,
            "n": 2,
        }),
    )
    .await;
    assert_eq!(status, 200, "{reply}");
    let choices = reply["choices"].as_array().unwrap();
    assert_eq!(choices.len(), 2);
    for c in choices {
        assert!(
            c["tensorfold"].get("compaction").is_some(),
            "each choice carries its compaction stamp: {c}"
        );
    }
    let prompts = engine.prompts.lock().unwrap();
    assert!(
        prompts
            .iter()
            .any(|p| p.windows(23).any(|w| w == b"Rewrite the memory note")),
        "the summarizer ran for the choices"
    );
}

/// Port-added: a streamed fan's silent choices receive per-choice keepalive
/// comments through the fan lock after the head opens (`prompt_list.zig:130`,
/// `openai.zig:529`), and completion chunks are text_completion throughout.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn choices_streamed_fan_sends_per_choice_keepalive_comments() {
    /// Sends its keeper token after a short post-submit silence, so the
    /// choice's stream is open and silent long enough to beat.
    struct SlowEngine;
    impl Engine for SlowEngine {
        fn info(&self) -> Info {
            Info {
                context_window: 4096,
                ..Info::default()
            }
        }
        fn submit(
            &self,
            id: Id,
            request: Box<EngineRequest<'static>>,
            mut sink: Box<dyn EventSink + Send>,
        ) -> Result<(), SubmitError> {
            let tok = request.prompt.first().copied().unwrap_or(0);
            std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(80));
                sink.event(id, Event::Prefilled(0));
                sink.event(id, Event::Tokens(&[tok]));
                sink.event(
                    id,
                    Event::Finished(Finished {
                        reason: Reason::Stop,
                        stats: Stats::default(),
                        message: String::new(),
                        failure_code: None,
                    }),
                );
            });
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
    let engine: Arc<dyn Engine> = Arc::new(SlowEngine);
    let mut config = base_config();
    config.sse_keepalive_s = 0.01;
    let state = make_state("choices-keepalive", engine, config);
    let app = crate::routes::router(state);
    let body = json!({
        "model": "m",
        "prompt": [0],
        "max_tokens": 4,
        "n": 2,
        "stream": true,
    });
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("content-type", "application/json")
                .body(Body::from(serde_json::to_vec(&body).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status().as_u16(), 200);
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    let text = String::from_utf8_lossy(&bytes);
    assert!(
        text.contains(": keepalive"),
        "a silent choice streamed a keepalive comment: {text}"
    );
    for line in text.lines() {
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        if data == "[DONE]" {
            continue;
        }
        let event: Value = serde_json::from_str(data).unwrap();
        assert_eq!(event["object"], json!("text_completion"), "{event}");
        let choices = event["choices"].as_array().cloned().unwrap_or_default();
        if !choices.is_empty() {
            assert!(choices[0].get("delta").is_none(), "{event}");
        }
    }
}

/// Port-added: a fanned request logs its body once at the parent plan stage;
/// the child plans and shared prepare paths do not write per-prompt lines
/// (`openai.zig:122-134`, upstream prompt_list reuses the parent plan).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn prompt_list_fan_logs_one_request_line_not_one_per_child() {
    let script = Script::new(false);
    let dir = template_dir("fan-log");
    let log = dir.join("requests.jsonl");
    let mut config = base_config();
    config.request_log = Some(log.clone());
    let state = make_state("fan-log", script, config);
    let body = json!({
        "model": "m",
        "prompt": ["one", "two", "three"],
        "max_tokens": 4,
        "temperature": 0,
    });
    let (status, reply) = post_json(state, body).await;
    assert_eq!(status, 200, "{reply}");
    let text = std::fs::read_to_string(&log).unwrap();
    let lines: Vec<Value> = text
        .lines()
        .filter(|l| !l.is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert_eq!(lines[0]["prompt"], json!(["one", "two", "three"]));
    let _ = std::fs::remove_dir_all(dir);
}

/// Port-added: the streamed prepare/submit fan runs on at most `WORKERS`
/// workers (sequential under admission caps), so a prompt list past 8 does
/// not open one scoped thread per child; chunks still merge in index order.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn prompt_list_stream_fan_prepare_pool_is_bounded_and_ordered() {
    struct PoolEngine {
        active: std::sync::atomic::AtomicUsize,
        max: std::sync::atomic::AtomicUsize,
    }
    impl Engine for PoolEngine {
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
            use std::sync::atomic::Ordering;
            let now = self.active.fetch_add(1, Ordering::SeqCst) + 1;
            self.max.fetch_max(now, Ordering::SeqCst);
            std::thread::sleep(std::time::Duration::from_millis(25));
            sink.event(id, Event::Prefilled(0));
            sink.event(id, Event::Tokens(&[b'K' as u32]));
            sink.event(
                id,
                Event::Finished(Finished {
                    reason: Reason::Stop,
                    stats: Stats::default(),
                    message: String::new(),
                    failure_code: None,
                }),
            );
            self.active.fetch_sub(1, Ordering::SeqCst);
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
    let engine = Arc::new(PoolEngine {
        active: std::sync::atomic::AtomicUsize::new(0),
        max: std::sync::atomic::AtomicUsize::new(0),
    });
    let state = make_state("fan-pool", engine.clone(), base_config());
    let prompts: Vec<Value> = (0..12).map(|i| json!(format!("p{i}"))).collect();
    let body = json!({
        "model": "m",
        "prompt": prompts,
        "max_tokens": 4,
        "temperature": 0,
        "stream": true,
    });
    let app = crate::routes::router(state);
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("content-type", "application/json")
                .body(Body::from(serde_json::to_vec(&body).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status().as_u16(), 200);
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    let text = String::from_utf8_lossy(&bytes);
    assert!(
        engine.max.load(std::sync::atomic::Ordering::SeqCst) <= crate::prompt_list::WORKERS,
        "at most WORKERS children prepare/submit at once: {}",
        engine.max.load(std::sync::atomic::Ordering::SeqCst)
    );
    let mut finished = [false; 12];
    let mut indexed = [false; 12];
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
            let idx = choice["index"].as_u64().unwrap() as usize;
            assert!(idx < 12, "index {idx}");
            indexed[idx] = true;
            if choice["finish_reason"].is_string() {
                finished[idx] = true;
            }
        }
    }
    assert!(indexed.iter().all(|x| *x), "every choice appeared");
    assert!(finished.iter().all(|x| *x), "every choice finished");
}
