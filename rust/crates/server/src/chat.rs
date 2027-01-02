//! The chat path: messages rendered, submitted to the engine, returned as an
//! OpenAI chat completion.
//!
//! Port of the core flow of `zig/src/server/chat.zig` — the Mailbox (chat.zig:65),
//! the prompt preparation (`prompt.zig`'s `prepare` + `renderIds`), the submit,
//! and the reply body the `/v1/chat/completions` route shapes. The reasoning-block
//! extraction (`reply_text.zig`), tool calls (`tool_*`) and logprob formatting are
//! Phase 2 in the map; the token flow, finish reasons and usage counts are the
//! Phase 1b gate. The streamed reply delivers the whole text in one content
//! chunk followed by the finish chunk; per-round chunks arrive with the
//! streaming sink in Phase 2.

use crate::state::AppState;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{KeepAlive, Sse};
use axum::response::IntoResponse;
use serde_json::{json, Map, Value};
use std::sync::{Arc, Condvar, Mutex};
use axum::response::sse::Event as SseEvent;
use tensorfold_engine::{Event, EventSink, Id, Reason, Request, Sampling, SubmitError};


/// The streaming channel's messages: each engine event, with the tokens as a
/// snapshot the SSE task decodes incrementally.
// The finished event carries the reply's full stats; the enum's shape is the
// streaming bridge's internal contract.
#[allow(clippy::large_enum_variant)]
pub enum StreamEvent {
    Tokens(Vec<u32>),
    Prefilled(u32),
    Finished {
        reason: Reason,
        prompt_tokens: usize,
        completion_tokens: usize,
        reasoning_tokens: usize,
        cached: u32,
        /// The reply's rounds: the runtime and speculative objects read
        /// them (chat.zig:520-547).
        stats: tensorfold_engine::Stats,
    },
}

/// The streaming Mailbox: the engine thread pushes events, the SSE task
/// receives them. Upstream: chat.zig's Mailbox with the sink calling into the
/// stream (chat.zig's StreamSink).
struct StreamMailbox {
    shared: Arc<(Mutex<MailboxInner>, Condvar)>,
    sender: tokio::sync::mpsc::UnboundedSender<StreamEvent>,
}

impl EventSink for StreamMailbox {
    fn event(&mut self, _id: Id, event: Event<'_>) {
        let mut inner = self.shared.0.lock().unwrap();
        match event {
            Event::Prefilled(cached) => {
                inner.cached = Some(cached);
                let _ = self.sender.send(StreamEvent::Prefilled(cached));
            }
            Event::Logprobs(rows) => {
                inner.rows.extend_from_slice(rows);
            }
            // no SSE field carries a prompt progress report yet
            Event::Progress { .. } => {}
            Event::PromptLogprobs(_) | Event::Audio(_) => {}
            Event::Tokens(tokens) => {
                inner.completion_tokens += tokens.len();
                // The stream gets the batch — the Incremental decode's contract
                // (reply_text.zig:302 takes `more`, the new tokens only).
                let _ = self
                    .sender
                    .send(StreamEvent::Tokens(tokens.to_vec()));
            }
            Event::Finished(f) => {
                inner.finished = true;
                inner.reason = f.reason;
                let _ = self.sender.send(StreamEvent::Finished {
                    reason: f.reason,
                    prompt_tokens: inner.prompt_tokens.unwrap_or(0),
                    completion_tokens: inner.completion_tokens,
                    reasoning_tokens: 0, // set from the tokens by the caller
                    cached: inner.cached.unwrap_or(0),
                    stats: f.stats,
                });
            }
        }
        self.shared.1.notify_all();
    }
}

#[cfg(test)]
mod streaming_allocation_tests {
    use super::*;

    #[test]
    fn token_batches_do_not_accumulate_in_the_streaming_mailbox() {
        let (_whole, shared) = Mailbox::new();
        let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
        let mut mailbox = StreamMailbox {
            shared: Arc::clone(&shared),
            sender,
        };
        mailbox.event(7, Event::Tokens(&[10, 11, 12]));
        assert!(shared.0.lock().unwrap().tokens.is_empty());
        match receiver.try_recv().unwrap() {
            StreamEvent::Tokens(tokens) => assert_eq!(tokens, vec![10, 11, 12]),
            _ => panic!("the token batch did not reach the SSE channel"),
        }
    }
}

/// The events the engine thread hands this request, read by the request's own
/// thread. Upstream: chat.zig's Mailbox (chat.zig:65).
struct Mailbox {
    shared: Arc<(Mutex<MailboxInner>, Condvar)>,
}

struct MailboxInner {
    tokens: Vec<u32>,
    /// Streaming counts IDs without retaining a second full reply beside the channel.
    completion_tokens: usize,
    cached: Option<u32>,
    finished: bool,
    reason: Reason,
    prefill_seconds: Option<f64>,
    rounds: u64,
    drafted: u64,
    accepted: u64,
    message: String,
    failure_code: Option<tensorfold_engine::event::FailureCode>,
    prompt_tokens: Option<usize>,
    /// One row a token of `tokens`, for requests with logprobs
    /// (chat.zig:72).
    rows: Vec<tensorfold_engine::LogprobRow>,
    /// The prompt's rows, one a prompt token after the first, for requests
    /// with prompt_logprobs or echo (chat.zig:72).
    prompt_rows: Vec<tensorfold_engine::LogprobRow>,
    /// The reply's rounds whole: the runtime and speculative objects read
    /// the widths and counters the fields above leave out (chat.zig:520).
    stats: tensorfold_engine::Stats,
    /// When the prompt's prefill ended (the decode's start) and the first
    /// and last tokens arrived (chat.zig's Mailbox marks).
    prefilled: Option<std::time::Instant>,
    first: Option<std::time::Instant>,
    last: Option<std::time::Instant>,
}

impl Mailbox {
    fn new() -> (Mailbox, Arc<(Mutex<MailboxInner>, Condvar)>) {
        let shared = Arc::new((
            Mutex::new(MailboxInner {
                tokens: Vec::new(),
                completion_tokens: 0,
                cached: None,
                finished: false,
                reason: Reason::Stop,
                prefill_seconds: None,
                rounds: 0,
                drafted: 0,
                accepted: 0,
                message: String::new(),
                failure_code: None,
                prompt_tokens: None,
                rows: Vec::new(),
                prompt_rows: Vec::new(),
                stats: tensorfold_engine::Stats::default(),
                prefilled: None,
                first: None,
                last: None,
            }),
            Condvar::new(),
        ));
        (Mailbox { shared: Arc::clone(&shared) }, shared)
    }
}

impl EventSink for Mailbox {
    fn event(&mut self, _id: Id, event: Event<'_>) {
        let mut inner = self.shared.0.lock().unwrap();
        match event {
            Event::Prefilled(cached) => inner.cached = Some(cached),
            Event::Logprobs(rows) => inner.rows.extend_from_slice(rows),
            // no SSE field carries a prompt progress report yet
            Event::Progress { .. } => {}
            Event::PromptLogprobs(rows) => inner.prompt_rows.extend_from_slice(rows),
            Event::Audio(_) => {}
            Event::Tokens(tokens) => inner.tokens.extend_from_slice(tokens),
            Event::Finished(f) => {
                inner.finished = true;
                inner.reason = f.reason;
                inner.prefill_seconds = f.stats.prefill_seconds;
                inner.rounds = f.stats.rounds;
                inner.drafted = f.stats.drafted;
                inner.accepted = f.stats.accepted;
                inner.message = f.message;
                inner.failure_code = f.failure_code;
                inner.stats = f.stats;
            }
        }
        self.shared.1.notify_all();
    }
}

/// `ToolCallPolicy.finish`: the reply's calls parsed out of its content.
///
/// Upstream: `attachCalls` (openai.zig:309) - the one-call policy keeps the
/// first call and filters the content; the calls null the message's content
/// and mark the finish `tool_calls`.
pub fn attach_calls(
    reply: &mut Reply,
    tools: &[Value],
    policy: &crate::tool_stream::Policy,
) -> Option<Vec<Value>> {
    attach_calls_with_metrics(reply, tools, policy, None)
}

/// The reply's `tensorfold.kept_tool_calls`: both counts, and the unoffered
/// names the model wrote. Upstream: `openai_calls.zig:84 keptBlock`.
#[must_use]
pub fn kept_block(parsed: &crate::tool_parse::Parsed) -> Value {
    let mut o = serde_json::Map::new();
    o.insert("unoffered".into(), json!(parsed.kept_unoffered));
    o.insert("malformed".into(), json!(parsed.kept_malformed));
    if !parsed.unoffered_names.is_empty() {
        o.insert(
            "unoffered_names".into(),
            Value::Array(
                parsed
                    .unoffered_names
                    .iter()
                    .map(|n| Value::String(n.clone()))
                    .collect(),
            ),
        );
    }
    Value::Object(o)
}

/// Record a parse's kept envelopes on the reply's runtime and the metrics.
pub(crate) fn note_kept(
    runtime: &mut Value,
    parsed: &crate::tool_parse::Parsed,
    metrics: Option<&crate::metrics::Metrics>,
) {
    if parsed.rejected_envelopes == 0 {
        return;
    }
    if let Some(m) = metrics {
        m.kept_tool_calls(parsed.kept_unoffered, parsed.kept_malformed);
    }
    if let Some(o) = runtime.as_object_mut() {
        o.insert("kept_tool_calls".into(), kept_block(parsed));
    }
}

/// `attach_calls` with the request metrics threaded through, so kept
/// malformed or unoffered tool envelopes count toward `/metrics`.
pub fn attach_calls_with_metrics(
    reply: &mut Reply,
    tools: &[Value],
    policy: &crate::tool_stream::Policy,
    metrics: Option<&crate::metrics::Metrics>,
) -> Option<Vec<Value>> {
    attach_calls_inner(reply, tools, policy, metrics, None)
}

/// `attach_calls_with_metrics` with the request's keyed `ids::Calls`
/// numbering: each call the client gets takes the request's id for its place
/// in the reply and its choice (upstream `openai_calls.zig:66 numbered`).
pub fn attach_calls_numbered(
    reply: &mut Reply,
    tools: &[Value],
    policy: &crate::tool_stream::Policy,
    metrics: Option<&crate::metrics::Metrics>,
    call_ids: &mut crate::ids::Calls,
    choice: u32,
) -> Option<Vec<Value>> {
    attach_calls_inner(reply, tools, policy, metrics, Some((call_ids, choice)))
}

fn attach_calls_inner(
    reply: &mut Reply,
    tools: &[Value],
    policy: &crate::tool_stream::Policy,
    metrics: Option<&crate::metrics::Metrics>,
    numbering: Option<(&mut crate::ids::Calls, u32)>,
) -> Option<Vec<Value>> {
    if tools.is_empty() {
        return None;
    }
    let parsed = crate::tool_parse::parse(&reply.content, tools, policy.max_calls());
    note_kept(&mut reply.runtime, &parsed, metrics);
    let Some(calls) = parsed.calls.clone() else {
        if policy.single {
            reply.content = policy.parsed_content(&parsed.content);
        }
        return None;
    };
    reply.content = policy.parsed_content(&parsed.content);
    reply.finish_reason = "tool_calls";
    let mut calls: Vec<Value> = if policy.single && calls.len() > 1 {
        calls.into_iter().take(1).collect()
    } else {
        calls
    };
    if let Some((call_ids, choice)) = numbering {
        crate::openai_calls::numbered(&mut calls, call_ids, choice);
    }
    reply.tool_calls = Some(calls.clone());
    Some(calls)
}

/// The reply the routes shape. Upstream: chat.zig's Reply (chat.zig:43).
pub struct Reply {
    pub reasoning: String,
    pub content: String,
    pub tool_calls: Option<Vec<Value>>,
    pub finish_reason: &'static str,
    /// The switch the reply ran under and the effort it named (chat.zig:43).
    pub thinking: bool,
    pub effort: Option<String>,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub completion_tokens: usize,
    pub reasoning_tokens: usize,
    pub failed: Option<crate::errors::Refused>,
    pub usage: Option<Value>,
    pub stop_sequence: Option<String>,
    /// ``choices[0].logprobs`` (``{"content": [...]}``) for a request that
    /// asked (chat.zig:58).
    pub logprobs: Option<Value>,
    /// The reply's runtime object: the timings, the token sha, the effort it
    /// ran under (chat.zig:513). The response extras carry it.
    pub runtime: Value,
    /// The draft rounds' counters (chat.zig:542). The response extras carry
    /// it.
    pub speculative: Value,
    /// ``choices[0].prompt_logprobs`` (vLLM's form) for a request that asked.
    pub prompt_logprobs: Option<Value>,
    /// The engine's prompt rows, for completion_echo's projection.
    pub prompt_rows: Option<Vec<tensorfold_engine::LogprobRow>>,
}

/// One request through the engine: render, submit, wait, decode. Upstream: the
/// chat flow around `Server.submit` (chat.zig:200+), with the body's own fields
/// over the server's defaults (upstream's `k in body` precedence).
/// What a stream hands its bridge beyond the events: the prompt's length,
/// the thinking switch, the request's stop strings with ignore_eos (the
/// finish strips the trailing eos tokens without it, chat.zig:474), and the
/// runtime object's inputs (chat.zig:513-547): the effort, the sampling
/// mode, the drafts flag, the engine's name, and when the request arrived.
pub struct StreamStart {
    /// The request's engine id — the bridge's cancel on a client
    /// disconnect keys it (upstream's `Generation.id`).
    pub id: u64,
    pub receiver: tokio::sync::mpsc::UnboundedReceiver<StreamEvent>,
    pub prompt_len: usize,
    pub thinking: bool,
    pub think_end: Option<u32>,
    pub stops: Vec<String>,
    pub ignore_eos: bool,
    pub effort: Option<String>,
    pub exact: bool,
    pub drafts: bool,
    pub engine: String,
    pub received: std::time::Instant,
    /// The engine's context window (the runtime's stamp fields).
    pub window: u32,
    /// The compaction object of the stamp when the reply compacted.
    pub compaction: Option<Value>,
    /// tensorfold token streams version 1: committed token ids beside the deltas.
    pub token_stream: bool,
    /// The reply's token limit (token-stream cuts).
    pub max_tokens: u32,
    /// return_token_ids: the final runtime carries the committed token ids.
    pub return_token_ids: bool,
    /// Exact rendered message starts for the cache-why `message` field.
    pub message_starts: Vec<u32>,
    /// `n` above 1: the last/final chunks carry the choice's seed.
    pub report_seed: bool,
    pub seed: Option<u64>,
}

/// Submit for streaming: the same prompt render and request build as
/// `generate`, but the sink pushes events through a channel the SSE task
/// reads. Returns the receiver and the rendered prompt's length.
pub fn submit_streaming(
    state: &AppState,
    raw: &Value,
) -> Result<StreamStart, crate::errors::Refused> {
    submit_streaming_cancel(state, raw, None)
}

/// `submit_streaming` with the request's cancel registry entry: the
/// engine's request is cancelled when the entry is asked (upstream
/// `openai.runNamed`'s `input.cancel` check).
pub fn submit_streaming_cancel(
    state: &AppState,
    raw: &Value,
    cancel: Option<Arc<crate::cancel_ids::Entry>>,
) -> Result<StreamStart, crate::errors::Refused> {
    submit_streaming_cancel_with_digest(state, raw, cancel, None)
}

/// `submit_streaming_cancel` with the matched API key digest for
/// `--cache-salt-per-key` (upstream `openai.runNamed`'s
/// `ofRequest(srv, input.cache_salt, conn.key_digest)`).
pub fn submit_streaming_cancel_with_digest(
    state: &AppState,
    raw: &Value,
    cancel: Option<Arc<crate::cancel_ids::Entry>>,
    key_digest: Option<[u8; 32]>,
) -> Result<StreamStart, crate::errors::Refused> {
    let plan = crate::openai_plan::plan(state, true, raw, None, false, None)?;
    submit_streaming_planned(state, raw, &plan, cancel, key_digest)
}

/// The streaming submit over an already-prepared request (the completions
/// route's path: its plan differs, the mailbox and the engine submit the
/// chat stream's own).
pub fn submit_prepared_streaming(
    state: &AppState,
    prepared: Prepared,
    compaction: Value,
) -> Result<StreamStart, crate::errors::Refused> {
    submit_prepared_streaming_cancel(state, prepared, compaction, None)
}

/// `submit_prepared_streaming` with a cancel registry entry.
pub fn submit_prepared_streaming_cancel(
    state: &AppState,
    prepared: Prepared,
    compaction: Value,
    cancel: Option<Arc<crate::cancel_ids::Entry>>,
) -> Result<StreamStart, crate::errors::Refused> {
    let Prepared {
        request,
        prompt_len,
        thinking,
        effort,
        exact,
        drafts,
        stops: stop_strings,
        ignore_eos,
        received: started,
        token_stream,
        return_token_ids,
        message_starts,
        report_seed,
        seed,
        ..
    } = prepared;
    let max_tokens = request.max_tokens;
    let text = state
        .text
        .as_ref()
        .ok_or_else(|| crate::errors::Refused::request(state.engineless_problem.clone()))?;
    let id = state.next_request_id();
    let (sender, receiver) = tokio::sync::mpsc::unbounded_channel();
    let mailbox = StreamMailbox {
        shared: Arc::new((
            Mutex::new(MailboxInner {
                tokens: Vec::new(),
                completion_tokens: 0,
                cached: None,
                finished: false,
                reason: Reason::Stop,
                prefill_seconds: None,
                rounds: 0,
                drafted: 0,
                accepted: 0,
                message: String::new(),
                failure_code: None,
                // The prompt length for the finished event's usage.
                prompt_tokens: Some(prompt_len),
                rows: Vec::new(),
                prompt_rows: Vec::new(),
                stats: tensorfold_engine::Stats::default(),
                prefilled: None,
                first: None,
                last: None,
            }),
            Condvar::new(),
        )),
        sender,
    };
    let engine = state
        .engine
        .clone()
        .ok_or_else(|| crate::errors::Refused::other("the scheduler is closed"))?;
    let done_shared = Arc::clone(&mailbox.shared);
    engine
        .submit(id, request, Box::new(mailbox))
        .map_err(|e| match e {
            // The engine's own failures (chat.zig:238-242)
            SubmitError::Busy => crate::errors::Refused::capacity("the engine is busy; retry shortly"),
            SubmitError::MemoryPressure => crate::errors::Refused::capacity(
                "the system is under critical memory pressure: the server takes no new requests until it eases; retry shortly",
            ),
            SubmitError::Closed => crate::errors::Refused::other("the scheduler is closed"),
            SubmitError::InvalidSpans => {
                crate::errors::Refused::request("the prompt span layout is invalid")
            }
            SubmitError::Stale => crate::errors::Refused::server(tensorfold_engine::STALE_MESSAGE),
            SubmitError::InvalidRequest => {
                crate::errors::Refused::request("the request does not match the loaded model")
            }
        })?;
    if let Some(entry) = cancel {
        let engine = Arc::clone(&engine);
        std::thread::Builder::new()
            .name("tf-stream-cancel".into())
            .spawn(move || loop {
                if done_shared.0.lock().unwrap().finished {
                    break;
                }
                if entry.is_asked() {
                    if !done_shared.0.lock().unwrap().finished {
                        engine.cancel(id);
                    }
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            })
            .ok();
    }
    Ok(StreamStart {
        id,
        receiver,
        prompt_len,
        thinking,
        think_end: text.think_end,
        stops: stop_strings,
        ignore_eos,
        effort,
        exact,
        drafts,
        engine: state
            .engine_info
            .as_ref()
            .map(|i| i.name.clone())
            .unwrap_or_default(),
        received: started,
        window: state
            .engine_info
            .as_ref()
            .map(|i| i.context_window)
            .unwrap_or(0),
        compaction: compaction.as_object().map(|_| compaction.clone()),
        token_stream,
        max_tokens,
        return_token_ids,
        message_starts,
        report_seed,
        seed,
    })
}

/// The engine's stop check, here: the newest tokens' text holds a stop
/// string. Upstream: `StopHook` (chat.zig:571) — the tail decoded fresh each
/// check, its length the longest stop's characters plus eight
/// (`reply_text.Stops.tail`); a decode that cannot happen reads as no stop.
struct StopHook {
    strings: Vec<String>,
    tail: usize,
    text: Arc<crate::Text>,
}

impl StopHook {
    fn new(strings: Vec<String>, text: Arc<crate::Text>) -> StopHook {
        let view: Vec<&str> = strings.iter().map(String::as_str).collect();
        let tail = crate::reply_text::Stops { strings: &view }.tail();
        StopHook { strings, tail, text }
    }
}

impl tensorfold_engine::StopCheck for StopHook {
    fn should_stop(&mut self, emitted: &[u32]) -> bool {
        let start = emitted.len().saturating_sub(self.tail);
        let text = self.text.tokenizer.decode(&emitted[start..]);
        self.strings.iter().any(|s| text.contains(s.as_str()))
    }
}

/// A reply's token SHA: SHA-256 of the comma-joined ids, the first six
/// bytes as lowercase hex. Upstream: `tokenSha` (tokens.zig:101).
fn token_sha256(tokens: &[u32]) -> String {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    for (i, t) in tokens.iter().enumerate() {
        if i > 0 {
            h.update(b",");
        }
        h.update(t.to_string().as_bytes());
    }
    let d = h.finalize();
    d.iter().map(|b| format!("{b:02x}")).collect()
}

/// A reply's short token SHA: the full hash's first six bytes (upstream
/// `tokens.zig:101 tokenSha`).
fn token_sha(tokens: &[u32]) -> String {
    token_sha256(tokens).chars().take(12).collect()
}

/// The reply's runtime and speculative objects (chat.zig:513-547): the
/// thinking and effort it ran under, the engine's name, the decode
/// timings from the prefill's end, the first token's wait, the token sha,
/// and the draft rounds' counters.
#[allow(clippy::too_many_arguments)]
fn runtime_objects(
    thinking: bool,
    effort: Option<&str>,
    engine: &str,
    exact: bool,
    drafts: bool,
    tokens: &[u32],
    stats: &tensorfold_engine::Stats,
    received: std::time::Instant,
    prefilled: Option<std::time::Instant>,
    first: Option<std::time::Instant>,
    finished: std::time::Instant,
) -> (Value, Value) {
    let decode_s = prefilled
        .map(|p| finished.duration_since(p).as_secs_f64().max(0.0))
        .unwrap_or(0.0);
    let decode_tokens = tokens.len().saturating_sub(1);
    let mut runtime = json!({
        "enable_thinking": thinking,
        "reasoning_effort": if !thinking {
            json!("none")
        } else {
            match effort {
                Some(e) => json!(e),
                None => Value::Null,
            }
        },
        "engine": engine,
        // The reply's decode seconds, as tokens_per_second divides them
        "tokens_per_second": if decode_s > 0.0 {
            decode_tokens as f64 / decode_s
        } else {
            0.0
        },
        "seconds": decode_s,
        "prefill_seconds": stats.prefill_seconds,
        "prefill_widths": stats.prefill_widths,
        "prefill_raised": stats.prefill_raised,
        "time_to_first_token": first.map(|f| f.duration_since(received).as_secs_f64()),
        "sampling": if exact { "exact" } else { "greedy" },
        "drafts": drafts,
        "token_sha": token_sha(tokens),
        "token_sha256": token_sha256(tokens),
        "min_rows": stats.min_rows,
    });
    if let Some(t) = stats.grammar {
        runtime["grammar_windows"] = json!(t.windows);
        runtime["grammar_fills"] = json!(t.fills);
        runtime["grammar_window_seconds"] = json!(t.window_ns as f64 / 1e9);
        runtime["grammar_fill_seconds"] = json!(t.fill_ns as f64 / 1e9);
    }
    if let Some(gpu) = stats.gpu_seconds {
        runtime["gpu_seconds"] = json!(gpu);
    }
    if let Some(v) = stats.memory_version {
        runtime["memory_version"] = json!(v);
    }
    if let Some(period) = stats.loop_period {
        runtime["loop"] = json!({"period": period});
    }
    let mut speculative = json!({
        "rounds": stats.rounds,
        "drafted": stats.drafted,
        "accepted": stats.accepted,
        "acceptance_rate": if stats.drafted > 0 {
            stats.accepted as f64 / stats.drafted as f64
        } else {
            0.0
        },
        "tokens_per_round": if stats.rounds > 0 {
            tokens.len() as f64 / stats.rounds as f64
        } else {
            0.0
        },
    });
    if !stats.telemetry_json.is_empty() {
        if let Ok(proposer) = serde_json::from_str::<Value>(&stats.telemetry_json) {
            speculative["proposer"] = proposer;
        }
    }
    (runtime, speculative)
}

/// `response_extras`: exact_mode, the matched stop, the runtime and the
/// draft counters, on the whole body and the streamed last chunk.
/// Upstream: `extras` (openai.zig:300).
pub(crate) fn response_extras(body: &mut Value, stop_sequence: Option<&str>, runtime: &Value, speculative: &Value) {
    body["exact_mode"] = json!("exact");
    if let Some(stop) = stop_sequence {
        body["stop_sequence"] = json!(stop);
    }
    body["tensorfold"] = runtime.clone();
    body["speculative"] = speculative.clone();
}

/// The reply to a body through whichever path the server runs (chat.zig:258's
/// `run`): compaction's when the server compacts, the plain generate
/// otherwise.
pub fn run(state: &AppState, body: &Value) -> Reply {
    match state.config.compact_at {
        Some(at) => crate::compact::run(state, body, at),
        None => generate(state, body),
    }
}

/// Upstream: `replyModel` (openai.zig:105) — the request's own model name
/// when it names a served id, else the served name. The chat bodies' `model`
/// and the Responses base's both read it.
pub fn reply_model(state: &AppState, body: &Value) -> String {
    if let Some(m) = body.get("model").and_then(Value::as_str) {
        if state.config.model_ids.iter().any(|known| known == m) {
            return m.to_string();
        }
    }
    state.config.served_name.clone()
}

/// The whole chat completion body the chat route sends and the Responses
/// route feeds its machine (openai.zig:376's `wholeBody`): the id, the
/// object, the created time, the model, the choice with the message and its
/// calls, the usage, and the response extras.
pub(crate) fn whole_body(
    id: &str,
    model: &str,
    created: u64,
    reply: &Reply,
    calls: Option<&[Value]>,
) -> Value {
    let mut whole = json!({
        "id": id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    // The content nulls when the reply calls a tool and left no
                    // prose (openai.zig:387)
                    "content": if calls.is_some() && reply.content.is_empty() {
                        Value::Null
                    } else {
                        Value::String(reply.content.clone())
                    },
                    "reasoning_content": if reply.reasoning.is_empty() {
                        Value::Null
                    } else {
                        Value::String(reply.reasoning.clone())
                    },
                    "tool_calls": if let Some(c) = calls { Value::Array(c.to_vec()) } else { Value::Null },
                },
                "finish_reason": reply.finish_reason,
                "logprobs": null,
            }],
            "usage": {
                "prompt_tokens": reply.prompt_tokens,
                "completion_tokens": reply.completion_tokens,
                "total_tokens": reply.prompt_tokens + reply.completion_tokens,
                "prompt_tokens_details": {"cached_tokens": reply.cached_tokens},
                "completion_tokens_details": {"reasoning_tokens": reply.reasoning_tokens},
            },
    });
    // response_extras (openai.zig:300): exact_mode, the matched stop, the
    // runtime and the draft counters
    response_extras(
        &mut whole,
        reply.stop_sequence.as_deref(),
        &reply.runtime,
        &reply.speculative,
    );
    // The logprobs ride the choice when the request asked
    // (openai.zig:395)
    if let Some(lp) = &reply.logprobs {
        whole["choices"][0]["logprobs"] = lp.clone();
    }
    whole
}

/// The reply with its usage and stop sequence filled (the OpenAI body's shape,
/// the Messages route's input). The finish_reason, prompt/completion counts,
/// reasoning and reasoning tokens come from generate; this adds what the
/// response bodies read.
pub fn generate_with(state: &AppState, body: &Value) -> Result<Reply, crate::errors::Refused> {
    generate_with_cancel_with_digest(state, body, None, None)
}

/// `generate_with` with the matched API key digest for `--cache-salt-per-key`
/// (upstream `openai.runNamed`'s `ofRequest(srv, input.cache_salt,
/// conn.key_digest)`).
pub fn generate_with_digest(
    state: &AppState,
    body: &Value,
    key_digest: Option<[u8; 32]>,
) -> Result<Reply, crate::errors::Refused> {
    generate_with_cancel_with_digest(state, body, None, key_digest)
}

/// `generate_with` with a cancel registry entry: the engine's request is
/// cancelled when the entry is asked (upstream chat_generation.zig's
/// `asked` check).
pub(crate) fn generate_with_cancel_with_digest(
    state: &AppState,
    body: &Value,
    cancel: Option<Arc<crate::cancel_ids::Entry>>,
    key_digest: Option<[u8; 32]>,
) -> Result<Reply, crate::errors::Refused> {
    let plan = crate::openai_plan::plan(state, true, body, None, false, None)?;
    let mut reply = match state.config.compact_at {
        Some(at) => crate::compact::run_planned_cancel(state, body, &plan, at, cancel, key_digest),
        None => match prepare_from_plan(state, body, &plan, key_digest, false) {
            Ok(prepared) => generate_prepared_cancel(state, prepared, cancel),
            Err(r) => failed_reply(r),
        },
    };
    if let Some(refused) = reply.failed.clone() {
        return Err(refused);
    }
    reply.usage = Some(json!({
        "prompt_tokens": reply.prompt_tokens,
        "completion_tokens": reply.completion_tokens,
        "total_tokens": reply.prompt_tokens + reply.completion_tokens,
        "prompt_tokens_details": {"cached_tokens": reply.cached_tokens},
        "completion_tokens_details": {"reasoning_tokens": reply.reasoning_tokens},
    }));
    Ok(reply)
}

/// The fields the routes pass the engine-side request checks: the body's
/// sampling-ish fields with the thinking fields beside them (openai.zig:139-
/// 155's passthrough set; the grammar fields and tool_call_required ride it
/// upstream too, with the features that read them).
const SAMPLING_KEYS: [&str; 16] = [
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "seed",
    "priority",
    "draft",
    "thinking_budget",
    "ignore_eos",
    "stop",
    // The grammar fields ride the same passthrough (openai.zig:146)
    "response_format",
    "guided_json",
    "guided_regex",
    "guided_choice",
    "guided_grammar",
    "structured_outputs",
];

/// The request's fields object: the sampling-ish passthrough with the
/// request's thinking fields (openai.zig:139-155).
pub(crate) fn fields_object(body: &Value, thinking_opts: &crate::fields::Thinking) -> Value {
    let mut fields = serde_json::Map::new();
    for k in SAMPLING_KEYS {
        if let Some(v) = body.get(k) {
            fields.insert(k.into(), v.clone());
        }
    }
    if let Some(e) = &thinking_opts.effort {
        fields.insert("reasoning_effort".into(), json!(e));
    }
    if let Some(on) = thinking_opts.enable {
        fields.insert("enable_thinking".into(), json!(on));
    }
    Value::Object(fields)
}

/// A request seed as the engine's u64: negative and huge ints wrap as two's
/// complement bits. Upstream: `seedBits` (server.zig:303).
pub(crate) fn seed_bits(v: Option<&Value>) -> u64 {
    match v {
        Some(Value::Number(n)) => n
            .as_u64()
            .or_else(|| n.as_i64().map(|i| i as u64))
            .unwrap_or(0),
        _ => 0,
    }
}

/// ``_resolve_sampling``: omitted or null fields keep the defaults; an
/// omitted seed is keyed to the prompt. Upstream: `resolveSampling`
/// (server.zig:135) — the server's default sampling merged under the
/// request's fields, the temperature gate (0 or less is greedy), the
/// greedy-only engine's refusal, the seed by bits or keyed to the prompt.
pub fn resolve_sampling(
    state: &AppState,
    fields: &Value,
    prompt_ids: &[u32],
) -> Result<Option<Sampling>, String> {
    resolve_sampling_with(state, fields, prompt_ids, false)
}

/// The defaults a request starts from: `--instruct-sampling`'s set for a
/// thinking-off chat that samples under it. Upstream:
/// `server.zig:242  pub fn samplingDefaults`.
fn sampling_defaults(state: &AppState, instruct: bool, fields: &Value) -> Option<Value> {
    let defaults = state.config.default_sampling.as_ref();
    if instruct {
        if let Some(set) = &state.config.instruct_sampling {
            let t = fields
                .get("temperature")
                .and_then(Value::as_f64)
                .or_else(|| set.get("temperature").and_then(Value::as_f64))
                .or_else(|| {
                    defaults
                        .and_then(|d| d.get("temperature"))
                        .and_then(Value::as_f64)
                })
                .unwrap_or(0.0);
            if t > 0.0 {
                return Some(set.clone());
            }
        }
    }
    defaults.cloned()
}

/// `resolve_sampling` with the request's thinking-off chat flag: the
/// `--instruct-sampling` set applies when the request samples.
pub fn resolve_sampling_with(
    state: &AppState,
    fields: &Value,
    prompt_ids: &[u32],
    instruct: bool,
) -> Result<Option<Sampling>, String> {
    let mut options = serde_json::Map::new();
    if let Some(defaults) = sampling_defaults(state, instruct, fields) {
        let defaults = &defaults;
        for (k, v) in crate::fields::parse_numbers(defaults)?
            .as_object()
            .into_iter()
            .flatten()
        {
            if !v.is_null() {
                options.insert(k.clone(), v.clone());
            }
        }
    }
    for (k, v) in crate::fields::parse_numbers(fields)?
        .as_object()
        .into_iter()
        .flatten()
    {
        if !v.is_null() {
            options.insert(k.clone(), v.clone());
        }
    }
    let temp = options.get("temperature").and_then(Value::as_f64).unwrap_or(0.0);
    if temp <= 0.0 {
        return Ok(None);
    }
    if state.engine_info.as_ref().is_some_and(|i| i.greedy_only) {
        let defaults_temp = state
            .config
            .default_sampling
            .as_ref()
            .and_then(|d| d.get("temperature"))
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        return Err(if defaults_temp > 0.0 {
            "this engine decodes greedily only and this server samples by default: send temperature 0, or serve with --temperature 0".into()
        } else {
            "this engine decodes greedily only: send temperature 0 or leave it out".into()
        });
    }
    let seed = match options.get("seed") {
        Some(s) => seed_bits(Some(s)),
        None => tensorfold_engine::sample_seed_for(prompt_ids, state.config.seed_salt),
    };
    Ok(Some(Sampling {
        seed,
        temperature: temp,
        top_k: options
            .get("top_k")
            .and_then(Value::as_i64)
            .unwrap_or(0)
            .clamp(0, u32::MAX as i64) as u32,
        top_p: options.get("top_p").and_then(Value::as_f64).unwrap_or(1.0),
        min_p: options.get("min_p").and_then(Value::as_f64).unwrap_or(0.0),
    }))
}

/// The no-room refusal's message (chat.zig:166): the context limit's
/// wording, the fitted window's note, the prompt's count.
fn context_no_room(window: i64, fitted: bool, n: i64) -> String {
    let fitted = if fitted {
        ", the most this server's memory budget fits"
    } else {
        ""
    };
    format!(
        "{} {window} tokens{fitted}, but the rendered prompt has {n} tokens and leaves no room for a reply, which exceeds the context window. Compact or shorten the conversation.",
        crate::errors::CONTEXT_LIMIT
    )
}

/// The reply-too-big refusal's message (chat.zig:168): the counts and the
/// two ways to fit.
fn context_too_big(window: i64, n: i64, limit: u32) -> String {
    format!(
        "{} {window} tokens, but the rendered prompt has {n} tokens and requests {limit} reply tokens, which exceeds the context window. Reduce the prompt to at most {} prompt tokens or request at most {} reply tokens, including chat template and thinking tokens.",
        crate::errors::CONTEXT_LIMIT,
        0.max(window - limit as i64),
        window - n
    )
}

/// (opener, lead, tail) of this template's tool calls. Upstream:
/// `Form` (server.zig:182) — the lead null when the opener alone is a token.
struct CallForm {
    opener: &'static str,
    lead: Option<String>,
    tail: Option<String>,
}

/// The form the rendered probe text shows. Upstream: `callForm`'s reading
/// (server.zig:194-201) — the last call opener before the probe's function
/// name (ties to the greater opener), the text between them the lead, the
/// one byte after the name the tail.
fn find_call_form(rendered: &str) -> Option<CallForm> {
    let at = rendered.rfind("tfprobe_fn")?;
    let mut best: Option<usize> = None;
    let mut opener: &str = "";
    for &(c, _) in crate::reply_text::CALLS.iter() {
        if let Some(s) = rendered[..at].rfind(c) {
            if best.is_none_or(|b: usize| s > b || (s == b && c > opener)) {
                best = Some(s);
                opener = c;
            }
        }
    }
    let s = best?;
    let end = at + "tfprobe_fn".len();
    Some(CallForm {
        opener,
        lead: Some(rendered[s + opener.len()..at].to_string()),
        tail: Some(if end < rendered.len() {
            rendered[end..end + 1].to_string()
        } else {
            String::new()
        }),
    })
}

/// This template's tool calls' form, read from a rendered probe call.
/// Upstream: `callForm` (server.zig:184) — an assistant tool call rendered
/// without thinking or a generation prompt; a render that fails reads as no
/// text; an opener the tokenizer knows alone counts when the probe shows no
/// name (server.zig:203).
fn call_form(text: &crate::Text) -> Option<CallForm> {
    let probe = json!([
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_0", "type": "function",
             "function": {"name": "tfprobe_fn", "arguments": {}}}
        ]},
    ]);
    let probe: Vec<Value> = probe.as_array().cloned().unwrap_or_default();
    let ids = tensorfold_core::render_ids(
        &text.template,
        &text.tokenizer,
        &probe,
        tensorfold_core::RenderOptions {
            add_generation_prompt: false,
            enable_thinking: false,
            tools: Some(&[]),
            reasoning_effort: None,
        },
    )
    .unwrap_or_default();
    let rendered = text.tokenizer.decode(&ids);
    if find_call_form(&rendered).is_some() {
        return find_call_form(&rendered);
    }
    for &(c, _) in crate::reply_text::CALLS.iter() {
        if text.tokenizer.special_token_id(c).is_some() {
            return Some(CallForm {
                opener: c,
                lead: None,
                tail: None,
            });
        }
    }
    None
}

/// The call gate a request's tool_choice asks for. Upstream:
/// `checkFeatures`'s gate branch (server.zig:162-178) — the required choice
/// needs a template that marks calls (its opener a token the tokenizer
/// knows) and an engine that enforces gates; the gate names the offered
/// tools for the XML form, and the think block it must open past.
fn call_gate(
    state: &AppState,
    text: &crate::Text,
    fields: &Value,
    active_tools: &[Value],
) -> Result<Option<tensorfold_engine::CallGate<'static>>, crate::errors::Refused> {
    let required = fields
        .get("tool_call_required")
        .is_some_and(crate::pyrepr::truthy);
    if active_tools.is_empty() || !required {
        return Ok(None);
    }
    let form = call_form(text);
    let opener = form
        .as_ref()
        .and_then(|f| text.tokenizer.special_token_id(f.opener));
    if opener.is_none() {
        return Err(crate::errors::Refused::request(format!(
            "tool_choice \"required\" or a named function needs a chat template that marks tool calls ({} or <|tool_call>), and this one does not: send \"auto\"",
            crate::tool_parse::OPENER
        )));
    }
    if !state.engine_info.as_ref().is_some_and(|i| i.call_gates) {
        return Err(crate::errors::Refused::request(
            "tool_choice \"required\" or a named function is not supported by this engine yet: send \"auto\"",
        ));
    }
    let lead = form.as_ref().and_then(|f| f.lead.clone()).unwrap_or_default();
    // The XML form (a lead before the name) completes a name from the
    // offered tools; the single-token form needs none (server.zig:168)
    let names: Vec<String> = if form.as_ref().and_then(|f| f.lead.as_ref()).is_some() {
        active_tools
            .iter()
            .map(crate::tool_specs::tool_name)
            .collect()
    } else {
        Vec::new()
    };
    // The think block the answer opens past (server.zig:169-173): the
    // markers' open token, else the plain think opener
    let think_open = if !text.markers.open.is_empty() {
        text.tokenizer.encode(text.markers.open).first().copied()
    } else {
        text.tokenizer.special_token_id(crate::reply_text::THINK_OPEN)
    };
    let leaked_names: Vec<&'static str> = names
        .iter()
        .map(|n| Box::leak(n.clone().into_boxed_str()) as &'static str)
        .collect();
    Ok(Some(tensorfold_engine::CallGate {
        opener: opener.unwrap(),
        lead: Box::leak(lead.into_boxed_str()),
        tail: Box::leak(
            form.as_ref()
                .and_then(|f| f.tail.clone())
                .unwrap_or_default()
                .into_boxed_str(),
        ),
        names: Box::leak(leaked_names.into_boxed_slice()),
        think_open,
        think_end: text.think_end,
    }))
}

/// The reply-token limit: the request's max_tokens, else its
/// max_completion_tokens, else the server's default; 0 means the default,
/// less than 1 clamps to 1 (chat.zig:151's limit math over openai.zig:134-
/// 139's read).
fn max_tokens_of(state: &AppState, body: &Value) -> (bool, u32) {
    let first = body.get("max_tokens").filter(|v| crate::pyrepr::truthy(v));
    let max = first.or_else(|| body.get("max_completion_tokens"));
    let named = max.is_some();
    let named_value: Option<i64> = match max {
        None => None,
        Some(Value::Number(n)) => Some(n.as_i64().unwrap_or(if n.to_string().starts_with('-') {
            -1
        } else {
            i32::MAX as i64
        })),
        // a truthy non-number: upstream stores 0, which means the default
        Some(_) => Some(0),
    };
    let limit = match named_value {
        Some(v) if v != 0 => v,
        _ => state.config.default_max_tokens,
    };
    let limit = limit.max(1);
    (named, limit.min(u32::MAX as i64) as u32)
}

/// The rendered prompt's token count (anthropic.zig:47 countTokens).
pub fn count_tokens(state: &AppState, body: &Value) -> Result<usize, String> {
    let Some(text) = state.text.as_ref() else {
        return Err(state.engineless_problem.clone());
    };
    let messages = body
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(|| crate::errors::Refused::request("messages must be a list"))?;
    // The thinking fields as the count renders them (anthropic.zig:51:
    // thinkingFields; the switch orelse the server's config, the effort
    // through effortFor)
    let levels: Vec<&str> = text.effort_levels.iter().map(String::as_str).collect();
    let thinking_opts = crate::fields::thinking_fields(body, &levels).map_err(crate::errors::Refused::request)?;
    let prefill = body.get("continue_final_message").is_some();
    let thinking = thinking_opts
        .enable
        .unwrap_or(state.config.enable_thinking && !prefill);
    let effort = thinking_opts
        .effort
        .as_deref()
        .or(state.config.reasoning_effort.as_deref())
        .map(|e| crate::fields::coerce_effort(e, &levels).to_string());
    // The tools the template offers (anthropic.zig:53)
    let active_tools = crate::tool_specs::active(body.get("tools"), body.get("tool_choice"))?;
    // the messages normalize for this template (upstream anthropic.zig:54:
    // messages_mod.normalize before prompt.renderIds — the late system
    // re-rolls in the count the way the serve walk re-rolls it)
    let normalized = crate::messages::normalize(
        Some(&Value::Array(messages.clone())),
        text.late_system,
        text.needs_user_after_tool,
    )
    .map_err(crate::errors::Refused::request)?;
    let normalized = crate::messages::tool_arguments(normalized);
    if prefill {
        return prefill_ids(
            state,
            text,
            &normalized,
            &active_tools,
            thinking,
            effort.as_deref(),
        )
        .map(|ids| ids.len())
        .map_err(|r| r.message);
    }
    tensorfold_core::render_ids(
        &text.template,
        &text.tokenizer,
        &normalized,
        tensorfold_core::RenderOptions {
            add_generation_prompt: true,
            enable_thinking: thinking,
            reasoning_effort: effort.as_deref(),
            tools: Some(&active_tools),
        },
    )
    .map_err(|e| e.to_string())
    .map(|ids| ids.len())
}

/// The latest user exchange kept for the background in-flight learner
/// (upstream `chat.zig:439`'s `lastExchange` and `input.fields`).
#[derive(Clone)]
pub struct LearnExchange {
    pub prev_assistant: Option<String>,
    pub user: String,
    pub fields: Value,
}

/// The text of a message's content: a string, or its text parts joined with
/// newlines; trimmed and empty as None (upstream `extractMsgText`).
fn extract_msg_text(msg: &Value) -> Option<String> {
    let content = msg.get("content")?;
    let text = match content {
        Value::String(s) => s.clone(),
        Value::Array(parts) => {
            let mut parts_text: Vec<String> = Vec::new();
            for part in parts {
                if let Some(s) = part.get("text").and_then(Value::as_str) {
                    parts_text.push(s.to_string());
                }
            }
            parts_text.join("\n")
        }
        _ => return None,
    };
    let trimmed = text.trim_matches([' ', '\t', '\r', '\n']);
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

/// The latest `(prev_assistant, user)` exchange of `messages` (upstream
/// `chat.zig:180 lastExchange`).
pub(crate) fn last_exchange(messages: &[Value]) -> Option<(Option<String>, String)> {
    let mut user_idx = None;
    let mut user_txt = String::new();
    for i in (0..messages.len()).rev() {
        let Some(role) = messages[i].get("role").and_then(Value::as_str) else {
            continue;
        };
        if role == "user" {
            user_txt = extract_msg_text(&messages[i])?;
            user_idx = Some(i);
            break;
        }
    }
    let ui = user_idx?;
    let mut prev_asst: Option<String> = None;
    for j in (0..ui).rev() {
        let Some(role) = messages[j].get("role").and_then(Value::as_str) else {
            continue;
        };
        if role == "assistant" {
            prev_asst = extract_msg_text(&messages[j]);
            break;
        }
    }
    Some((prev_asst, user_txt))
}

/// A request rendered and checked but not submitted. Upstream: chat.zig:131
/// `Prepared` — it holds what the reply's finish needs beside the request,
/// and (upstream's `preparing` aside, which the port's eager submit does not
/// carry) nothing else.
pub struct Prepared {
    pub request: Box<Request<'static>>,
    pub prompt_len: usize,
    pub thinking: bool,
    pub effort: Option<String>,
    /// A sampling config rode the request (the runtime's "exact").
    pub exact: bool,
    pub drafts: bool,
    /// The tools the template offered (the streamed bridge parses with
    /// them).
    pub tools: Vec<Value>,
    pub stops: Vec<String>,
    pub ignore_eos: bool,
    pub logprobs_count: Option<u8>,
    /// ``kept_probs: true``: each logprob entry also carries its kept set.
    pub kept_probs: bool,
    /// The request's sampling for kept-set projection (None: greedy).
    pub logprob_sampling: Option<Sampling>,
    /// ``/v1/completions``' ``prompt_logprobs`` count (echo's prompt rows ride
    /// the request separately).
    pub prompt_logprobs: Option<u8>,
    /// ``echo: true`` on /v1/completions: the reply starts with the prompt.
    pub echo: bool,
    /// ``echo`` with a zero token limit: the reply is the prompt alone.
    pub prompt_only: bool,
    pub received: std::time::Instant,
    /// Include the reply's token ids in `runtime.token_ids` (upstream
    /// return_token_ids request field, read by slide corrections).
    pub return_token_ids: bool,
    /// The latest user exchange for the background in-flight learner, when
    /// this request may take one (chat messages, not untaught or background).
    pub learn_exchange: Option<LearnExchange>,
    /// Each image part's tower input size, in part order (upstream
    /// chat.zig:250 `frames`), read by the OCR page loop.
    pub frames: Vec<Option<tensorfold_engine::vision::Size>>,
    /// Whether this is a chat request (the cache-why `message` field is chat only).
    pub is_chat: bool,
    /// tensorfold token streams version 1 requested.
    pub token_stream: bool,
    /// Exact rendered message starts for the cache-why `message` field and
    /// prompt-cache cuts (upstream `Request.message_starts`).
    pub message_starts: Vec<u32>,
    /// `n` above 1: the runtime carries the choice's drawn/derived seed.
    pub report_seed: bool,
    pub seed: Option<u64>,
}

/// The failed Reply every refusal path answers with.
pub(crate) fn failed_reply(refused: crate::errors::Refused) -> Reply {
    Reply {
        thinking: false,
        effort: None,
        reasoning: String::new(),
        content: String::new(),
        tool_calls: None,
        finish_reason: "stop",
        prompt_tokens: 0,
        cached_tokens: 0,
        completion_tokens: 0,
        reasoning_tokens: 0,
        usage: None,
        stop_sequence: None,
        logprobs: None,
        runtime: Value::Null,
        speculative: Value::Null,
        prompt_logprobs: None,
        prompt_rows: None,
        failed: Some(refused),
    }
}

/// The expanded prompt, history length, engine images, cache key and frames.
type ExpandedImages = (
    Vec<u32>,
    usize,
    Vec<tensorfold_engine::Image<'static>>,
    Vec<u32>,
    Vec<Option<tensorfold_engine::vision::Size>>,
);

/// Expands rendered image placeholders to image tokens, their engine images,
/// cache key and per-part frames; no vision means the prompt is unchanged.
/// Port of upstream prompt.zig:231 (`images.expandWith`).
fn expand_images(
    state: &AppState,
    messages: &[Value],
    ids: Vec<u32>,
    history: usize,
) -> Result<ExpandedImages, crate::errors::Refused> {
    let Some(vision) = state.engine_info.as_ref().and_then(|i| i.vision.as_ref()) else {
        return Ok((ids, history, Vec::new(), Vec::new(), Vec::new()));
    };
    let Some(text) = state.text.as_ref() else {
        return Ok((ids, history, Vec::new(), Vec::new(), Vec::new()));
    };
    let limits = crate::images::ByteLimits::default();
    let msgs = Value::Array(messages.to_vec());
    let expanded = if state.fetches_urls() {
        let getter = |u: &str, max: usize, deadline: i128, kinds: &[&str]| {
            let _ = (max, deadline, kinds);
            state.fetch_url(u)
        };
        let fetch = crate::images::Fetch { get: &getter };
        crate::images::expand_with(
            Some(vision.as_ref()),
            Some(&fetch),
            text,
            &msgs,
            &ids,
            history,
            limits,
        )?
    } else {
        crate::images::expand_with(Some(vision.as_ref()), None, text, &msgs, &ids, history, limits)?
    };
    match expanded {
        Some(x) => {
            let images: Vec<tensorfold_engine::Image<'static>> = x
                .images
                .into_iter()
                .map(|im| tensorfold_engine::Image {
                    pixels: Box::leak(im.pixels.into_boxed_slice()),
                    gh: im.gh,
                    gw: im.gw,
                    at: im.at,
                    tokens: im.tokens,
                    content_size: im.content_size,
                    hash: im.hash,
                })
                .collect();
            Ok((x.ids, x.history_len, images, x.cache_key, x.frames))
        }
        None => Ok((ids, history, Vec::new(), Vec::new(), Vec::new())),
    }
}

/// ``render_prompt_ids`` (prompt.zig:15): messages rendered, and a dangling
/// think opener closed — with thinking off and a generation prompt, a
/// template that ends its prompt on the opener gains the close token, so
/// the reply starts in its content (prompt.zig:27-30).
pub(crate) fn render_prompt(
    text: &crate::Text,
    messages: &[Value],
    thinking: bool,
    effort: Option<&str>,
    generation: bool,
    tools: &[Value],
) -> Result<Vec<u32>, crate::errors::Refused> {
    render_prompt_with_starts(text, messages, thinking, effort, generation, tools)
        .map(|(ids, _)| ids)
}

/// `render_prompt` and the exact rendered message starts
/// (upstream `prompt.zig:15  renderPromptIds` + `message_starts.zig`).
pub(crate) fn render_prompt_with_starts(
    text: &crate::Text,
    messages: &[Value],
    thinking: bool,
    effort: Option<&str>,
    generation: bool,
    tools: &[Value],
) -> Result<(Vec<u32>, Vec<u32>), crate::errors::Refused> {
    // The template that cannot read defer_loading lists only the tools it shows
    // (deferred_tools.zig:27 shown; model_text.zig:231).
    let deferred_native = crate::deferred_tools::native(text.template.source());
    let shown: Vec<Value> = if deferred_native || tools.is_empty() {
        Vec::new()
    } else {
        match crate::deferred_tools::shown(Some(&Value::Array(tools.to_vec()))) {
            Some(Value::Array(list)) => list,
            _ => Vec::new(),
        }
    };
    let template_tools: &[Value] = if deferred_native { tools } else { &shown };
    let render_options = tensorfold_core::RenderOptions {
        add_generation_prompt: generation,
        enable_thinking: thinking,
        reasoning_effort: if thinking { effort } else { None },
        tools: if template_tools.is_empty() { None } else { Some(template_tools) },
    };
    let (rendered, marks) = text
        .template
        .render_with_marks(messages, render_options)
        .map_err(|e| crate::errors::Refused::server(format!("the template: {e}")))?;
    let mut ids = text.tokenizer.encode(&rendered);
    if !thinking && generation && !ids.is_empty() {
        let last = text.tokenizer.decode(&ids[ids.len() - 1..]);
        // The opener the reply writes itself (prompt.zig:29): the separate
        // constant, not the markers' own open, which templates that use
        // these markers leave empty
        if crate::reply_text::py_strip(&last) == crate::reply_text::THINK_OPEN {
            if let Some(close) =
                text.tokenizer.special_token_id(crate::reply_text::THINK_MARKERS.close)
            {
                ids.push(close);
            }
        }
    }
    let starts = if marks.is_empty() {
        Vec::new()
    } else {
        crate::message_starts::tokens(&text.tokenizer, &rendered, &[], &ids, &marks, false)
    };
    Ok((ids, starts))
}

/// The prompt that continues the final assistant message: its turn as the
/// template renders it, up to its text's end.
///
/// Upstream: `prefill.zig:79  pub fn ids`.
fn prefill_ids(
    state: &AppState,
    text: &crate::Text,
    messages: &[Value],
    tools: &[Value],
    thinking: bool,
    effort: Option<&str>,
) -> Result<Vec<u32>, crate::errors::Refused> {
    if thinking
        && state
            .engine_info
            .as_ref()
            .is_some_and(|i| i.reasoning)
    {
        return Err(crate::errors::Refused::request(crate::prefill::THINKING_ON));
    }
    let final_list = Value::Array(messages.to_vec());
    let final_text = crate::prefill::final_text(&final_list)
        .map_err(crate::errors::Refused::request)?
        .to_string();
    if crate::reply_text::py_strip(&final_text).is_empty() {
        return Err(crate::errors::Refused::request(crate::prefill::TRAILING));
    }
    let opts = tensorfold_core::RenderOptions {
        add_generation_prompt: false,
        enable_thinking: thinking,
        reasoning_effort: if thinking { effort } else { None },
        tools: if tools.is_empty() { None } else { Some(tools) },
    };
    let whole = text
        .template
        .render(messages, opts)
        .map_err(|e| crate::errors::Refused::request(format!("{e}")))?;
    let mut marked_list = messages.to_vec();
    if let Some(last) = marked_list.last_mut() {
        if let Some(obj) = last.as_object_mut() {
            obj.insert(
                "content".into(),
                Value::String(format!("{final_text}{}", crate::prefill::PROBE)),
            );
        }
    }
    let marked = text
        .template
        .render(&marked_list, opts)
        .map_err(|e| crate::errors::Refused::request(format!("{e}")))?;
    let at = crate::prefill::cut(&whole, &marked, &final_text, true)
        .ok_or_else(|| crate::errors::Refused::request(crate::prefill::REWRITTEN))?;
    Ok(text.tokenizer.encode(&whole[..at]))
}

/// The continued conversation before the final message, when it prefixes the
/// continued prompt. Upstream: `prefill.zig:121  fn before`.
fn prefill_history(
    text: &crate::Text,
    messages: &[Value],
    tools: &[Value],
    thinking: bool,
    effort: Option<&str>,
    prompt_ids: &[u32],
) -> usize {
    if messages.len() < 2 {
        return 0;
    }
    let Ok(history) = render_prompt(
        text,
        &messages[..messages.len() - 1],
        thinking,
        effort,
        false,
        tools,
    ) else {
        return 0;
    };
    if !history.is_empty()
        && history.len() < prompt_ids.len()
        && prompt_ids[..history.len()] == history[..]
    {
        history.len()
    } else {
        0
    }
}

/// The history a prompt shares with the conversation without its generation
/// suffix (prompt.zig:104-108): the no-generation render's length when it
/// prefixes the prompt; a template without a suffix falls to the prompt
/// less one, so nothing retains everything.
fn history_len(prompt: &[u32], history: &[u32]) -> usize {
    if !history.is_empty() && history.len() < prompt.len() && prompt[..history.len()] == history[..]
    {
        return history.len();
    }
    if prompt.len() > 1 && prompt == history {
        return prompt.len() - 1;
    }
    0
}

/// Where the latest user message's text starts (prompt.zig:111): the prompt
/// and a probe there agree to it — the user's content swapped for the
/// invisible separator.
pub(crate) fn rewind_len(
    text: &crate::Text,
    messages: &[Value],
    tools: &[Value],
    prompt: &[u32],
    thinking: bool,
    effort: Option<&str>,
) -> usize {
    rewind_len_within(text, messages, messages.len(), tools, prompt, thinking, effort)
}

/// The same walk over the cached history's span alone (upstream
/// prompt.zig:98's `real_count` — a warm continuation's later messages sit
/// outside the cache the rewind names).
pub(crate) fn rewind_len_within(
    text: &crate::Text,
    messages: &[Value],
    real_count: usize,
    tools: &[Value],
    prompt: &[u32],
    thinking: bool,
    effort: Option<&str>,
) -> usize {
    let real_count = real_count.min(messages.len());
    let Some(user_index) = (0..real_count).rev().find(|&i| {
        messages[i]
            .get("role")
            .and_then(Value::as_str)
            .is_some_and(|r| r == "user")
    }) else {
        return 0;
    };
    let mut list = messages.to_vec();
    let Some(user) = messages[user_index].as_object() else {
        return 0;
    };
    let mut probed = user.clone();
    probed.insert("content".into(), json!("\u{2063}probe"));
    list[user_index] = Value::Object(probed);
    let Ok(probe) = render_prompt(text, &list, thinking, effort, true, tools) else {
        return 0;
    };
    match prompt
        .iter()
        .zip(&probe)
        .position(|(a, b)| a != b)
        .unwrap_or(prompt.len().min(probe.len()))
    {
        i if i < prompt.len() => i,
        _ => 0,
    }
}

/// A reusable system prefix, found with a probe in place of the first user
/// message; zero below 512 tokens (prompt.zig:127).
fn system_prefix_len(
    text: &crate::Text,
    messages: &[Value],
    tools: &[Value],
    prompt: &[u32],
    thinking: bool,
    effort: Option<&str>,
) -> usize {
    let Some(first_user) = messages
        .iter()
        .position(|m| m.get("role").and_then(Value::as_str) == Some("user"))
    else {
        return 0;
    };
    let mut probe: Vec<Value> = messages[..first_user].to_vec();
    probe.push(json!({"role": "user", "content": "\u{2063}probe"}));
    let Ok(other) = render_prompt(text, &probe, thinking, effort, true, tools) else {
        return 0;
    };
    let shared = prompt
        .iter()
        .zip(&other)
        .take_while(|(a, b)| a == b)
        .count();
    if shared >= 512 {
        shared
    } else {
        0
    }
}

/// The template's generation prompt (prompt.zig:36): what a probe
/// conversation renders past its history, with and without thinking.
pub(crate) fn generation_prompt(
    text: &crate::Text,
    thinking: bool,
) -> Vec<u32> {
    let talk = vec![json!({"role": "user", "content": "x"})];
    let normalized = crate::messages::normalize(Some(&Value::Array(talk)), "system", false)
        .unwrap_or_default();
    let normalized = crate::messages::tool_arguments(normalized);
    let with = render_prompt(text, &normalized, thinking, None, true, &[]).unwrap_or_default();
    let without = render_prompt(text, &normalized, thinking, None, false, &[]).unwrap_or_default();
    if without.len() >= with.len() || with[..without.len()] != without[..] {
        return Vec::new();
    }
    with[without.len()..].to_vec()
}

/// Earlier replies' decoded rows: from each turn's generation prompt end
/// through its closing stop token (prompt.zig:52). The engine keys cached
/// decode states by them.
pub(crate) fn reply_spans(text: &crate::Text, prompt: &[u32]) -> Vec<[u32; 2]> {
    if text.eos.is_empty() {
        return Vec::new();
    }
    let openers = &text.generation_prompts;
    let mut spans = Vec::new();
    let mut i = 0;
    while i < prompt.len() {
        let mut start: Option<usize> = None;
        let mut at_min = prompt.len();
        for o in openers {
            if o.is_empty() {
                continue;
            }
            if let Some(at) = prompt[i..]
                .windows(o.len())
                .position(|w| w == o)
                .map(|at| at + i)
            {
                if at < at_min {
                    at_min = at;
                    start = Some(at + o.len());
                }
            }
        }
        let Some(first) = start else { break };
        let Some(end) = prompt[first..]
            .iter()
            .position(|t| text.eos.contains(t))
            .map(|e| e + first)
        else {
            break;
        };
        spans.push([first as u32, (end + 1) as u32]);
        i = end + 1;
    }
    spans
}

/// Render ``body`` and run every check that can refuse it. Upstream:
/// chat.zig:145's `prepare`.
pub(crate) fn prepare(state: &AppState, raw: &Value) -> Result<Prepared, crate::errors::Refused> {
    prepare_with_digest(state, raw, None)
}

/// `prepare` for `serve --check-request`: the request log stays untouched
/// (upstream `request_check.zig:31`'s `skip_request_log = true`).
#[cfg(test)]
pub(crate) fn prepare_for_check(
    state: &AppState,
    raw: &Value,
) -> Result<Prepared, crate::errors::Refused> {
    prepare_inner_with(state, raw, None, None, true)
}

/// `prepare` with the matched API key digest for `--cache-salt-per-key`:
/// the body's `cache_salt` field mixed with the key (upstream
/// `openai.plan`'s `cache_salt.field` + `openai.runNamed`'s `ofRequest`).
pub(crate) fn prepare_with_digest(
    state: &AppState,
    raw: &Value,
    key_digest: Option<[u8; 32]>,
) -> Result<Prepared, crate::errors::Refused> {
    prepare_inner(state, raw, key_digest, None)
}

/// `prepare` with an already-resolved salt (the body's `cache_salt` field was
/// resolved by the caller, e.g. compaction's note rounds or Cortheon's
/// rounds).
pub(crate) fn prepare_with_salt(
    state: &AppState,
    raw: &Value,
    salt: u64,
) -> Result<Prepared, crate::errors::Refused> {
    prepare_inner(state, raw, None, Some(salt))
}

fn prepare_inner(
    state: &AppState,
    raw: &Value,
    key_digest: Option<[u8; 32]>,
    explicit_salt: Option<u64>,
) -> Result<Prepared, crate::errors::Refused> {
    prepare_inner_with(state, raw, key_digest, explicit_salt, false)
}

fn prepare_inner_with(
    state: &AppState,
    raw: &Value,
    key_digest: Option<[u8; 32]>,
    explicit_salt: Option<u64>,
    skip_request_log: bool,
) -> Result<Prepared, crate::errors::Refused> {
    // ``parseNumbers`` first (openai.zig:120): a body that is not an
    // object fails there as Python's AttributeError does (the Other
    // kind, the bare message), before the messages read
    crate::fields::require_object(raw)?;
    crate::fields::parse_numbers(raw).map_err(crate::errors::Refused::request)?;
    // Upstream's normalize happens at the route's plan (openai.zig:126) —
    // a missing messages the normalize's own refusal (the non-empty
    // wording); compaction assembles its own already-normalized list and
    // hands it straight to the prepare below (compact.zig:176's
    // chat.prepare).
    let normalized = crate::messages::normalize_with(
        raw.get("messages"),
        state
            .text
            .as_ref()
            .map(|t| t.late_system)
            .unwrap_or("system"),
        state
            .text
            .as_ref()
            .map(|t| t.needs_user_after_tool)
            .unwrap_or_default(),
        state.media(),
    )
    .map_err(crate::errors::Refused::request)?;
    let normalized = crate::messages::tool_arguments(normalized);
    prepare_messages_with(state, raw, &normalized, key_digest, explicit_salt, skip_request_log)
}

fn prepare_messages_with(
    state: &AppState,
    raw: &Value,
    normalized: &[Value],
    key_digest: Option<[u8; 32]>,
    explicit_salt: Option<u64>,
    skip_request_log: bool,
) -> Result<Prepared, crate::errors::Refused> {
    let received = std::time::Instant::now();
    let Some(text) = state.text.as_ref() else {
        return Err(crate::errors::Refused::request(state.engineless_problem.clone()));
    };
    if state.engine.is_none() {
        return Err(crate::errors::Refused::request(state.engineless_problem.clone()));
    }
    // The body with its numeric fields as numbers (openai.zig:120's
    // parseNumbers read): everything downstream reads the coerced copy
    let body = match crate::fields::parse_numbers(raw) {
        Ok(b) => b,
        Err(m) => return Err(crate::errors::Refused::request(m)),
    };
    let body = &body;
    let _ = skip_request_log; // logging belongs to the plan stage (openai.zig:122-134).
    // The request's salt (openai.zig:176's `cache_salt.field`, then
    // `runNamed`'s `ofRequest` with the matched key digest).
    let salt = match explicit_salt {
        Some(salt) => salt,
        None => crate::cache_salt::request_salt(
            &state.tool_ids,
            state.config.cache_salt_per_key,
            raw,
            key_digest,
        )?,
    };
    // A malformed grammar, or one beside a required call, refused before
    // anything else (openai.zig:145's grammar.refusal)
    if let Err(m) = crate::grammar::refusal(body) {
        return Err(crate::errors::Refused::request(m));
    }
    // Deferred tool references resolve against every offered tool, as text
    // where the template cannot read them (openai.zig:143).
    let template_reads = crate::deferred_tools::native(text.template.source());
    let resolved = crate::deferred_tools::resolve(
        &Value::Array(normalized.to_vec()),
        raw.get("tools"),
        template_reads,
    )?;
    let mut normalized_owned: Vec<Value> = resolved.as_array().cloned().unwrap_or_default();
    if state.engine_info.as_ref().is_some_and(|i| i.name == "flashnext-zig") {
        crate::messages::order_parallel_results(&mut normalized_owned);
    }
    let messages: &[Value] = &normalized_owned;
    let (named_max, max_tokens) = max_tokens_of(state, body);
    // The tools the template offers (tool_specs.zig:58's active): none for
    // "none", only the named one for a named function
    let active_tools = match crate::tool_specs::active(body.get("tools"), body.get("tool_choice")) {
        Ok(tools) => tools,
        Err(m) => return Err(crate::errors::Refused::other(m)),
    };
    // logprobs (openai.zig:124-125): the rows need each token's exact bytes;
    // 0.6.6's set — nonstreamed chat without tools, stop strings, structured
    // output or a thinking budget (openai.zig:152-158)
    let exact_bytes = body.get("logprobs").is_some_and(crate::pyrepr::truthy)
        && state.engine_info.as_ref().is_some_and(|i| i.logprobs)
        && text.tokenizer.token_bytes(0).is_some();
    let logprobs_count = match crate::fields::probability_options(body, exact_bytes) {
        Ok(count) => count,
        Err(m) => return Err(crate::errors::Refused::request(m)),
    };
    if logprobs_count.is_some()
        && (body.get("stream").is_some_and(crate::pyrepr::truthy)
            || !active_tools.is_empty()
            || body.get("stop").is_some_and(crate::pyrepr::truthy)
            || body.get("thinking_budget").is_some_and(crate::pyrepr::truthy)
            || crate::grammar::FIELDS
                .iter()
                .any(|k| body.get(k).is_some_and(crate::pyrepr::truthy)))
    {
        return Err(crate::errors::Refused::request(
            "logprobs support nonstreamed chat without tools, stop strings, structured output or a thinking budget",
        ));
    }
    // The thinking fields (fields.zig:199's thinkingFields): the request's
    // switch and effort, the effort coerced against the template's levels.
    // The switch falls to the server's config; the effort to the server's
    // own (server.zig:130's effortFor).
    let levels: Vec<&str> = text.effort_levels.iter().map(String::as_str).collect();
    let thinking_opts = match crate::fields::thinking_fields(body, &levels) {
        Ok(t) => t,
        Err(m) => return Err(crate::errors::Refused::request(m)),
    };
    // A continued final message (continue_final_message / a Messages
    // prefill): validated before rendering, and the server's thinking default
    // is off for it (prefill.zig:24, chat.zig:271).
    let prefill = crate::prefill::asked(body, &Value::Array(messages.to_vec()))
        .map_err(crate::errors::Refused::request)?;
    let thinking = thinking_opts
        .enable
        .unwrap_or(state.config.enable_thinking && !prefill);
    let effort = thinking_opts
        .effort
        .as_deref()
        .or(state.config.reasoning_effort.as_deref())
        .map(|e| crate::fields::coerce_effort(e, &levels).to_string());
    // The request's fields object (openai.zig:139-155): the sampling-ish
    // passthrough with the thinking fields, and the required-call flag a
    // tool_choice that demands one sets (openai.zig:154)
    let mut fields = fields_object(body, &thinking_opts);
    if !active_tools.is_empty()
        && crate::tool_specs::choice_requires_call(body.get("tool_choice"))
    {
        fields["tool_call_required"] = json!(true);
    }
    let (rendered_ids, mut message_starts) = if prefill {
        (
            prefill_ids(state, text, messages, &active_tools, thinking, effort.as_deref())?,
            Vec::new(),
        )
    } else {
        render_prompt_with_starts(
            text,
            messages,
            thinking,
            effort.as_deref(),
            true,
            &active_tools,
        )?
    };
    if rendered_ids.is_empty() {
        return Err(crate::errors::Refused::request("the rendered prompt is empty"));
    }
    // The prompt-cache fields (prompt.zig:104-125 + chat.zig:173-176): the
    // history a follow-up shares, where the latest user message starts (a
    // caching engine), the reusable system prefix with the shared-prefix
    // cuts. With image input, placeholders expand to image tokens before
    // the window, chunks and cache see it; no rewind is kept.
    let base_history = if prefill {
        prefill_history(
            text,
            messages,
            &active_tools,
            thinking,
            effort.as_deref(),
            &rendered_ids,
        )
    } else {
        let no_generation =
            render_prompt(text, messages, thinking, effort.as_deref(), false, &active_tools)?;
        history_len(&rendered_ids, &no_generation)
    };
    let (ids, history, images, cache_key, frames) =
        expand_images(state, messages, rendered_ids, base_history)?;
    if !images.is_empty() {
        message_starts.clear();
    }
    let rewind = if images.is_empty() && state.engine_info.as_ref().is_some_and(|i| i.prompt_cache) {
        rewind_len(text, messages, &active_tools, &ids, thinking, effort.as_deref())
    } else {
        0
    };
    let system_len = system_prefix_len(
        text,
        messages,
        &active_tools,
        &ids,
        thinking,
        effort.as_deref(),
    );
    let shared: Vec<u32> = [system_len as i64 - 2048, system_len as i64 - 512, system_len as i64]
        .into_iter()
        .filter(|cut| *cut >= 512)
        .map(|cut| cut as u32)
        .collect();
    // The prefill chunk starts (chunk_plan.zig:50's withCut): a cut just
    // before the conversation's own text, so a fresh session resumes its
    // whole harness (chat.zig:192)
    let chunk_starts = state.chunk_plan.starts(&ids);
    let cut = if state.chunk_plan.step > 0 && system_len > 0 {
        (system_len as u32).saturating_sub(1)
    } else {
        0
    };
    let chunks = crate::chunk_plan::with_cut(
        &chunk_starts,
        cut,
        ids.len(),
        state.chunk_plan.min_chunk,
    );
    // The earlier replies' spans, from the tokens alone (chat.zig:193):
    // cached states are keyed by them
    let spans: Vec<tensorfold_engine::Span> = reply_spans(text, &ids)
        .into_iter()
        .map(|[start, end]| tensorfold_engine::Span { start, end })
        .collect();
    let learn_exchange = if !normalized.is_empty()
        && body.get("untaught").and_then(Value::as_bool) != Some(true)
        && body.get("priority").and_then(Value::as_str) != Some("background")
    {
        last_exchange(normalized).map(|(prev_assistant, user)| LearnExchange {
            prev_assistant,
            user,
            fields: body.clone(),
        })
    } else {
        None
    };
    finish_prepare(
        state,
        body,
        text,
        fields,
        ids,
        history,
        rewind,
        shared,
        chunks,
        spans,
        message_starts,
        thinking,
        effort,
        active_tools,
        named_max,
        max_tokens,
        logprobs_count,
        received,
        learn_exchange,
        images,
        cache_key,
        frames,
        true,
        Vec::new(),
        None,
        false,
        false,
        salt,
        0,
    )
}

/// `prepare` over a body already validated by `openai_plan::plan`: the
/// route's plan-stage checks (numbers, messages, deferred/active tools,
/// logprobs, thinking, prefill, grammar, fields) are not repeated; the plan's
/// resolved messages, tools, fields, prefill, scope and salt feed the render.
pub(crate) fn prepare_from_plan(
    state: &AppState,
    raw: &Value,
    plan: &crate::openai_plan::Plan,
    key_digest: Option<[u8; 32]>,
    skip_request_log: bool,
) -> Result<Prepared, crate::errors::Refused> {
    let messages = plan.messages.as_array().cloned().unwrap_or_default();
    prepare_from_plan_with_messages(
        state,
        raw,
        plan,
        messages,
        key_digest,
        None,
        skip_request_log,
    )
}

/// `prepare_from_plan` over a replacement message list: compaction's rebuilt
/// conversation reuses the plan's resolved fields, tools and thinking switches
/// without repeating the plan-stage checks (upstream `compact.zig:182`'s
/// `next = input; next.messages = built; chat.prepare(srv, cx, next, gone)`).
pub(crate) fn prepare_from_plan_with_messages(
    state: &AppState,
    raw: &Value,
    plan: &crate::openai_plan::Plan,
    normalized_owned: Vec<Value>,
    key_digest: Option<[u8; 32]>,
    explicit_salt: Option<u64>,
    skip_request_log: bool,
) -> Result<Prepared, crate::errors::Refused> {
    let _ = (raw, skip_request_log);
    let received = std::time::Instant::now();
    let Some(text) = state.text.as_ref() else {
        return Err(crate::errors::Refused::request(state.engineless_problem.clone()));
    };
    if state.engine.is_none() {
        return Err(crate::errors::Refused::request(state.engineless_problem.clone()));
    }
    let body = &plan.body;
    let salt = match explicit_salt {
        Some(salt) => salt,
        None => crate::cache_salt::of_request(
            &state.tool_ids,
            state.config.cache_salt_per_key,
            plan.cache_salt,
            key_digest,
        ),
    };
    let messages: &[Value] = &normalized_owned;
    let active_tools = plan.tools.clone();
    let logprobs_count = plan.logprobs;
    if logprobs_count.is_some()
        && (body.get("stream").is_some_and(crate::pyrepr::truthy)
            || !active_tools.is_empty()
            || body.get("stop").is_some_and(crate::pyrepr::truthy)
            || body.get("thinking_budget").is_some_and(crate::pyrepr::truthy)
            || crate::grammar::FIELDS
                .iter()
                .any(|k| body.get(k).is_some_and(crate::pyrepr::truthy)))
    {
        return Err(crate::errors::Refused::request(
            "logprobs support nonstreamed chat without tools, stop strings, structured output or a thinking budget",
        ));
    }
    let levels: Vec<&str> = text.effort_levels.iter().map(String::as_str).collect();
    let thinking_opts = &plan.thinking;
    let prefill = plan.prefill;
    let thinking = thinking_opts
        .enable
        .unwrap_or(state.config.enable_thinking && !prefill);
    let effort = thinking_opts
        .effort
        .as_deref()
        .or(state.config.reasoning_effort.as_deref())
        .map(|e| crate::fields::coerce_effort(e, &levels).to_string());
    let fields = plan.fields.clone();
    let (named_max, max_tokens) = max_tokens_of(state, body);
    let (rendered_ids, mut message_starts) = if prefill {
        (
            prefill_ids(state, text, messages, &active_tools, thinking, effort.as_deref())?,
            Vec::new(),
        )
    } else {
        render_prompt_with_starts(
            text,
            messages,
            thinking,
            effort.as_deref(),
            true,
            &active_tools,
        )?
    };
    if rendered_ids.is_empty() {
        return Err(crate::errors::Refused::request("the rendered prompt is empty"));
    }
    let base_history = if prefill {
        prefill_history(
            text,
            messages,
            &active_tools,
            thinking,
            effort.as_deref(),
            &rendered_ids,
        )
    } else {
        let no_generation =
            render_prompt(text, messages, thinking, effort.as_deref(), false, &active_tools)?;
        history_len(&rendered_ids, &no_generation)
    };
    let (ids, history, images, cache_key, frames) =
        expand_images(state, messages, rendered_ids, base_history)?;
    if !images.is_empty() {
        message_starts.clear();
    }
    let rewind = if images.is_empty() && state.engine_info.as_ref().is_some_and(|i| i.prompt_cache) {
        rewind_len(text, messages, &active_tools, &ids, thinking, effort.as_deref())
    } else {
        0
    };
    let system_len = system_prefix_len(
        text,
        messages,
        &active_tools,
        &ids,
        thinking,
        effort.as_deref(),
    );
    let shared: Vec<u32> = [system_len as i64 - 2048, system_len as i64 - 512, system_len as i64]
        .into_iter()
        .filter(|cut| *cut >= 512)
        .map(|cut| cut as u32)
        .collect();
    let chunk_starts = state.chunk_plan.starts(&ids);
    let cut = if state.chunk_plan.step > 0 && system_len > 0 {
        (system_len as u32).saturating_sub(1)
    } else {
        0
    };
    let chunks = crate::chunk_plan::with_cut(
        &chunk_starts,
        cut,
        ids.len(),
        state.chunk_plan.min_chunk,
    );
    let spans: Vec<tensorfold_engine::Span> = reply_spans(text, &ids)
        .into_iter()
        .map(|[start, end]| tensorfold_engine::Span { start, end })
        .collect();
    let learn_exchange = if !normalized_owned.is_empty()
        && body.get("untaught").and_then(Value::as_bool) != Some(true)
        && body.get("priority").and_then(Value::as_str) != Some("background")
    {
        last_exchange(messages).map(|(prev_assistant, user)| LearnExchange {
            prev_assistant,
            user,
            fields: body.clone(),
        })
    } else {
        None
    };
    finish_prepare(
        state,
        body,
        text,
        fields,
        ids,
        history,
        rewind,
        shared,
        chunks,
        spans,
        message_starts,
        thinking,
        effort,
        active_tools,
        named_max,
        max_tokens,
        logprobs_count,
        received,
        learn_exchange,
        images,
        cache_key,
        frames,
        true,
        Vec::new(),
        None,
        false,
        false,
        salt,
        plan.scope,
    )
}

/// `serve --check-request`'s planned chat prepare: no request-log write.
pub(crate) fn prepare_from_plan_for_check(
    state: &AppState,
    raw: &Value,
    plan: &crate::openai_plan::Plan,
) -> Result<Prepared, crate::errors::Refused> {
    prepare_from_plan(state, raw, plan, None, true)
}

/// The streaming submit over the route's already-validated plan: the plan's
/// checks are not repeated on the plain path; compaction keeps its own
/// rebuild prepare (`compact.zig:88`).
pub(crate) fn submit_streaming_planned(
    state: &AppState,
    raw: &Value,
    plan: &crate::openai_plan::Plan,
    cancel: Option<Arc<crate::cancel_ids::Entry>>,
    key_digest: Option<[u8; 32]>,
) -> Result<StreamStart, crate::errors::Refused> {
    let (prepared, compaction) = match state.config.compact_at {
        Some(at) => {
            match crate::compact::prepare_compact_from_plan(state, raw, plan, at, key_digest) {
                Ok((p, stamp)) => (p, stamp.object()),
                Err(refused) => return Err(refused),
            }
        }
        None => (
            prepare_from_plan(state, raw, plan, key_digest, false)?,
            Value::Null,
        ),
    };
    submit_prepared_streaming_cancel(state, prepared, compaction, cancel)
}

/// The whole reply over the route's already-validated plan.
pub(crate) fn generate_planned_cancel(
    state: &AppState,
    raw: &Value,
    plan: &crate::openai_plan::Plan,
    cancel: Option<Arc<crate::cancel_ids::Entry>>,
    key_digest: Option<[u8; 32]>,
) -> Result<Reply, crate::errors::Refused> {
    let mut reply = match state.config.compact_at {
        Some(at) => crate::compact::run_planned_cancel(state, raw, plan, at, cancel, key_digest),
        None => match prepare_from_plan(state, raw, plan, key_digest, false) {
            Ok(prepared) => generate_prepared_cancel(state, prepared, cancel),
            Err(refused) => failed_reply(refused),
        },
    };
    if let Some(refused) = reply.failed.clone() {
        return Err(refused);
    }
    reply.usage = Some(json!({
        "prompt_tokens": reply.prompt_tokens,
        "completion_tokens": reply.completion_tokens,
        "total_tokens": reply.prompt_tokens + reply.completion_tokens,
        "prompt_tokens_details": {"cached_tokens": reply.cached_tokens},
        "completion_tokens_details": {"reasoning_tokens": reply.reasoning_tokens},
    }));
    Ok(reply)
}

/// The FIM prompt ids: the tokenizer's lead tokens, then the marks around
/// the client's texts, which read as plain text (no added-token spelling in
/// them becomes a FIM token).
fn fim_ids(
    text: &crate::Text,
    before: &str,
    after: &str,
) -> Result<Vec<u32>, crate::errors::Refused> {
    let mut ids = text.tokenizer.encode_special("");
    let mark = |m: &str| -> Result<u32, crate::errors::Refused> {
        text.tokenizer
            .special_token_id(m)
            .ok_or_else(|| crate::errors::Refused::request("suffix is not supported by this model: its tokenizer has no fill-in-the-middle tokens"))
    };
    let prefix = mark(crate::completion_fim::MARKS[0])?;
    let suffix = mark(crate::completion_fim::MARKS[1])?;
    let middle = mark(crate::completion_fim::MARKS[2])?;
    ids.push(prefix);
    ids.extend(encode_plain(&text.tokenizer, before));
    ids.push(suffix);
    ids.extend(encode_plain(&text.tokenizer, after));
    ids.push(middle);
    Ok(ids)
}

/// Encode client text without any FIM or end-token spelling becoming a token:
/// occurrences of those spellings encode character by character.
fn encode_plain(tokenizer: &tensorfold_core::Tokenizer, text: &str) -> Vec<u32> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    let spellings: Vec<&str> = crate::completion_fim::MARKS
        .iter()
        .chain(crate::completion_fim::ENDS.iter())
        .copied()
        .collect();
    while pos < text.len() {
        let mut found: Option<(usize, &str)> = None;
        for spelling in &spellings {
            if let Some(at) = text[pos..].find(spelling) {
                let at = pos + at;
                if found.is_none_or(|(best, _)| at < best) {
                    found = Some((at, spelling));
                }
            }
        }
        let Some((at, spelling)) = found else {
            out.extend(tokenizer.encode(&text[pos..]));
            break;
        };
        if at > pos {
            out.extend(tokenizer.encode(&text[pos..at]));
        }
        for ch in spelling.chars() {
            out.extend(tokenizer.encode(&ch.to_string()));
        }
        pos = at + spelling.len();
    }
    out
}

/// A completion's prompt as the model reads it: token ids as given,
/// anything else as text. Upstream: `Prompt` (chat.zig:20) + `legacyPrompt`
/// (openai.zig:179).
#[derive(Clone, Debug)]
pub enum CompletionPrompt {
    Text(String),
    Ids(Vec<u32>),
}

/// Upstream: `legacyPrompt` (openai.zig:179-192) — a non-empty all-int list
/// is ids (every value an int in the vocabulary's range), else text.
fn legacy_prompt(
    text: &crate::Text,
    prompt: Option<&Value>,
) -> Result<CompletionPrompt, crate::errors::Refused> {
    let Some(p) = prompt else {
        // A missing prompt reads as the empty text (openai.zig:180)
        return Ok(CompletionPrompt::Text(String::new()));
    };
    if let Some(list) = p.as_array() {
        if !list.is_empty() && all_ints(list) {
            let vocab = text.tokenizer.vocab_size() as i64;
            let mut out = Vec::with_capacity(list.len());
            for t in list {
                // Upstream reads only true ints: a bool reaches the ids
                // branch (allInts counts it) but refuses on the value
                let n = t.as_i64();
                if n.is_none_or(|n| n < 0 || n >= vocab) {
                    return Err(crate::errors::Refused::request(format!(
                        "prompt token ids must be integers in the valid range 0 to {}",
                        vocab - 1
                    )));
                }
                out.push(n.unwrap() as u32);
            }
            return Ok(CompletionPrompt::Ids(out));
        }
    }
    Ok(CompletionPrompt::Text(prompt_text(text, p)?))
}

/// Upstream: `allInts` (openai.zig:194) — bools count as ints here.
fn all_ints(items: &[Value]) -> bool {
    items
        .iter()
        .all(|t| t.is_i64() || t.is_u64() || t.is_boolean())
}

#[cfg(test)]
mod completion_tests {
    use super::*;

    /// `allInts` (openai.zig:194): ints and bools count, strings and
    /// objects do not — the ids branch's gate before the range check.
    #[test]
    fn all_ints_counts_bools() {
        assert!(all_ints(&[json!(1), json!(2)]));
        assert!(all_ints(&[json!(true), json!(1)]));
        assert!(!all_ints(&[json!("a")]));
        assert!(!all_ints(&[json!({})]));
        assert!(all_ints(&[]));
    }
}

/// Upstream: `promptText` (openai.zig:199-213): a string is itself, null
/// empty, an all-int list decoded, a nested list joined on newlines,
/// anything else Python's text.
fn prompt_text(text: &crate::Text, p: &Value) -> Result<String, crate::errors::Refused> {
    match p {
        Value::String(s) => Ok(s.clone()),
        Value::Null => Ok(String::new()),
        Value::Array(items) => {
            if all_ints(items) {
                let vocab = text.tokenizer.vocab_size() as i64;
                let mut toks = Vec::with_capacity(items.len());
                for t in items {
                    // The port's historical nested walk skipped unknown ids
                    // (the existing completion route test pins that); booleans
                    // and negative ids refuse by name like the top-level walk.
                    if t.is_boolean() || t.as_i64().is_some_and(|n| n < 0) {
                        return Err(crate::errors::Refused::request(format!(
                            "prompt token ids must be integers in the valid range 0 to {}",
                            vocab - 1
                        )));
                    }
                    let n = t.as_i64().unwrap_or(0);
                    toks.push(n.clamp(0, u32::MAX as i64) as u32);
                }
                return Ok(text.tokenizer.decode(&toks));
            }
            let mut parts = Vec::with_capacity(items.len());
            for item in items {
                parts.push(prompt_text(text, item)?);
            }
            Ok(parts.join("\n"))
        }
        _ => Ok(crate::tool_specs::py_str(p)),
    }
}

/// The completion plan's prompt: the legacy prompt parse
/// (`completion_prompt.legacyPrompt`) and the `suffix` FIM checks and prompt
/// build (`completion_fim.prompt`), resolved once at plan stage.
///
/// Upstream: `openai.zig:135-142`.
pub(crate) struct CompletionInput {
    pub prompt: Option<CompletionPrompt>,
    pub extra_eos: Vec<u32>,
}

/// The upstream `openai.plan` prompt checks for a completion body: the
/// legacy prompt parse (`completion_prompt.legacyPrompt`) and the `suffix`
/// FIM checks (`completion_fim.prompt`), before the rest of the plan's
/// fields are read. Kept here beside the renderer's private prompt helpers.
///
/// Upstream: `openai.zig:135-142`.
pub(crate) fn completion_input(
    state: &AppState,
    body: &Value,
    has_messages: bool,
    prompts: &[String],
) -> Result<CompletionInput, crate::errors::Refused> {
    let Some(text) = state.text.as_ref() else {
        return Ok(CompletionInput {
            prompt: None,
            extra_eos: Vec::new(),
        });
    };
    let mut chosen = if has_messages {
        None
    } else if !prompts.is_empty() {
        Some(CompletionPrompt::Text(prompts[0].clone()))
    } else {
        Some(legacy_prompt(text, body.get("prompt"))?)
    };
    let mut extra_eos: Vec<u32> = Vec::new();
    if let Some(suffix_val) = body.get("suffix").filter(|v| !v.is_null()) {
        let echo = body.get("echo").is_some_and(crate::pyrepr::truthy);
        let has_legacy_prompt = chosen.is_some();
        let prompt_is_text = matches!(chosen, Some(CompletionPrompt::Text(_)));
        let has_prompt_text = body.get("prompt").is_none_or(|v| v.is_string());
        let has_marks = crate::completion_fim::MARKS
            .iter()
            .all(|m| text.tokenizer.special_token_id(m).is_some());
        let request = crate::completion_fim::Request {
            suffix: Some(suffix_val),
            echo,
            has_legacy_prompt,
            prompt_is_text: prompt_is_text && has_prompt_text,
            has_marks,
            encode_masked: true,
        };
        if let Some(after) =
            crate::completion_fim::suffix_text(&request).map_err(crate::errors::Refused::request)?
        {
            if let Some(CompletionPrompt::Text(before)) = &chosen {
                let ids = fim_ids(text, before, after)?;
                for spelling in crate::completion_fim::ENDS {
                    if let Some(id) = text.tokenizer.special_token_id(spelling) {
                        if !text.eos.contains(&id) && !extra_eos.contains(&id) {
                            extra_eos.push(id);
                        }
                    }
                }
                chosen = Some(CompletionPrompt::Ids(ids));
            }
        }
    }
    Ok(CompletionInput {
        prompt: chosen,
        extra_eos,
    })
}

/// The planned completion prepare: no plan-stage checks are repeated; the
/// plan's resolved prompt, messages, fields, logprobs, echo and salt feed the
/// render (upstream chat.prepare over openai.plan's completion Input).
pub(crate) fn prepare_completion_from_plan(
    state: &AppState,
    raw: &Value,
    plan: &crate::openai_plan::Plan,
    key_digest: Option<[u8; 32]>,
    skip_request_log: bool,
) -> Result<Prepared, crate::errors::Refused> {
    let _ = (raw, skip_request_log);
    let received = std::time::Instant::now();
    let text = state
        .text
        .as_ref()
        .ok_or_else(|| crate::errors::Refused::request(state.engineless_problem.clone()))?
        .clone();
    if state.engine.is_none() {
        return Err(crate::errors::Refused::request(state.engineless_problem.clone()));
    }
    let body = &plan.body;
    // The request's salt (openai.zig:176's `cache_salt.field`, then
    // `runNamed`'s `ofRequest` with the matched key digest).
    let salt = crate::cache_salt::of_request(
        &state.tool_ids,
        state.config.cache_salt_per_key,
        plan.cache_salt,
        key_digest,
    );
    let messages: Vec<Value> = plan.messages.as_array().cloned().unwrap_or_default();
    let prompt = plan.completion_prompt.clone();
    let extra_eos = plan.extra_eos.clone();
    let logprobs_count = plan.logprobs;
    let prompt_logprobs = plan.prompt_logprobs;
    let echo_plan = plan.echo;
    let (named_max, max_tokens) = max_tokens_of(state, body);
    // A prompt turns the thinking off (chat.zig:161); the messages path
    // reads the request's own switch
    let levels: Vec<&str> = text.effort_levels.iter().map(String::as_str).collect();
    let thinking_opts = &plan.thinking;
    let thinking = if prompt.is_some() {
        false
    } else {
        thinking_opts.enable.unwrap_or(state.config.enable_thinking)
    };
    let effort = match &prompt {
        Some(_) => state
            .config
            .reasoning_effort
            .as_deref()
            .map(|e| crate::fields::coerce_effort(e, &levels).to_string()),
        None => thinking_opts
            .effort
            .as_deref()
            .or(state.config.reasoning_effort.as_deref())
            .map(|e| crate::fields::coerce_effort(e, &levels).to_string()),
    };
    let fields = plan.fields.clone();
    // The render: a prompt's ids as given or the plain encode with the
    // specials (prompt.zig:79-86); messages through the template
    let mut completion_images: ExpandedImages =
        (Vec::new(), 0, Vec::new(), Vec::new(), Vec::new());
    let mut completion_starts: Vec<u32> = Vec::new();
    let (ids, history, rewind, system_len) = match &prompt {
        Some(CompletionPrompt::Text(t)) => (
            text.tokenizer.encode_special(t.as_str()),
            0,
            0,
            0usize,
        ),
        Some(CompletionPrompt::Ids(v)) => (v.clone(), 0, 0, 0usize),
        None => {
            let (ids, starts) = render_prompt_with_starts(
                &text,
                &messages,
                thinking,
                effort.as_deref(),
                true,
                &[],
            )?;
            if !starts.is_empty() {
                completion_starts = starts;
            }
            let prompt_len = ids.len();
            if prompt_len == 0 {
                return Err(crate::errors::Refused::request("the rendered prompt is empty"));
            }
            let no_generation = render_prompt(
                &text,
                &messages,
                thinking,
                effort.as_deref(),
                false,
                &[],
            )?;
            let base_history = history_len(&ids, &no_generation);
            let (ids, history, images, cache_key, frames) =
                expand_images(state, &messages, ids, base_history)?;
            if !images.is_empty() {
                completion_starts.clear();
            }
            let rewind = if images.is_empty()
                && state.engine_info.as_ref().is_some_and(|i| i.prompt_cache)
            {
                rewind_len(&text, &messages, &[], &ids, thinking, effort.as_deref())
            } else {
                0
            };
            let system_len = system_prefix_len(
                &text,
                &messages,
                &[],
                &ids,
                thinking,
                effort.as_deref(),
            );
            completion_images = (Vec::new(), 0, images, cache_key, frames);
            (ids, history, rewind, system_len)
        }
    };
    if ids.is_empty() {
        return Err(crate::errors::Refused::request("the rendered prompt is empty"));
    }
    // The shared cuts from the system prefix (empty for a prompt), the
    // chunk starts, the spans — the same as the chat plan's
    let shared: Vec<u32> = [system_len as i64 - 2048, system_len as i64 - 512, system_len as i64]
        .into_iter()
        .filter(|cut| *cut >= 512)
        .map(|cut| cut as u32)
        .collect();
    let chunk_starts = state.chunk_plan.starts(&ids);
    let cut = if state.chunk_plan.step > 0 && system_len > 0 {
        (system_len as u32).saturating_sub(1)
    } else {
        0
    };
    let chunks = crate::chunk_plan::with_cut(
        &chunk_starts,
        cut,
        ids.len(),
        state.chunk_plan.min_chunk,
    );
    let spans: Vec<tensorfold_engine::Span> = reply_spans(&text, &ids)
        .into_iter()
        .map(|[start, end]| tensorfold_engine::Span { start, end })
        .collect();
    finish_prepare(
        state,
        body,
        &text,
        fields,
        ids,
        history,
        rewind,
        shared,
        chunks,
        spans,
        completion_starts,
        thinking,
        effort,
        // Completions carry no tools (openai.zig:127 reads them for is_chat)
        Vec::new(),
        named_max,
        max_tokens,
        logprobs_count,
        received,
        None,
        completion_images.2,
        completion_images.3,
        completion_images.4,
        false,
        extra_eos,
        prompt_logprobs,
        echo_plan.echo,
        echo_plan.prompt_only,
        salt,
        plan.scope,
    )
}

/// `serve --check-request`'s planned completion prepare: no request-log write.
pub(crate) fn prepare_completion_from_plan_for_check(
    state: &AppState,
    raw: &Value,
    plan: &crate::openai_plan::Plan,
) -> Result<Prepared, crate::errors::Refused> {
    prepare_completion_from_plan(state, raw, plan, None, true)
}

/// The prepared request's shared tail (chat.zig:161-242's second half): the
/// window's refusals and clamp, the thinking budget and the loop guard, the
/// call gate, the structured output, the sampling, the stops, and the
/// request build itself — shared by the chat and the completion plans.
#[allow(clippy::too_many_arguments)]
fn finish_prepare(
    state: &AppState,
    body: &Value,
    text: &Arc<crate::Text>,
    fields: Value,
    ids: Vec<u32>,
    history: usize,
    rewind: usize,
    shared: Vec<u32>,
    chunks: Vec<u32>,
    spans: Vec<tensorfold_engine::Span>,
    message_starts: Vec<u32>,
    thinking: bool,
    effort: Option<String>,
    active_tools: Vec<Value>,
    named_max: bool,
    mut max_tokens: u32,
    logprobs_count: Option<u8>,
    received: std::time::Instant,
    learn_exchange: Option<LearnExchange>,
    images: Vec<tensorfold_engine::Image<'static>>,
    cache_key: Vec<u32>,
    frames: Vec<Option<tensorfold_engine::vision::Size>>,
    is_chat: bool,
    extra_eos: Vec<u32>,
    prompt_logprobs: Option<u8>,
    echo: bool,
    prompt_only: bool,
    salt: u64,
    scope: u64,
) -> Result<Prepared, crate::errors::Refused> {
    if prompt_only {
        // the engine still draws one token, which the reply drops
        max_tokens = 1;
    }
    let untaught = body.get("untaught").and_then(Value::as_bool).unwrap_or(false);
    let decide = body
        .get("decide")
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok());
    let return_token_ids = body
        .get("return_token_ids")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let token_stream = crate::token_stream::requested(
        body,
        body.get("stream").and_then(Value::as_bool).unwrap_or(false),
        false,
    )
    .unwrap_or(false);

    let prompt_len = ids.len();
    // The context window the engine enforces (chat.zig:164-170): the room
    // for the reply, the two refusals, the clamp
    let window = state
        .engine_info
        .as_ref()
        .map(|i| i.context_window as i64)
        .unwrap_or(0);
    if window > 0 {
        let n = prompt_len as i64;
        let room = window - n;
        if room < 1 {
            return Err(crate::errors::Refused::context_length(context_no_room(
                window,
                state.engine_info.as_ref().is_some_and(|i| i.context_fitted),
                n,
            )));
        }
        if named_max && max_tokens as i64 > room {
            return Err(crate::errors::Refused::context_length(context_too_big(
                window, n, max_tokens,
            )));
        }
        max_tokens = (max_tokens as i64).min(room) as u32;
    }
    // The thinking budget and the loop guard (chat.zig:198-204): the budget
    // counts thinking tokens before the close is forced; the loop guard
    // rides the same close tokens; a truthy budget that is not an int
    // reads as none, an unset one as the server's
    let loop_guard = state.config.loop_guard && !text.think_close.is_empty();
    let budget: i64 = match fields.get("thinking_budget") {
        Some(v) if crate::pyrepr::truthy(v) => v.as_i64().unwrap_or(0),
        _ => state.config.thinking_budget,
    };
    let mut think_budget = 0u32;
    let mut think_close: &'static [u32] = &[];
    let mut think_end_token = None;
    if (budget > 0 || loop_guard) && !text.think_close.is_empty() {
        if budget > 0 {
            think_budget = (budget as u64).min(u32::MAX as u64) as u32;
        }
        think_close = Box::leak(text.think_close.clone().into_boxed_slice());
        think_end_token = text.think_close_end;
    }
    // The call gate (server.zig:169's checkFeatures)
    let call = call_gate(state, text, &fields, &active_tools)?;
    // The structured output (server.zig:179-183): the spec on the fields
    // object; the engine must enforce structures
    let structure = match crate::grammar::spec(&fields) {
        Ok(None) => None,
        Ok(Some(spec)) => {
            if !state.engine_info.as_ref().is_some_and(|i| i.structures) {
                return Err(crate::errors::Refused::request(
                    "structured output (response_format and the guided_* fields) is not supported by this engine yet",
                ));
            }
            let text_spec = Box::leak(spec.text.into_boxed_str());
            Some(tensorfold_engine::Structure {
                kind: spec.kind,
                field: spec.field,
                text: text_spec,
                after: if thinking { text.think_end } else { None },
                ..tensorfold_engine::Structure::default()
            })
        }
        Err(m) => return Err(crate::errors::Refused::request(m)),
    };
    // grammar_budget: a boolean; true keeps a compiled grammar's reply
    // completable within max_tokens (none without a grammar)
    if crate::grammar_budget::plan(body, structure.is_some(), None)? {
        // the port does not compile grammars in the server yet, so a
        // compiled-grammar host cannot be true here
    }
    // The sampling from the fields object (server.zig:135's
    // resolveSampling): the server's defaults under the request's, the
    // temperature gate, the seed by bits or keyed to the prompt
    let instruct = body.get("messages").is_some() && !thinking;
    let sampling = match resolve_sampling_with(state, &fields, &ids, instruct) {
        Ok(s) => s,
        Err(m) => return Err(crate::errors::Refused::request(m)),
    };
    // The stop strings end the reply at the engine (fields.zig:33's
    // stopOptions; chat.zig:233-234's hook); ignore_eos empties the end
    // tokens themselves (chat.zig:186).
    let (ignore_eos, stop_strings) = match crate::fields::stop_options(body) {
        Ok(v) => v,
        Err(m) => return Err(crate::errors::Refused::request(m)),
    };
    // draft: false turns the server's drafts off for this request
    // (chat.zig:181)
    let drafts = state.config.use_drafts
        && body.get("draft").and_then(Value::as_bool) != Some(false);
    let tools_json: &'static str = if active_tools.is_empty() {
        ""
    } else {
        Box::leak(
            serde_json::to_string(&active_tools)
                .unwrap_or_default()
                .into_boxed_str(),
        )
    };
    let kept_probs = crate::kept_probs::asked(body, logprobs_count)?;
    let report_seed = crate::fields::choice_count(body)
        .map(|n| n > 1)
        .unwrap_or(false);
    let seed = sampling.map(|s| s.seed);
    let logprob_sampling = sampling;
    // The request's prompt-cache salt (chat.zig:337-340): the engine's request
    // carries the salted key and the salt id; an absent salt keeps today's key.
    let mut cache_key = cache_key;
    let salted = salt != 0;
    if salted {
        let info = state.engine_info.as_ref();
        let supported = info.is_some_and(|i| i.cache_salt);
        let backend = info.map(|i| i.name.as_str()).unwrap_or("");
        let base: &[u32] = if cache_key.is_empty() {
            &ids
        } else {
            &cache_key
        };
        cache_key = crate::cache_salt::key(base, salt, supported, backend)?;
    }
    let mut request: Box<Request<'static>> = Box::new(Request {
        prompt: Box::leak(ids.into_boxed_slice()),
        return_progress: false,
        untaught,
        decide,
        unread: None,
        cache_key: Box::leak(cache_key.into_boxed_slice()),
        salted,
        cache_salt: salt,
        scope,
        max_tokens,
        sampling,
        eos: Box::leak(
            {
                let mut eos = if ignore_eos { Vec::new() } else { text.eos.clone() };
                for id in extra_eos {
                    if !eos.contains(&id) {
                        eos.push(id);
                    }
                }
                eos
            }
            .into_boxed_slice(),
        ),
        drafts,
        background: false,
        history_len: history as u32,
        shared_prefixes: Box::leak(shared.into_boxed_slice()),
        rewind_len: rewind as u32,
        chunks: Box::leak(chunks.into_boxed_slice()),
        decode_spans: Box::leak(spans.into_boxed_slice()),
        message_starts: Box::leak(message_starts.clone().into_boxed_slice()),
        think_budget,
        think_close,
        think_end: think_end_token,
        tools_json,
        call,
        structure,
        loop_guard,
        // The rows are cut where the text is (chat.zig:207's admit)
        logprobs: match logprobs_count
            .map(|c| crate::logprobs::admit(text.think_end, thinking, think_budget, c))
        {
            Some(Ok(count)) => Some(count),
            Some(Err(m)) => return Err(crate::errors::Refused::request(m)),
            None => None,
        },
        prompt_logprobs: {
            // input.promptRows: prompt_logprobs' alternatives, or echo's
            // logprobs when more
            let echoed = if echo { logprobs_count } else { None };
            match (prompt_logprobs, echoed) {
                (None, e) => e,
                (Some(a), None) => Some(a),
                (Some(a), Some(e)) => Some(a.max(e)),
            }
        },
        stop: (!stop_strings.is_empty()).then(|| {
            Box::new(StopHook::new(stop_strings.clone(), Arc::clone(text)))
                as Box<dyn tensorfold_engine::StopCheck>
        }),
        images: Box::leak(images.into_boxed_slice()),
        ..Request::default()
    });
    if kept_probs && logprobs_count.is_some() {
        // kept_probs asks the engine for all 20 alternatives; the client's
        // own logprobs count still decides how many are shown.
        request.logprobs = Some(crate::kept_probs::admit(&request)?);
    }
    // The answer quota is separate only on engines that enforce it.
    if thinking && state.engine_info.as_ref().is_some_and(|i| i.answer_limit) {
        let room = if window > 0 {
            window - prompt_len as i64
        } else {
            i64::from(u32::MAX)
        };
        crate::thinking_reserve::apply(
            &mut request,
            state.config.thinking_reserve,
            room,
            text.think_close_end,
        );
    }
    if let Some(engine) = state.engine.as_deref() {
        if let Some(message) = crate::engine_refusal::of(engine, &request) {
            return Err(crate::errors::Refused::request(message));
        }
    }
    Ok(Prepared {
        request,
        prompt_len,
        thinking,
        effort,
        exact: sampling.is_some(),
        drafts,
        tools: active_tools,
        stops: stop_strings,
        ignore_eos,
        logprobs_count,
        kept_probs,
        logprob_sampling,
        prompt_logprobs,
        echo,
        prompt_only,
        received,
        return_token_ids,
        learn_exchange,
        frames,
        is_chat,
        token_stream,
        message_starts,
        report_seed,
        seed,
    })
}

/// The prompt ahead of the reply: its text, and with `logprobs` its tokens'
/// entries, the first with none. Upstream: `completion_echo.zig:42  fn echo`.
fn echo_prompt(
    text: &crate::Text,
    reply_content: &str,
    ids: &[u32],
    prompt_rows: &[tensorfold_engine::LogprobRow],
    logprobs: &mut Option<Value>,
    count: Option<u8>,
) -> Result<String, String> {
    let prefix = text.tokenizer.decode(ids);
    let content = format!("{prefix}{reply_content}");
    let Some(n) = count else {
        return Ok(content);
    };
    if prompt_rows.is_empty() {
        return Err("the engine gave no rows for the echoed prompt".into());
    }
    let Some(shown) = logprobs.as_mut() else {
        return Err("the reply has no logprob entries to echo the prompt before".into());
    };
    if ids.is_empty() || prompt_rows.len() != ids.len() - 1 {
        return Err("the engine's prompt rows are out of step with the prompt".into());
    }
    let after = shown
        .get("content")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut all = Vec::with_capacity(ids.len() + after.len());
    let mut first = Map::new();
    first.insert("token".into(), json!(text.tokenizer.decode(&ids[..1])));
    first.insert("logprob".into(), Value::Null);
    first.insert("top_logprobs".into(), Value::Null);
    all.push(Value::Object(first));
    for (id, row) in ids[1..].iter().zip(prompt_rows) {
        let mut best = *row;
        best.count = best.count.min(n);
        let entry = crate::logprobs::row_value(
            text,
            *id,
            &best,
            &[],
            false,
            crate::kept_probs::Opts::new(),
        )
        .map_err(|_| "the engine's prompt rows are out of step with the prompt".to_string())?;
        all.push(entry);
    }
    all.extend(after);
    if let Some(obj) = shown.as_object_mut() {
        obj.insert("content".into(), Value::Array(all));
    }
    Ok(content)
}

/// The reply to a body: prepared, then submitted and finished. Upstream:
/// chat.zig's `generate` over its `prepare`.
fn generate(state: &AppState, raw: &Value) -> Reply {
    match prepare(state, raw) {
        Ok(prepared) => generate_prepared(state, prepared),
        Err(refused) => failed_reply(refused),
    }
}
pub(crate) fn generate_prepared(state: &AppState, prepared: Prepared) -> Reply {
    generate_prepared_cancel(state, prepared, None)
}

pub(crate) fn generate_prepared_cancel(
    state: &AppState,
    prepared: Prepared,
    cancel: Option<Arc<crate::cancel_ids::Entry>>,
) -> Reply {
    let started = prepared.received;
    let prompt_len = prepared.prompt_len;
    let thinking = prepared.thinking;
    let effort = prepared.effort.clone();
    let exact = prepared.exact;
    let drafts = prepared.drafts;
    let ignore_eos = prepared.ignore_eos;
    let stop_strings = prepared.stops.clone();
    let logprobs_count = prepared.logprobs_count;
    let kept_probs = prepared.kept_probs;
    let logprob_sampling = prepared.logprob_sampling;
    let prompt_logprobs_count = prepared.prompt_logprobs;
    let echo = prepared.echo;
    let prompt_only = prepared.prompt_only;
    let return_token_ids = prepared.return_token_ids;
    let message_starts = prepared.message_starts.clone();
    let report_seed = prepared.report_seed;
    let seed = prepared.seed;
    let learn_exchange = prepared.learn_exchange.clone();
    let is_chat = prepared.is_chat;
    let prompt_ids = if echo || prompt_logprobs_count.is_some() {
        prepared.request.prompt.to_vec()
    } else {
        Vec::new()
    };
    let fail = failed_reply;
    let Some(text) = state.text.as_ref() else {
        return fail(crate::errors::Refused::request(state.engineless_problem.clone()));
    };
    let Some(engine) = state.engine.as_ref() else {
        return fail(crate::errors::Refused::request(state.engineless_problem.clone()));
    };
    if cancel
        .as_ref()
        .is_some_and(|c| c.asked.load(std::sync::atomic::Ordering::Acquire))
    {
        return fail(crate::errors::Refused::other("the request was cancelled"));
    }
    let (mailbox, shared) = Mailbox::new();
    let request_id = state.next_request_id();
    if let Err(e) = engine.submit(request_id, prepared.request, Box::new(mailbox)) {
        // The engine's own failures (chat.zig:238-242): the busy lane a
        // capacity, the closed scheduler an other, the span layout a request
        return fail(match e {
            SubmitError::Busy => crate::errors::Refused::capacity("the engine is busy; retry shortly"),
            SubmitError::MemoryPressure => crate::errors::Refused::capacity(
                "the system is under critical memory pressure: the server takes no new requests until it eases; retry shortly",
            ),
            SubmitError::Closed => crate::errors::Refused::other("the scheduler is closed"),
            SubmitError::InvalidSpans => {
                crate::errors::Refused::request("the prompt span layout is invalid")
            }
            SubmitError::Stale => crate::errors::Refused::server(tensorfold_engine::STALE_MESSAGE),
            SubmitError::InvalidRequest => {
                crate::errors::Refused::request("the request does not match the loaded model")
            }
        });
    }
    // Wait for the finished event (the sink contract: it fired, then the engine
    // dropped the request and sink). A cancel entry asks the engine to stop
    // between rounds (upstream chat_generation.zig:310).
    let (inner, cond) = &*shared;
    let mut inner = inner.lock().unwrap();
    let mut cancel_sent = false;
    while !inner.finished {
        if let Some(entry) = &cancel {
            if !cancel_sent && entry.asked.load(std::sync::atomic::Ordering::Acquire) {
                engine.cancel(request_id);
                cancel_sent = true;
            }
            let (guard, _) = cond
                .wait_timeout(inner, std::time::Duration::from_millis(20))
                .unwrap();
            inner = guard;
        } else {
            inner = cond.wait(inner).unwrap();
        }
    }
    let tokens = std::mem::take(&mut inner.tokens);
    let cached = inner.cached.unwrap_or(0) as usize;
    let reason = inner.reason;
    let (prefilled, first, last) = (inner.prefilled, inner.first, inner.last);
    let stats = std::mem::take(&mut inner.stats);
    let rows = std::mem::take(&mut inner.rows);
    let prompt_rows = std::mem::take(&mut inner.prompt_rows);
    let message = std::mem::take(&mut inner.message);
    let failure_code = inner.failure_code;
    drop(inner);
    if reason == Reason::Failed {
        let said = if message.is_empty() {
            "the reply failed".to_string()
        } else {
            message
        };
        if failure_code == Some(tensorfold_engine::event::FailureCode::HandoverNotLoaded) {
            return fail(crate::errors::Refused::handover(
                409,
                "handover_not_loaded",
                said,
            ));
        }
        return fail(crate::errors::Refused::other(said));
    }
    let finished = std::time::Instant::now();
    // The request's metrics (server.zig's noteRequest shape): the counters
    // the /metrics scrape reads — the token counts, the latency, the round
    // telemetry the engine reports.
    state.metrics.note(
        prompt_len,
        cached,
        tokens.len(),
        stats.drafted,
        stats.accepted,
        stats.rounds,
        started.elapsed().as_secs_f64(),
        None,
        None,
        None,
        None,
    );
    if let Some(w) = &stats.prompt_cache {
        state.metrics.note_cache(w);
    }
    // The runtime and speculative objects (chat.zig:513-547)
    let (mut runtime, speculative) = runtime_objects(
        thinking,
        effort.as_deref(),
        state
            .engine_info
            .as_ref()
            .map(|i| i.name.as_str())
            .unwrap_or_default(),
        exact,
        drafts,
        &tokens,
        &stats,
        started,
        prefilled,
        first,
        finished,
    );
    if report_seed {
        if let Some(seed) = seed {
            runtime["seed"] = json!(seed);
        }
    }
    if state.config.cache_why {
        crate::cache_why::apply(&mut runtime, stats.prompt_cache.as_ref(), &message_starts, is_chat);
    }
    if return_token_ids {
        runtime["token_ids"] = json!(tokens);
    }
    let _ = last; // the metrics' queue-time read, upstream's gen.last_ns
    // The eos the model wrote ends the reply: the strip before the decode
    // (chat.zig:474), the stop strings hiding what they hit after it
    // (chat.zig:477).
    let content_tokens: &[u32] = if prompt_only {
        &[]
    } else if ignore_eos {
        &tokens
    } else {
        crate::reply_text::strip_trailing(&tokens, &text.eos)
    };
    let raw = text.tokenizer.decode(content_tokens);
    let stops_view: Vec<&str> = stop_strings.iter().map(String::as_str).collect();
    let stops_view = crate::reply_text::Stops { strings: &stops_view };
    let raw_visible = stops_view.visible(&raw, false).to_string();
    // The think block split (chat.zig:488's `if (g.thinking)`): reasoning apart
    // only when the request opened the block, else the reply is whole and the
    // Harmony channels parse stands in (chat.zig:495's parseHarmony).
    let (reasoning, content) = if thinking {
        let (r, answer) = crate::reply_text::split_thinking(&raw_visible, true, text.markers);
        let r = crate::reply_text::py_strip(&r);
        (r.to_string(), answer)
    } else {
        (String::new(), raw_visible)
    };
    // ``choices[0].logprobs`` (``{"content": [...]}``) for a request that
    // asked (chat.zig:552)
    let mut logprobs_value = match logprobs_count {
        Some(count) => {
            let opts = crate::kept_probs::Opts {
                shown: count,
                kept: kept_probs,
                sampling: logprob_sampling,
            };
            match crate::logprobs::value_opts(text, thinking, content_tokens, &rows, opts) {
                Ok(v) => Some(v),
                Err(m) => return fail(crate::errors::Refused::other(m)),
            }
        }
        None => None,
    };
    let mut prompt_logprobs_value = None;
    if let Some(limit) = prompt_logprobs_count {
        if !prompt_rows.is_empty() {
            prompt_logprobs_value = Some(crate::logprobs::prompt_value(text, &prompt_rows, limit));
        }
    }
    let content = if echo {
        match echo_prompt(
            text,
            &content,
            &prompt_ids,
            &prompt_rows,
            &mut logprobs_value,
            logprobs_count,
        ) {
            Ok(v) => v,
            Err(m) => return fail(crate::errors::Refused::other(m)),
        }
    } else {
        content
    };
    // The tool calls attach at the routes (attach_calls, openai.zig:309), the
    // policy in hand: the reply here is the engine's raw answer.
    let reply = Reply {
        thinking,
        effort: effort.clone(),
        reasoning: reasoning.clone(),
        content,
        tool_calls: None,
        // chat.zig:547: the think end only counts when the request opened the
        // block; thinking off is no reasoning tokens.
        reasoning_tokens: if prompt_only {
            0
        } else if thinking {
            crate::reply_text::reasoning_count(&tokens, text.think_end)
        } else {
            0
        },
        usage: None,  // set by the caller (the OpenAI body shapes it)
        // The first stop the raw reply holds, ties in request order
        // (chat.zig:550's matched)
        stop_sequence: stops_view.matched(&raw).map(|s| s.to_string()),
        finish_reason: match reason {
            Reason::Stop | Reason::Cancelled => "stop",
            _ => "length",
        },
        prompt_tokens: prompt_len,
        cached_tokens: cached,
        completion_tokens: if prompt_only { 0 } else { tokens.len() },
        logprobs: logprobs_value,
        runtime,
        speculative,
        prompt_logprobs: prompt_logprobs_value,
        prompt_rows: if prompt_rows.is_empty() {
            None
        } else {
            Some(prompt_rows)
        },
        failed: None,
    };
    #[cfg(target_os = "macos")]
    if cancel.is_none() {
        if let Some(learn) = &learn_exchange {
            if state.inflight.enabled() {
                state.inflight.maybe_enqueue_exchange(
                    learn.prev_assistant.as_deref(),
                    &learn.user,
                    &learn.fields,
                );
            }
        }
    }
    #[cfg(not(target_os = "macos"))]
    let _ = &learn_exchange;
    reply
}

/// The `/v1/chat/completions` handler: the non-streaming reply in one body, the
/// streamed reply as SSE chunks (the whole text, then the finish, then the
/// usage's final chunk, as OpenAI's stream_options.usage shapes it).
///
/// The route's plan and run resolve the request's `cache_salt` with the
/// matched API key digest (`--cache-salt-per-key`) as upstream
/// `openai.zig:176/235` do.
pub async fn chat_completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: axum::body::Bytes,
) -> axum::response::Response {
    #[cfg(target_os = "macos")]
    state.ensure_inflight();
    // The gate every engine-using POST passes (upstream request_gate.zig): its
    // counts, drain and opt-in admission reservation stay held until the reply
    // ends (moved into the stream's worker when streamed).
    let key_digest = state.auth.key_digest(&headers);
    let gate = crate::request_gate::enter(
        &state,
        key_digest,
        crate::load_ledger::RouteGroup::ChatCompletions,
        crate::request_gate::RouteKind::TEXT,
    );
    if let Some(refusal) = gate.refusal.clone() {
        return crate::request_gate::refuse_response(refusal, false);
    }
    let gate_held = gate.held;
    if state.engine.is_none() || state.text.is_none() {
        // The none-backend's refusal, the same words every inference route uses.
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            crate::json_write::PythonJson(json!({
                "error": {"message": state.engineless_problem, "type": "engine_unavailable"}
            })),
        )
            .into_response();
    }
    // ``json.loads`` on the raw bytes, Python's own decoder and its error
    // messages (http_body.zig's readJson through json_parse.zig) — the
    // corpus pins them byte for byte
    let body: Value = match crate::json_parse::parse(&body) {
        Ok(v) => v,
        Err(message) => {
            return (
                StatusCode::BAD_REQUEST,
                crate::json_write::PythonJson(json!({
                    "error": {"message": message}
                })),
            )
                .into_response();
        }
    };
    // A restricted key without read scope cannot bind the execution witness
    // (upstream openai.zig:59 witnessDenial; auth_scope_reply.zig deny).
    let scopes = state
        .auth
        .match_identity_headers(&headers)
        .map(|(_, _, scopes)| scopes)
        .unwrap_or(crate::auth_scope::FULL);
    if let Some(why) = crate::auth_scope::witness_denial(scopes, &body) {
        return crate::request_gate::deny_response(why);
    }
    // The reply's id: the prefix then 32 random hex digits (openai.zig:220's
    // ids.make)
    let id = crate::ids::make("chatcmpl-", 32);
    // The reply's public id is in the cancel registry while it runs
    // (upstream openai.zig:230 runNamed's registry.add + defer remove).
    let owner = key_digest;
    let cancellation = crate::cancel_ids::Registration::new(&[id.as_str()], owner);
    let cancel_entry = cancellation.entry();
    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    // The model the reply names: the request's own when it names a served
    // id, else the served name (openai.zig:174's plan.named)
    let model = reply_model(&state, &body);
    // The request's trace: reply-log line, journal start and quarantine
    // (openai.zig:211's runNamed).
    let key_label = state.auth.match_headers(&headers).unwrap_or_default();
    let (mut trace, quarantined) =
        crate::request_trace::begin_request(&state.config, &id, &body, true, &key_label);
    if quarantined {
        let (status, body) = trace.refuse(&id);
        trace.finish();
        return (
            StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_REQUEST),
            crate::json_write::PythonJson(body),
        )
            .into_response();
    }
    // The unified host plan (openai.zig:119): all plan-stage checks in
    // upstream order before the prepare/render stage.
    let plan = match crate::openai_plan::plan(&state, true, &body, None, false, Some(&id)) {
        Ok(plan) => plan,
        Err(refused) => {
            let code = StatusCode::from_u16(refused.status()).unwrap_or(StatusCode::BAD_REQUEST);
            let payload = crate::errors::wrap_error(crate::errors::error_body(
                &refused, "messages",
            ));
            trace.reply(code.as_u16(), &payload);
            trace.finish();
            return (code, crate::json_write::PythonJson(payload)).into_response();
        }
    };
    let stream = plan.stream;
    let policy = crate::tool_stream::Policy::new(plan.policy_single);
    // The tools the reply's calls parse against (upstream's input.tools:
    // tool_specs.zig:58's active — none for "none", only the named one for a
    // named function, so a choice that filters also gates the parse)
    let tools = plan.tools.clone();
    // `n` above 1 fans the one prompt into n engine requests with derived
    // seeds and merges them (choices.zig; openai.zig:236).
    if plan.choices > 1 {
        let children = crate::completions::choice_children(&state, &body, &plan);
        if stream {
            return crate::completions::serve_fan_stream_pub(
                state.clone(),
                children,
                body.clone(),
                plan.separate_usage,
                true,
                crate::prompt_list::PromptSum::Once,
                key_digest,
                id,
                model,
                created,
                gate_held,
                cancellation,
                cancel_entry,
                trace,
                tools,
                policy,
            );
        }
        let (status, payload) = tokio::task::block_in_place(|| {
            crate::completions::run_fan_whole(
                &state,
                &children,
                &body,
                &id,
                &model,
                created,
                key_digest,
                cancel_entry,
                true,
                crate::prompt_list::PromptSum::Once,
                true,
                &tools,
                &policy,
            )
        });
        drop(cancellation);
        let code = StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_REQUEST);
        trace.reply(code.as_u16(), &payload);
        trace.finish();
        return (code, crate::json_write::PythonJson(payload)).into_response();
    }
    // --cortheon: the request's turn, its input given the note, the tools and
    // earlier hidden messages; None when Cortheon stays out. Upstream
    // openai.zig:239's `cortheon.begin`.
    let mut cortheon_turn: Option<(
        crate::cortheon::cortheon::Turn,
        crate::cortheon::cortheon::Input,
    )> = None;
    if state.cortheon.is_some() {
        let normalized = crate::messages::normalize_with(
            body.get("messages"),
            state.text.as_ref().map(|t| t.late_system).unwrap_or("system"),
            state
                .text
                .as_ref()
                .map(|t| t.needs_user_after_tool)
                .unwrap_or_default(),
            state.media(),
        )
        .map(crate::messages::tool_arguments);
        if let Ok(normalized) = normalized {
            let cache_salt = match crate::cache_salt::request_salt(
                &state.tool_ids,
                state.config.cache_salt_per_key,
                &body,
                key_digest,
            ) {
                Ok(salt) => salt,
                Err(refused) => {
                    let code = StatusCode::from_u16(refused.status())
                        .unwrap_or(StatusCode::BAD_REQUEST);
                    let payload = crate::errors::wrap_error(crate::errors::error_body(
                        &refused, "messages",
                    ));
                    trace.reply(code.as_u16(), &payload);
                    trace.finish();
                    return (code, crate::json_write::PythonJson(payload)).into_response();
                }
            };
            let mut fields = body.clone();
            if let Some(o) = fields.as_object_mut() {
                o.remove("messages");
                o.remove("tools");
                o.remove("stream");
                o.remove("stream_options");
                o.remove("model");
                o.remove("cortheon");
            }
            let mut input = crate::cortheon::cortheon::Input {
                messages: normalized,
                tools: tools.clone(),
                cache_salt,
                fields,
            };
            if let Some(turn) = crate::cortheon::cortheon::begin(
                state.cortheon.clone(),
                &body,
                &id,
                &mut input,
            ) {
                cortheon_turn = Some((turn, input));
            }
        }
    }
    if stream {
        if cortheon_turn.is_some() {
            let refused = crate::errors::Refused::request(
                "streaming with --cortheon is not supported in this build; send \"cortheon\": false or stream: false",
            );
            let body = crate::errors::wrap_error(crate::errors::error_body(&refused, "messages"));
            trace.reply(StatusCode::BAD_REQUEST.as_u16(), &body);
            trace.finish();
            return (StatusCode::BAD_REQUEST, crate::json_write::PythonJson(body))
                .into_response();
        }
        // The real stream (upstream chat.zig's streaming): the role chunk, one
        // content chunk a round through the incremental decode, the last chunk
        // with the finish reason and the usage, then [DONE].
        let start = match tokio::task::block_in_place(|| {
            submit_streaming_planned(
                &state,
                &body,
                &plan,
                Some(cancel_entry.clone()),
                key_digest,
            )
        }) {
            Ok(parts) => parts,
            // A context refusal reaches the client inside the stream the way
            // upstream's does (openai.zig:348 streamedContext): the stream
            // opens, the role chunk without tools, the error chunk, [DONE]
            Err(refused) if refused.kind == crate::errors::Kind::ContextLength => {
                let (sse_tx, sse_rx) = tokio::sync::mpsc::channel::<
                    Result<SseEvent, std::convert::Infallible>,
                >(8);
                std::thread::spawn(move || {
                    trace.open();
                    let send = |event: Result<SseEvent, std::convert::Infallible>| {
                        sse_tx.blocking_send(event)
                    };
                    if tools.is_empty() {
                        let role = chunk_body(
                            &id, &model, created,
                            json!({"role": "assistant"}), None, true,
                        );
                        trace.event(Some(&role));
                        let _ = send(Ok(SseEvent::default()
                            .data(crate::json_write::dumps(&role))));
                    }
                    let error = crate::errors::wrap_error(
                        crate::errors::error_body(&refused, "messages"),
                    );
                    trace.event(Some(&error));
                    let _ = send(Ok(SseEvent::default()
                        .data(crate::json_write::dumps(&error))));
                    trace.event(None);
                    let _ = send(Ok(SseEvent::default().data("[DONE]")));
                    trace.finish();
                });
                return Sse::new(tokio_stream::wrappers::ReceiverStream::new(sse_rx))
                    .keep_alive(KeepAlive::default())
                    .into_response();
            }
            Err(refused) => {
                let code = StatusCode::from_u16(refused.status())
                    .unwrap_or(StatusCode::BAD_REQUEST);
                let body = crate::errors::wrap_error(crate::errors::error_body(
                    &refused, "messages",
                ));
                trace.reply(code.as_u16(), &body);
                trace.finish();
                return (code, crate::json_write::PythonJson(body))
                    .into_response();
            }
        };
        let (chunk_tx, mut chunk_rx) = tokio::sync::mpsc::channel::<ChunkOut>(16);
        let text_arc = state.text.clone().expect("checked above");
        let id_for_stream = id.clone();
        let model_for_stream = model.clone();
        let tools = tools.clone();
        let policy = policy.clone();
        let call_ids = Some(BridgeCallIds {
            calls: crate::ids::Calls::new(&state.tool_ids, body.clone()),
            choice: 0,
        });
        std::thread::spawn(move || {
            let _cancellation = cancellation;
            let _gate = gate_held;
            let separate_usage = body
                .get("stream_options")
                .and_then(Value::as_object)
                .is_some_and(|o| o.get("include_usage").is_some_and(crate::pyrepr::truthy));
            let _ = bridge(start, chunk_tx, id_for_stream, model_for_stream, created, text_arc, tools, policy, true, separate_usage, state, call_ids);
        });
        // The chunks out as SSE data, [DONE] at the end (the chat surface's
        // own reading of the stream's end).
        let (sse_tx, sse_rx) = tokio::sync::mpsc::channel::<Result<SseEvent, std::convert::Infallible>>(16);
        std::thread::spawn(move || {
            trace.open();
            let request_id = format!("req-{}", crate::confidential_output::next_serial());
            while let Some(out) = chunk_rx.blocking_recv() {
                let done = matches!(out, ChunkOut::Done);
                let event = match out {
                    ChunkOut::Chunk(body) => {
                        let shown = crate::confidential_output::event(body, &request_id);
                        trace.event(Some(&shown));
                        SseEvent::default().data(crate::json_write::dumps(&shown))
                    }
                    ChunkOut::Done => {
                        trace.event(None);
                        SseEvent::default().data("[DONE]")
                    }
                };
                if sse_tx.blocking_send(Ok(event)).is_err() || done {
                    break;
                }
            }
            trace.finish();
        });
        Sse::new(tokio_stream::wrappers::ReceiverStream::new(sse_rx))
            .keep_alive(KeepAlive::default())
            .into_response()
    } else {
    let mut cortheon_summary: Option<Value> = None;
    let mut cortheon_conversation: Option<Vec<Value>> = None;
    let mut cortheon_tools: Option<Vec<Value>> = None;
    let (reply, calls) = if let Some((mut turn, mut input)) = cortheon_turn.take() {
        let gone = || false;
        let mut reply = match tokio::task::block_in_place(|| {
            crate::cortheon::r#loop::whole(&mut turn, &state, &mut input, &gone)
        }) {
            Ok(reply) => reply,
            Err(crate::cortheon::r#loop::Failure::Refused(refused)) => {
                let code =
                    StatusCode::from_u16(refused.status()).unwrap_or(StatusCode::BAD_REQUEST);
                let body = crate::errors::wrap_error(crate::errors::error_body(
                    &refused, "messages",
                ));
                trace.reply(code.as_u16(), &body);
                trace.finish();
                return (code, crate::json_write::PythonJson(body))
                    .into_response();
            }
            Err(crate::cortheon::r#loop::Failure::Cancelled) => {
                let refused = crate::errors::Refused::request("the request was cancelled");
                let body = crate::errors::wrap_error(
                    crate::errors::error_body(&refused, "messages"),
                );
                trace.reply(StatusCode::BAD_REQUEST.as_u16(), &body);
                trace.finish();
                return (
                    StatusCode::BAD_REQUEST,
                    crate::json_write::PythonJson(body),
                )
                    .into_response();
            }
        };
        // The client's calls: every call but Cortheon's own (openai_calls.zig)
        let calls = attach_calls_with_metrics(
            &mut reply,
            &input.tools,
            &policy,
            Some(&state.metrics),
        );
        let mut calls = crate::cortheon::cortheon::client_calls(calls);
        if let Some(list) = calls.as_mut() {
            let mut call_ids = crate::ids::Calls::new(&state.tool_ids, body.clone());
            crate::openai_calls::numbered(list, &mut call_ids, 0);
            reply.tool_calls = Some(list.clone());
        }
        if calls.is_none() && reply.finish_reason == "tool_calls" {
            reply.finish_reason = "stop";
        }
        reply.tool_calls = calls.clone();
        cortheon_summary = Some(turn.summary());
        let message = crate::warm::message_of(&reply, calls.as_ref());
        turn.remember(&input, &message);
        cortheon_conversation = Some(input.messages.clone());
        cortheon_tools = Some(input.tools.clone());
        (reply, calls)
    } else {
        let mut reply = match tokio::task::block_in_place(|| {
            generate_planned_cancel(&state, &body, &plan, Some(cancel_entry), key_digest)
        }) {
            Ok(reply) => reply,
            Err(refused) => {
                let code =
                    StatusCode::from_u16(refused.status()).unwrap_or(StatusCode::BAD_REQUEST);
                let body = crate::errors::wrap_error(crate::errors::error_body(
                    &refused, "messages",
                ));
                trace.reply(code.as_u16(), &body);
                trace.finish();
                return (code, crate::json_write::PythonJson(body))
                    .into_response();
            }
        };
        // The reply's calls parsed out of its content (openai.zig:309)
        let mut call_ids = crate::ids::Calls::new(&state.tool_ids, body.clone());
        let calls = attach_calls_numbered(
            &mut reply,
            &tools,
            &policy,
            Some(&state.metrics),
            &mut call_ids,
            0,
        );
        (reply, calls)
    };
        let mut whole = whole_body(&id, &model, created, &reply, calls.as_deref());
        if let Some(summary) = cortheon_summary {
            whole["cortheon"] = summary;
        }
        // The next turn's prompt prefilled in the background, from the
        // reply as its client got it (openai.zig:363's warmNext)
        let conversation = cortheon_conversation.unwrap_or_else(|| {
            body.get("messages")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default()
        });
        let warm_tools = cortheon_tools.as_deref().unwrap_or(&tools);
        let warm_salt = crate::cache_salt::request_salt(
            &state.tool_ids,
            state.config.cache_salt_per_key,
            &body,
            key_digest,
        )
        .unwrap_or(0);
        crate::warm::reply(
            &state,
            &conversation,
            warm_tools,
            &crate::warm::message_of(&reply, calls.as_ref()),
            reply.thinking,
            reply.effort.as_deref(),
            warm_salt,
        );
        trace.reply(StatusCode::OK.as_u16(), &whole);
        trace.finish();
        (StatusCode::OK, crate::json_write::PythonJson(whole)).into_response()
    }
}

/// The stream bridge: the engine's events to SSE chunks. The role chunk first
/// (upstream emits it before the sink's first call, chat.zig:477), one content
/// chunk a round through the incremental decode — the thinking split while
/// streaming holds partial markers, so reasoning deltas arrive before content
/// deltas — then the last chunk with the finish reason and the usage, and
/// [DONE]. Upstream: chat.zig's streaming loop over its StreamSink
/// (chat.zig:380-460).
#[derive(Debug)]
pub(crate) struct SendError;

/// The text a stream has sent: Python's `streamed = visible`, grown by its
/// delta while it only grows. Upstream: `Shown` (chat.zig:281) - the pointer
/// fast path of `after` rides on the append-only decode buffer; this port's
/// shown text is rebuilt each round, so the startsWith check decides alone.
#[derive(Default)]
struct Shown {
    text: String,
    chars: usize,
    extends: bool,
}

impl Shown {
    /// Python's `now[len(shown):]`; a rebuilt `now` re-sends from the
    /// character count. Upstream: `after` (chat.zig:289).
    fn after<'a>(&mut self, now: &'a str) -> &'a str {
        self.extends = now.starts_with(&self.text);
        if !self.extends {
            return crate::reply_text::after_chars(now, self.chars);
        }
        &now[self.text.len()..]
    }

    /// Upstream: `set` (chat.zig:297).
    fn set(&mut self, now: &str, delta: &str) {
        if self.extends {
            self.text.push_str(delta);
            self.chars += crate::reply_text::char_count(delta);
        } else {
            self.text.clear();
            self.text.push_str(now);
            self.chars = crate::reply_text::char_count(now);
        }
    }
}

/// What the stream bridge hands its consumer: one OpenAI-style chunk body
/// (the shape the chat route sends as SSE data and the Messages route
/// translates, upstream's `Out.event` payload), or the stream's end.
pub enum ChunkOut {
    Chunk(Value),
    Done,
}

/// Where the bridge writes: a route's channel, or a fanned choice directly
/// (one worker drains and fans a choice without a channel reader thread).
enum BridgeOut {
    Channel(tokio::sync::mpsc::Sender<ChunkOut>),
    Fan {
        choice: crate::prompt_list::Choice,
        last: std::time::Instant,
        keepalive_every: Option<std::time::Duration>,
    },
}

impl BridgeOut {
    fn send(&mut self, out: ChunkOut) -> Result<(), SendError> {
        match self {
            BridgeOut::Channel(sender) => sender.blocking_send(out).map_err(|_| SendError),
            BridgeOut::Fan { choice, last, .. } => {
                if let ChunkOut::Chunk(body) = out {
                    choice.event(Some(body)).map_err(|_| SendError)?;
                }
                *last = std::time::Instant::now();
                Ok(())
            }
        }
    }

    /// Per-choice keepalive after a streamed fan's silence (prompt_list.zig:130).
    fn keepalive(&mut self) -> Result<(), SendError> {
        if let BridgeOut::Fan {
            choice,
            last,
            keepalive_every: Some(every),
        } = self
        {
            if last.elapsed() >= *every {
                choice.keepalive().map_err(|_| SendError)?;
                *last = std::time::Instant::now();
            }
        }
        Ok(())
    }

    fn polling(&self) -> bool {
        matches!(
            self,
            BridgeOut::Fan {
                keepalive_every: Some(_),
                ..
            }
        )
    }
}

/// The stream's own state: the filters, the streamer, what went out.
struct Bridge {
    out: BridgeOut,
    id: String,
    model: String,
    created: u64,
    thinking: bool,
    text: Arc<crate::Text>,
    tools: Vec<Value>,
    policy: crate::tool_stream::Policy,
    has_tools: bool,
    streamer: Option<crate::tool_stream::Streamer>,
    incremental: crate::reply_text::Incremental,
    shown: Shown,
    shown_reasoning: Shown,
    streamed_prose: bool,
    prose_sent: String,
    stops: Vec<String>,
    ignore_eos: bool,
    effort: Option<String>,
    exact: bool,
    drafts: bool,
    engine: String,
    received: std::time::Instant,
    prefilled: Option<std::time::Instant>,
    first: Option<std::time::Instant>,
    compaction: Option<Value>,
    /// The chat surface's chunks; a completion's carry `text`
    /// (openai.zig:257-273).
    is_chat: bool,
    /// ``stream_options.include_usage``: the usage a chunk of its own
    /// follows the stream with (openai.zig:523-533).
    separate_usage: bool,
    /// tensorfold token streams: raw committed chunks and semantic anchors.
    token_stream: bool,
    token_cursor: crate::token_stream::Cursor,
    collected: Vec<u32>,
    token_stream_done: bool,
    max_tokens: u32,
    return_token_ids: bool,
    message_starts: Vec<u32>,
    report_seed: bool,
    seed: Option<u64>,
    /// Choice 0 of a chat fan: prefill the next turn after the reply (openai.zig:374 warmNext).
    warm: Option<BridgeWarm>,
    /// The request's keyed call-id generator and this choice's index
    /// (openai.zig:262's `call_ids` + `plan.input.choice`).
    call_ids: Option<BridgeCallIds>,
}

/// The request-keyed tool-call ids a streamed chat bridge stamps on its call
/// deltas (`openai_calls.streamed`, openai_calls.zig:73).
#[derive(Clone)]
pub(crate) struct BridgeCallIds {
    pub calls: crate::ids::Calls,
    pub choice: u32,
}

/// The warm-prefill inputs a streamed choice-0 chat bridge needs after its reply.
#[derive(Clone)]
pub(crate) struct BridgeWarm {
    pub conversation: Vec<Value>,
    pub tools: Vec<Value>,
    pub salt: u64,
}

impl Bridge {
    fn send(&mut self, body: Value) -> Result<(), SendError> {
        self.out.send(ChunkOut::Chunk(body))
    }

    /// The stream's end: the consumer writes its own last line (the chat
    /// route's [DONE], the Messages route's message_stop).
    fn done(&mut self) -> Result<(), SendError> {
        self.out.send(ChunkOut::Done)
    }

    fn chunk(&mut self, mut delta: Value, kind: Option<&str>) -> Result<(), SendError> {
        if let Some(ids) = self.call_ids.as_mut() {
            crate::openai_calls::streamed(&mut delta, &mut ids.calls, ids.choice);
        }
        let mut body = chunk_body(
            &self.id,
            &self.model,
            self.created,
            delta.clone(),
            kind,
            self.is_chat,
        );
        if self.token_stream {
            if let Some(o) = body.as_object_mut() {
                crate::token_stream::anchor(o, self.token_cursor, Some(&delta));
            }
        }
        self.send(body)
    }

    /// Whether the collected prefix ends a stop string.
    fn stop_hit(&self) -> bool {
        if self.stops.is_empty() {
            return false;
        }
        let view: Vec<&str> = self.stops.iter().map(String::as_str).collect();
        let tail = crate::reply_text::Stops { strings: &view }.tail();
        let start = self.collected.len().saturating_sub(tail);
        let text = self.text.tokenizer.decode(&self.collected[start..]);
        self.stops.iter().any(|s| text.contains(s.as_str()))
    }

    /// The assistant role before the first prose of a tool-using stream.
    /// Upstream: `prose` (openai.zig:449).
    fn prose(&mut self) -> Result<(), SendError> {
        if self.streamed_prose {
            return Ok(());
        }
        self.streamed_prose = true;
        self.chunk(json!({"role": "assistant"}), None)
    }

    /// The one-call policy on a streamed delta: text filtered, tool_calls
    /// dropped; None when nothing is left. Upstream: `policyDelta`
    /// (openai.zig:436).
    fn policy_delta(&mut self, delta: Value) -> Option<Value> {
        if !self.policy.single {
            return crate::pyrepr::truthy(&delta).then_some(delta);
        }
        match delta {
            Value::String(s) => {
                let t = self.policy.text(&s);
                if t.is_empty() { None } else { Some(Value::String(t)) }
            }
            Value::Object(o) => {
                let content: Option<String> = o
                    .get("content")
                    .and_then(Value::as_str)
                    .map(|c| self.policy.text(c));
                let mut out = serde_json::Map::new();
                for (k, v) in o {
                    if k == "tool_calls" || (k == "content" && v.is_string()) {
                        continue;
                    }
                    out.insert(k, v);
                }
                if let Some(t) = content {
                    if !t.is_empty() {
                        out.insert("content".into(), Value::String(t));
                    }
                }
                if out.is_empty() { None } else { Some(Value::Object(out)) }
            }
            _ => None,
        }
    }

    /// The sink the streaming loop emits through: without tools the delta
    /// goes out as it is; with tools it is filtered, the prose preceded by
    /// the role chunk, its text remembered for the finish's `kept`.
    /// Upstream: `StreamSink.call` (openai.zig:418).
    fn sink(&mut self, delta: Value) -> Result<(), SendError> {
        if !self.has_tools {
            return self.chunk(delta, None);
        }
        let Some(d) = self.policy_delta(delta) else { return Ok(()) };
        self.prose()?;
        match &d {
            Value::String(s) => self.prose_sent.push_str(s),
            Value::Object(o) => {
                if let Some(Value::String(c)) = o.get("content") {
                    self.prose_sent.push_str(c);
                }
            }
            _ => {}
        }
        self.chunk(d, None)
    }

    /// One token batch: the incremental decode, the reasoning delta, the
    /// prose with the call markup hidden, the Streamer's deltas.
    /// Upstream: chat.zig:388-410.
    fn tokens(&mut self, tokens: &[u32]) -> Result<(), SendError> {
        if self.token_stream && !self.token_stream_done {
            let mut landed: Vec<u32> = Vec::new();
            for &t in tokens {
                if self.token_stream_done {
                    break;
                }
                self.collected.push(t);
                landed.push(t);
                let eos = !self.ignore_eos && self.text.eos.contains(&t);
                let at_limit = self.max_tokens > 0
                    && self.collected.len() >= self.max_tokens as usize;
                if eos || self.stop_hit() || at_limit {
                    self.token_stream_done = true;
                }
            }
            if !landed.is_empty() {
                let offset = self.token_cursor.count;
                let payload = crate::token_stream::payload(
                    &self.id,
                    &self.model,
                    offset,
                    &landed,
                );
                self.send(payload)?;
                self.token_cursor = crate::token_stream::Cursor {
                    count: offset + landed.len(),
                    last: landed.last().copied(),
                };
            }
        }
        let all = self
            .incremental
            .extend(tokens, |ids| self.text.tokenizer.decode(ids))
            .to_string();
        if self.incremental.pending() {
            return Ok(()); // a character still split across tokens (chat.zig:390)
        }
        // The stop strings hide what they hit while it streams (chat.zig:388)
        let view: Vec<&str> = self.stops.iter().map(String::as_str).collect();
        let view = crate::reply_text::Stops { strings: &view };
        let text = view.visible(&all, true).to_string();
        let (reasoning, answer) = if self.thinking {
            let (r, a) = crate::reply_text::split_thinking(&text, false, self.text.markers);
            (r, a)
        } else {
            (String::new(), text)
        };
        let piece = self.shown_reasoning.after(&reasoning);
        if !piece.is_empty() {
            let piece = piece.to_string();
            self.shown_reasoning.set(&reasoning, &piece);
            self.sink(json!({"reasoning_content": piece}))?;
        }
        // The call markup hides from the prose, the tail held back
        // (chat.zig:400-402: hideInto, then heldBack — once a call hides,
        // the trailing whitespace stays unsent, so the stream sends
        // nothing the whole reply's call-parse would not show)
        let shown = if self.has_tools {
            let hidden = crate::reply_text::hide_tool_calls_deferred(&answer, false);
            crate::reply_text::held_back(&hidden, true).to_string()
        } else {
            answer.clone()
        };
        let vis = crate::reply_text::held_back(&shown, self.has_tools);
        let delta = self.shown.after(vis);
        if !delta.is_empty() {
            let delta = delta.to_string();
            self.shown.set(vis, &delta);
            self.sink(Value::String(delta))?;
        }
        // The streamer reads the answer, never the reasoning (chat.zig:408)
        if let Some(c) = &mut self.streamer {
            let mut out = Vec::new();
            c.feed(&answer, &mut out);
            for d in out {
                self.sink(d)?;
            }
        }
        Ok(())
    }

    /// The finish: the closing call, the final prose and reasoning pieces,
    /// the end-of-stream calls, the last chunk with the finish reason and
    /// the usage. Upstream: chat.zig:470-510 and openai.zig:495-538.
    #[allow(clippy::too_many_arguments)]
    fn finish(
        &mut self,
        reason: Reason,
        prompt_len: usize,
        completion_tokens: usize,
        cached: u32,
        stats: &tensorfold_engine::Stats,
        cache_why: bool,
        metrics: &crate::metrics::Metrics,
        state: &crate::state::AppState,
    ) -> Result<(), SendError> {
        let finished = std::time::Instant::now();
        // The eos the model wrote ends the reply: the strip before the
        // re-decode (chat.zig:474), the stop strings hiding what they hit
        // (chat.zig:477). What closes a call reads as markup the model wrote
        // — but only the model's own end token opens that reading
        // (chat.zig:343's eos check): a stop string, the length or
        // ignore_eos ends the reply with no call completion.
        let tokens = incremental_tokens(&self.incremental);
        let content_tokens: &[u32] = if self.ignore_eos {
            tokens
        } else {
            crate::reply_text::strip_trailing(tokens, &self.text.eos)
        };
        let raw = self.text.tokenizer.decode(content_tokens);
        let (visible, matched_stop) = {
            let view: Vec<&str> = self.stops.iter().map(String::as_str).collect();
            let view = crate::reply_text::Stops { strings: &view };
            (
                view.visible(&raw, false).to_string(),
                view.matched(&raw).map(str::to_string),
            )
        };
        let last_is_eos = tokens.last().is_some_and(|t| self.text.eos.contains(t));
        let close = if self.has_tools && last_is_eos {
            crate::tool_parse::close_call(&visible, &self.tools)
        } else {
            String::new()
        };
        let text = if close.is_empty() {
            visible
        } else {
            format!("{}{}", visible, close)
        };
        let (reasoning, content) = if self.thinking {
            let (r, a) = crate::reply_text::split_thinking(&text, true, self.text.markers);
            let r = crate::reply_text::py_strip(&r).to_string();
            (r, a)
        } else {
            (String::new(), text.clone())
        };
        // The reasoning the stream has not sent yet (chat.zig:497-500)
        if reasoning.starts_with(&self.shown_reasoning.text)
            && reasoning.len() > self.shown_reasoning.text.len()
        {
            let piece = reasoning[self.shown_reasoning.text.len()..].to_string();
            self.sink(json!({"reasoning_content": piece}))?;
        }
        // The prose the stream has not sent yet (chat.zig:502-504)
        let shown = if self.has_tools {
            crate::reply_text::finished_prose(&content)
        } else {
            content.clone()
        };
        if shown.starts_with(&self.shown.text) && shown.len() > self.shown.text.len() {
            let piece = shown[self.shown.text.len()..].to_string();
            self.sink(Value::String(piece))?;
        }
        let mut finish_reason = match reason {
            Reason::Stop | Reason::Cancelled => "stop",
            _ => "length",
        };
        // The closing call's deltas (chat.zig:505-507), or the max_tokens cut
        // of an open call (tool_stream.zig:503 finishCut).
        if let Some(c) = &mut self.streamer {
            let fed: String = if self.thinking {
                content.clone()
            } else {
                text.clone()
            };
            let mut out = Vec::new();
            if finish_reason == "length" {
                c.finish_cut(&fed, &mut out);
            } else if !close.is_empty() {
                c.feed(&fed, &mut out);
            }
            for d in out {
                self.sink(d)?;
            }
        }
        // The end-of-stream calls (openai.zig:495-520)
        let mut kept_runtime: Option<Value> = None;
        let mut final_calls: Option<Vec<Value>> = None;
        if self.has_tools {
            let parsed =
                crate::tool_parse::parse(&content, &self.tools, self.policy.max_calls());
            if parsed.rejected_envelopes > 0 {
                metrics.kept_tool_calls(parsed.kept_unoffered, parsed.kept_malformed);
                kept_runtime = Some(kept_block(&parsed));
            }
            let mut calls: Option<Vec<Value>> = parsed.calls.clone().map(|c| {
                if self.policy.single && c.len() > 1 {
                    c.into_iter().take(1).collect()
                } else {
                    c
                }
            });
            if let (Some(list), Some(ids)) = (calls.as_mut(), self.call_ids.as_mut()) {
                crate::openai_calls::numbered(list, &mut ids.calls, ids.choice);
            }
            final_calls = calls.clone();
            // `attach_calls`: the parsed content replaces the reply's only when
            // calls exist or the one-call policy filters it (openai_calls.zig:37).
            let reply_content = if calls.is_some() || self.policy.single {
                self.policy.parsed_content(&parsed.content)
            } else {
                content.clone()
            };
            // The tail the one-call filter held back (openai.zig:500)
            let tail = self.policy.flush();
            if !tail.is_empty() {
                self.prose()?;
                self.prose_sent.push_str(&tail);
                self.chunk(Value::String(tail), None)?;
            }
            let mut streamed_calls = self.streamer.as_ref().is_some_and(|s| s.streamed());
            if self.policy.single {
                streamed_calls = false;
            }
            if let Some(c) = calls.as_ref() {
                if !streamed_calls {
                    // The role before the calls, then each call's deltas
                    self.chunk(json!({"role": "assistant"}), None)?;
                    for d in crate::tool_parse::deltas(c) {
                        self.chunk(d, None)?;
                    }
                }
                if finish_reason == "stop" {
                    finish_reason = "tool_calls";
                }
            }
            // Replaying calls does not account for envelopes retained as
            // content (openai.zig:565-570).
            if !reply_content.is_empty() && self.prose_sent.is_empty() {
                if calls.is_none() {
                    self.prose()?;
                }
                self.chunk(Value::String(reply_content), None)?;
            } else if let Some(rest) = self.policy.kept(&reply_content, &self.prose_sent) {
                self.chunk(Value::String(rest.to_string()), None)?;
            }
        }
        let reasoning_tokens = if self.thinking {
            crate::reply_text::reasoning_count(
                incremental_tokens(&self.incremental),
                self.text.think_end,
            )
        } else {
            0
        };
        let mut last = chunk_body(
            &self.id,
            &self.model,
            self.created,
            json!({}),
            Some(finish_reason),
            self.is_chat,
        );
        let completion_tokens = if self.token_stream {
            self.collected.len()
        } else {
            completion_tokens
        };
        if self.token_stream {
            if let Some(o) = last.as_object_mut() {
                crate::token_stream::anchor(o, self.token_cursor, None);
            }
        }
        let usage = json!({
            "prompt_tokens": prompt_len,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_len + completion_tokens,
            "prompt_tokens_details": {"cached_tokens": cached},
            "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
        });
        if !self.separate_usage {
            last["usage"] = usage.clone();
        }
        // The runtime and speculative objects (chat.zig:513-547), the
        // extras on the last chunk (openai.zig:521's extras call)
        let runtime_tokens: &[u32] = if self.token_stream {
            &self.collected
        } else {
            incremental_tokens(&self.incremental)
        };
        let (runtime, speculative) = runtime_objects(
            self.thinking,
            self.effort.as_deref(),
            &self.engine,
            self.exact,
            self.drafts,
            runtime_tokens,
            stats,
            self.received,
            self.prefilled,
            self.first,
            finished,
        );
        let (mut runtime, speculative) = (runtime, speculative);
        if self.report_seed {
            if let Some(seed) = self.seed {
                runtime["seed"] = json!(seed);
            }
        }
        // The compaction object of the stamp (compact.zig:83's stamp, the
        // streamed shape)
        let mut runtime = runtime;
        if let Some(kept) = kept_runtime {
            runtime["kept_tool_calls"] = kept;
        }
        if self.return_token_ids {
            runtime["token_ids"] = json!(if self.token_stream {
                self.collected.clone()
            } else {
                incremental_tokens(&self.incremental).to_vec()
            });
        }
        if cache_why {
            crate::cache_why::apply(&mut runtime, stats.prompt_cache.as_ref(), &self.message_starts, self.is_chat);
        }
        if let Some(c) = &self.compaction {
            // the stamp's window and the prompt's use of it ride the
            // compaction object's own fields (compact.zig:106/118-119)
            runtime["context_window"] = c["context_window"].clone();
            runtime["context_used"] = c["context_used"].clone();
            runtime["compaction"] = c.clone();
        }
        response_extras(
            &mut last,
            matched_stop.as_deref(),
            &runtime,
            &speculative,
        );
        self.send(last)?;
        if self.separate_usage {
            // The usage a chunk of its own: empty choices (openai.zig:525-
            // 532)
            let mut extra = chunk_body(
                &self.id,
                &self.model,
                self.created,
                Value::Null,
                None,
                self.is_chat,
            );
            extra["choices"] = json!([]);
            extra["usage"] = usage;
            if self.token_stream {
                if let Some(o) = extra.as_object_mut() {
                    crate::token_stream::anchor(o, self.token_cursor, None);
                }
            }
            self.send(extra)?;
        }
        self.done()?;
        if let Some(warm) = &self.warm {
            let message = if let Some(calls) = &final_calls {
                let mut m = json!({"role": "assistant", "content": Value::Null});
                m["tool_calls"] = Value::Array(calls.clone());
                m
            } else {
                json!({"role": "assistant", "content": content})
            };
            crate::warm::reply(
                state,
                &warm.conversation,
                &warm.tools,
                &message,
                self.thinking,
                self.effort.as_deref(),
                warm.salt,
            );
        }
        Ok(())
    }
}

/// The stream bridge: the engine's events to SSE chunks. The role chunk first
/// when no tools are offered (a tool-using stream opens it before the first
/// prose, openai.zig:477), one chunk a round through the incremental decode,
/// the last chunk with the finish reason and the usage, then [DONE].
/// Upstream: chat.zig's streaming loop over its StreamSink (chat.zig:380-460).
/// The stream bridge: the engine's events to the chunk stream. The chat
/// route sends the chunks as SSE data; the Messages route translates them
/// (upstream: the Run's chunks through the Wire, anthropic.zig:101).
#[allow(clippy::too_many_arguments)]
pub(crate) fn bridge(
    start: StreamStart,
    sender: tokio::sync::mpsc::Sender<ChunkOut>,
    id: String,
    model: String,
    created: u64,
    text: Arc<crate::Text>,
    tools: Vec<Value>,
    policy: crate::tool_stream::Policy,
    is_chat: bool,
    separate_usage: bool,
    state: Arc<crate::state::AppState>,
    call_ids: Option<BridgeCallIds>,
) -> Result<(), SendError> {
    bridge_with_warm(
        start,
        sender,
        id,
        model,
        created,
        text,
        tools,
        policy,
        is_chat,
        separate_usage,
        None,
        state,
        call_ids,
    )
}

/// `bridge` with an optional choice-0 chat warm-prefill context (choices.zig:49's `warm = i == 0`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn bridge_with_warm(
    start: StreamStart,
    sender: tokio::sync::mpsc::Sender<ChunkOut>,
    id: String,
    model: String,
    created: u64,
    text: Arc<crate::Text>,
    tools: Vec<Value>,
    policy: crate::tool_stream::Policy,
    is_chat: bool,
    separate_usage: bool,
    warm: Option<BridgeWarm>,
    state: Arc<crate::state::AppState>,
    call_ids: Option<BridgeCallIds>,
) -> Result<(), SendError> {
    bridge_with_warm_out(
        start,
        BridgeOut::Channel(sender),
        id,
        model,
        created,
        text,
        tools,
        policy,
        is_chat,
        separate_usage,
        warm,
        state,
        call_ids,
    )
}

/// A fanned choice's bridge: the same streaming loop writing straight into
/// the choice under the fan lock (upstream's one Run.stream per choice,
/// `choices.zig:38` / `prompt_list.zig:141`), with optional per-choice
/// keepalive on silence.
#[allow(clippy::too_many_arguments)]
pub(crate) fn bridge_to_choice(
    start: StreamStart,
    choice: crate::prompt_list::Choice,
    keepalive_every: Option<std::time::Duration>,
    id: String,
    model: String,
    created: u64,
    text: Arc<crate::Text>,
    tools: Vec<Value>,
    policy: crate::tool_stream::Policy,
    is_chat: bool,
    separate_usage: bool,
    warm: Option<BridgeWarm>,
    state: Arc<crate::state::AppState>,
    call_ids: Option<BridgeCallIds>,
) -> Result<(), SendError> {
    bridge_with_warm_out(
        start,
        BridgeOut::Fan {
            choice,
            last: std::time::Instant::now(),
            keepalive_every,
        },
        id,
        model,
        created,
        text,
        tools,
        policy,
        is_chat,
        separate_usage,
        warm,
        state,
        call_ids,
    )
}

#[allow(clippy::too_many_arguments)]
fn bridge_with_warm_out(
    start: StreamStart,
    out: BridgeOut,
    id: String,
    model: String,
    created: u64,
    text: Arc<crate::Text>,
    tools: Vec<Value>,
    policy: crate::tool_stream::Policy,
    is_chat: bool,
    separate_usage: bool,
    warm: Option<BridgeWarm>,
    state: Arc<crate::state::AppState>,
    call_ids: Option<BridgeCallIds>,
) -> Result<(), SendError> {
    let StreamStart {
        id: request_id,
        receiver,
        prompt_len,
        thinking,
        think_end: _,
        stops,
        ignore_eos,
        effort,
        exact,
        drafts,
        engine,
        received,
        compaction,
        token_stream,
        max_tokens,
        return_token_ids,
        message_starts,
        report_seed,
        seed,
        ..
    } = start;
    let mut receiver = receiver;
    let result = bridge_inner(
        &mut receiver,
        out,
        id,
        model,
        created,
        text,
        tools,
        policy,
        is_chat,
        separate_usage,
        prompt_len,
        thinking,
        stops,
        ignore_eos,
        effort,
        exact,
        drafts,
        engine,
        received,
        compaction,
        token_stream,
        max_tokens,
        return_token_ids,
        message_starts,
        report_seed,
        seed,
        warm,
        call_ids,
        &state,
    );
    if result.is_err() {
        // The consumer is gone (upstream: the sink's emit failing,
        // chat.zig:412's `Generation.cancel`): the engine's request
        // cancelled, its end waited for, and a cancellation the engine
        // reports counted as a client disconnect (chat.zig:426)
        if let Some(engine) = state.engine.as_ref() {
            engine.cancel(request_id);
        }
        while let Some(event) = receiver.blocking_recv() {
            if let StreamEvent::Finished { reason, .. } = event {
                if reason == Reason::Cancelled {
                    state.metrics.disconnected();
                }
                break;
            }
        }
    }
    result
}

/// The bridge's streaming loop, over the mailbox the shell still owns.
#[allow(clippy::too_many_arguments)]
fn bridge_inner(
    receiver: &mut tokio::sync::mpsc::UnboundedReceiver<StreamEvent>,
    out: BridgeOut,
    id: String,
    model: String,
    created: u64,
    text: Arc<crate::Text>,
    tools: Vec<Value>,
    policy: crate::tool_stream::Policy,
    is_chat: bool,
    separate_usage: bool,
    prompt_len: usize,
    thinking: bool,
    stops: Vec<String>,
    ignore_eos: bool,
    effort: Option<String>,
    exact: bool,
    drafts: bool,
    engine: String,
    received: std::time::Instant,
    compaction: Option<Value>,
    token_stream: bool,
    max_tokens: u32,
    return_token_ids: bool,
    message_starts: Vec<u32>,
    report_seed: bool,
    seed: Option<u64>,
    warm: Option<BridgeWarm>,
    call_ids: Option<BridgeCallIds>,
    state: &crate::state::AppState,
) -> Result<(), SendError> {
    let has_tools = !tools.is_empty();
    let mut b = Bridge {
        out,
        id,
        model,
        created,
        thinking,
        text,
        tools: tools.clone(),
        policy,
        has_tools,
        streamer: has_tools.then(|| crate::tool_stream::Streamer::new(&tools)),
        incremental: crate::reply_text::Incremental::default(),
        shown: Shown::default(),
        shown_reasoning: Shown::default(),
        streamed_prose: false,
        prose_sent: String::new(),
        stops,
        ignore_eos,
        effort,
        exact,
        drafts,
        engine,
        received,
        prefilled: None,
        first: None,
        compaction,
        is_chat,
        separate_usage,
        token_stream,
        token_cursor: crate::token_stream::Cursor::default(),
        collected: Vec::new(),
        token_stream_done: false,
        max_tokens,
        return_token_ids,
        message_starts,
        report_seed,
        seed,
        warm,
        call_ids,
    };
    // Upstream StreamSink.begin (openai.zig:423): only a chat stream opens
    // with the assistant role chunk; a completion stream starts at its text.
    if !has_tools && is_chat {
        b.chunk(json!({"role": "assistant"}), None)?;
    }
    loop {
        let event = if b.out.polling() {
            loop {
                match receiver.try_recv() {
                    Ok(event) => break Some(event),
                    Err(tokio::sync::mpsc::error::TryRecvError::Empty) => {
                        b.out.keepalive()?;
                        std::thread::sleep(std::time::Duration::from_millis(2));
                    }
                    Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => break None,
                }
            }
        } else {
            receiver.blocking_recv()
        };
        let Some(event) = event else { break };
        match event {
            StreamEvent::Prefilled(_) => {
                b.prefilled = Some(std::time::Instant::now());
            }
            StreamEvent::Tokens(tokens) => {
                let now = std::time::Instant::now();
                b.first.get_or_insert(now);
                b.tokens(&tokens)?
            }
            StreamEvent::Finished {
                reason,
                completion_tokens,
                cached,
                stats,
                ..
            } => {
                if let Some(w) = &stats.prompt_cache {
                    state.metrics.note_cache(w);
                }
                b.finish(
                    reason,
                    prompt_len,
                    completion_tokens,
                    cached,
                    &stats,
                    state.config.cache_why,
                    &state.metrics,
                    state,
                )?;
                return Ok(());
            }
        }
    }
    // The channel closed without a finish (a cancel): the end alone.
    b.done()
}

/// The tokens the Incremental holds (the finished event's reasoning count).
fn incremental_tokens(inc: &crate::reply_text::Incremental) -> &[u32] {
    inc.tokens()
}

/// One streamed chunk. Upstream's reply chunks carry the same fields (the
/// route's `chunk_plan` shapes the delta; the whole-text delivery is the
/// Phase 1b shape).
fn chunk_body(
    id: &str,
    model: &str,
    created: u64,
    delta: Value,
    kind: Option<&str>,
    is_chat: bool,
) -> Value {
    // The chat chunk's delta (openai.zig:267): a bare string is prose and
    // wraps as {"content": text}, an empty one is {}, an object passes as
    // it is; a completion's chunk carries the prose in `text`
    // (openai.zig:271)
    let (object, choice) = if is_chat {
        let wrapped = match delta {
            Value::Object(_) => delta,
            Value::String(s) if !s.is_empty() => json!({"content": s}),
            _ => json!({}),
        };
        (
            "chat.completion.chunk",
            json!({
                "index": 0,
                "delta": wrapped,
                "finish_reason": kind.map(|k| Value::String(k.to_string())).unwrap_or(Value::Null),
            }),
        )
    } else {
        // Upstream openai.zig:271-285: a completion chunk's delta is the bare
        // prose string or an object carrying `content` (and `logprobs`).
        let text = match &delta {
            Value::String(s) => Value::String(s.clone()),
            Value::Object(o) => o
                .get("content")
                .and_then(Value::as_str)
                .map(|s| Value::String(s.to_string()))
                .unwrap_or_else(|| Value::String(String::new())),
            _ => Value::String(String::new()),
        };
        (
            "text_completion",
            json!({
                "index": 0,
                "text": text,
                "finish_reason": kind.map(|k| Value::String(k.to_string())).unwrap_or(Value::Null),
                "logprobs": Value::Null,
            }),
        )
    };
    json!({
        "id": id,
        "object": object,
        "created": created,
        "model": model,
        "choices": [choice],
    })
}

#[cfg(test)]
mod chunk_body_tests {
    use super::*;
    use serde_json::json;

    /// The chunk's delta shape (openai.zig:267): bare prose wraps as
    /// {"content": text} — the shape the Messages and Responses machines
    /// read — an empty string is {}, an object passes through.
    #[test]
    fn the_chunk_delta_wraps_prose() {
        let body = chunk_body("id", "m", 0, json!("hello"), None, true);
        assert_eq!(body["choices"][0]["delta"], json!({"content": "hello"}));
        let body = chunk_body("id", "m", 0, json!(""), None, true);
        assert_eq!(body["choices"][0]["delta"], json!({}));
        let body = chunk_body("id", "m", 0, json!({"role": "assistant"}), None, true);
        assert_eq!(body["choices"][0]["delta"], json!({"role": "assistant"}));
        let body = chunk_body("id", "m", 0, json!({}), Some("stop"), true);
        assert_eq!(body["choices"][0]["finish_reason"], json!("stop"));
    }
}



#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// resolveSampling (server.zig:135): the defaults under the request,
    /// the temperature gate, the seed, the greedy refusal.
    #[test]
    fn resolve_sampling_shapes() {
        let state = AppState::new(crate::Config::new("m".into()));
        let ids = [7u32, 8, 9];
        // No temperature: greedy
        let fields = json!({});
        assert!(resolve_sampling(&state, &fields, &ids).unwrap().is_none());
        // The temperature gate: 0 is greedy too
        let fields = json!({"temperature": 0});
        assert!(resolve_sampling(&state, &fields, &ids).unwrap().is_none());
        // A sampling request: its own fields, the seed keyed to the prompt
        let fields = json!({"temperature": "0.7", "top_p": 0.9, "top_k": "-5", "min_p": 0.1});
        let sampling = resolve_sampling(&state, &fields, &ids).unwrap().unwrap();
        assert_eq!(sampling.temperature, 0.7);
        assert_eq!(sampling.top_p, 0.9);
        assert_eq!(sampling.top_k, 0); // a negative top_k stores the zero it means
        assert_eq!(sampling.min_p, 0.1);
        assert_eq!(sampling.seed, tensorfold_engine::sample_seed_for(&ids, 0));
        // The request's own seed, by bits
        let fields = json!({"temperature": 1.0, "seed": -1});
        let sampling = resolve_sampling(&state, &fields, &ids).unwrap().unwrap();
        assert_eq!(sampling.seed, u64::MAX);
        // The server's defaults merge under the request
        let mut state = state;
        state.config.default_sampling = Some(json!({"temperature": 0.5, "top_p": 0.8}));
        let fields = json!({});
        let sampling = resolve_sampling(&state, &fields, &ids).unwrap().unwrap();
        assert_eq!(sampling.temperature, 0.5);
        assert_eq!(sampling.top_p, 0.8);
        // The request wins where it names
        let fields = json!({"temperature": 0.3});
        let sampling = resolve_sampling(&state, &fields, &ids).unwrap().unwrap();
        assert_eq!(sampling.temperature, 0.3);
        assert_eq!(sampling.top_p, 0.8); // the default stays
        // A bad shape refuses through the fields object
        let fields = json!({"temperature": "hot"});
        assert_eq!(
            resolve_sampling(&state, &fields, &ids),
            Err("temperature must be a finite number or null".to_string())
        );
        // The greedy-only engine refuses, its message by the defaults'
        // temperature (server.zig:143-146)
        let mut greedy = AppState::new(crate::Config::new("m".into()));
        greedy.engine_info = Some(tensorfold_engine::Info {
            greedy_only: true,
            ..tensorfold_engine::Info::default()
        });
        let fields = json!({"temperature": 0.7});
        assert_eq!(
            resolve_sampling(&greedy, &fields, &ids),
            Err("this engine decodes greedily only: send temperature 0 or leave it out".to_string())
        );
        greedy.config.default_sampling = Some(json!({"temperature": 0.5}));
        assert_eq!(
            resolve_sampling(&greedy, &json!({}), &ids),
            Err("this engine decodes greedily only and this server samples by default: send temperature 0, or serve with --temperature 0".to_string())
        );
    }

    /// The call form a rendered probe shows (server.zig:194-201): the opener
    /// before the probe's name, the lead between them, the one byte after.
    #[test]
    fn the_call_form_a_probe_shows() {
        use crate::tool_parse::{CLOSER, OPENER};
        // The JSON shape: the name inside the opener's envelope
        let rendered = format!(
            "x<|im_start|>assistant\n{OPENER}{{\"name\": \"tfprobe_fn\", \"arguments\": {{}}}}{CLOSER}<|im_end|>"
        );
        let form = find_call_form(&rendered).expect("the probe's form");
        assert_eq!(form.opener, OPENER);
        assert_eq!(form.lead.as_deref(), Some("{\"name\": \""));
        // The one byte after the name: the quote that closes it
        assert_eq!(form.tail.as_deref(), Some("\""));
        // The XML shape: the name in a function tag
        let rendered = format!("a{OPENER}\n<function=tfprobe_fn>}}");
        let form = find_call_form(&rendered).expect("the probe's form");
        assert_eq!(form.lead.as_deref(), Some("\n<function="));
        assert_eq!(form.tail.as_deref(), Some(">"));
        // The Gemma envelope
        let rendered = "<|tool_call>{\"name\": \"tfprobe_fn\"}<tool_call|>";
        let form = find_call_form(rendered).expect("the probe's form");
        assert_eq!(form.opener, "<|tool_call>");
        // The LAST opener before the name wins
        let rendered = format!("<|tool_call> far {OPENER}tfprobe_fn");
        let form = find_call_form(&rendered).expect("the probe's form");
        assert_eq!(form.opener, OPENER);
        // No name, or no call markup before it: no form
        assert!(find_call_form("no probe here").is_none());
        assert!(find_call_form("tfprobe_fn alone").is_none());
        // The name at the very end: the tail empty
        let rendered = format!("{OPENER}x tfprobe_fn");
        let form = find_call_form(&rendered).expect("the probe's form");
        assert_eq!(form.tail.as_deref(), Some(""));
    }

    /// The tool_choice required refusals, their exact words (server.zig:165,
    /// 168): the template-marks-calls refusal carries the openers upstream
    /// names.
    #[test]
    fn the_required_choice_refusals() {
        assert_eq!(
            crate::errors::Refused::request(format!(
                "tool_choice \"required\" or a named function needs a chat template that marks tool calls ({} or <|tool_call>), and this one does not: send \"auto\"",
                crate::tool_parse::OPENER
            )).message,
            format!(
                "tool_choice \"required\" or a named function needs a chat template that marks tool calls ({} or <|tool_call>), and this one does not: send \"auto\"",
                crate::tool_parse::OPENER
            )
        );
    }

    /// The context refusals' messages, exactly as chat.zig:166/168 build
    /// them: the wording clients match to compact.
    #[test]
    fn the_context_refusal_messages() {
        assert_eq!(
            context_no_room(32768, false, 33000),
            "This server's maximum context length is 32768 tokens, but the rendered prompt has 33000 tokens and leaves no room for a reply, which exceeds the context window. Compact or shorten the conversation."
        );
        // The fitted window adds its note
        assert_eq!(
            context_no_room(32768, true, 33000),
            "This server's maximum context length is 32768 tokens, the most this server's memory budget fits, but the rendered prompt has 33000 tokens and leaves no room for a reply, which exceeds the context window. Compact or shorten the conversation."
        );
        assert_eq!(
            context_too_big(32768, 30000, 4096),
            "This server's maximum context length is 32768 tokens, but the rendered prompt has 30000 tokens and requests 4096 reply tokens, which exceeds the context window. Reduce the prompt to at most 28672 prompt tokens or request at most 2768 reply tokens, including chat template and thinking tokens."
        );
        // The reply-budget math: window - limit and window - prompt
        assert!(context_too_big(100, 80, 40).contains("at most 60 prompt tokens"));
        assert!(context_too_big(100, 80, 40).contains("at most 20 reply tokens"));
    }

    /// history_len (prompt.zig:104): the no-generation render's length when
    /// it prefixes the prompt; a template with no generation suffix falls to
    /// the prompt less one.
    #[test]
    fn the_history_a_prompt_shares() {
        // A generation suffix: the history is the shared prefix
        let prompt: Vec<u32> = vec![1, 2, 3, 4, 5];
        let history: Vec<u32> = vec![1, 2, 3];
        assert_eq!(history_len(&prompt, &history), 3);
        // No shared prefix: nothing
        assert_eq!(history_len(&prompt, &[9, 9]), 0);
        // A template with no suffix: the history equals the prompt, falls
        // to the prompt less one
        assert_eq!(history_len(&prompt, &prompt), 4);
        // An empty or longer history never retains
        assert_eq!(history_len(&prompt, &[]), 0);
        assert_eq!(history_len(&prompt, &[1, 2, 3, 4, 5, 6, 7]), 0);
    }

    /// The token SHA: SHA-256 of the comma-joined ids, the first six bytes
    /// as lowercase hex (tokens.zig:101's shape, verified against the digest
    /// itself).
    #[test]
    fn the_token_sha() {
        assert_eq!(token_sha(&[1, 2, 3]), "8a6ae1512200");
        assert_eq!(token_sha(&[]), "e3b0c44298fc");
        assert_eq!(token_sha(&[42]), "73475cb40a56");
        assert_eq!(token_sha(&[151643, 151665, 11]), "265904f64992");
    }

    /// The runtime and speculative objects: the fields chat.zig:513-547
    /// puts, by name.
    #[test]
    fn the_runtime_and_speculative_objects() {
        let stats = tensorfold_engine::Stats {
            rounds: 4,
            drafted: 12,
            accepted: 9,
            min_rows: 2,
            prefill_widths: vec![2048, 512],
            prefill_raised: vec![true, false],
            loop_period: Some(7),
            prefill_seconds: Some(0.25),
            telemetry_json: String::new(),
            ..tensorfold_engine::Stats::default()
        };
        let tokens = [11, 22, 33, 44, 45];
        let received = std::time::Instant::now();
        let (runtime, speculative) = runtime_objects(
            true,
            Some("high"),
            "metal",
            true,
            false,
            &tokens,
            &stats,
            received,
            Some(received), // no decode time: prefilled == finished
            Some(received),
            received,
        );
        assert_eq!(runtime["enable_thinking"], serde_json::json!(true));
        assert_eq!(runtime["reasoning_effort"], "high");
        assert_eq!(runtime["engine"], "metal");
        // the window and its use ride the compaction stamp alone (upstream
        // compact.zig:118-119's stampToRuntime; the runtime object with
        // compaction off carries neither)
        assert!(runtime.get("context_window").is_none());
        assert!(runtime.get("context_used").is_none());
        assert_eq!(runtime["tokens_per_second"], 0.0); // no decode seconds
        assert_eq!(runtime["seconds"], 0.0);
        assert_eq!(runtime["prefill_seconds"], 0.25);
        assert_eq!(runtime["prefill_widths"], json!([2048, 512]));
        assert_eq!(runtime["prefill_raised"], json!([true, false]));
        assert_eq!(runtime["sampling"], "exact");
        assert_eq!(runtime["drafts"], serde_json::json!(false));
        assert_eq!(runtime["token_sha"], token_sha(&tokens));
        assert_eq!(runtime["min_rows"], 2);
        assert_eq!(runtime["loop"], json!({"period": 7}));
        assert_eq!(speculative["rounds"], 4);
        assert_eq!(speculative["drafted"], 12);
        assert_eq!(speculative["accepted"], 9);
        assert_eq!(speculative["acceptance_rate"], 9.0 / 12.0);
        assert_eq!(speculative["tokens_per_round"], 5.0 / 4.0);
        // Thinking off labels the effort none; a greedy reply says so
        let (runtime, _) = runtime_objects(
            false,
            None,
            "metal",
            false,
            true,
            &tokens,
            &tensorfold_engine::Stats::default(),
            received,
            None,
            None,
            received,
        );
        assert_eq!(runtime["reasoning_effort"], "none");
        assert_eq!(runtime["sampling"], "greedy");
        assert_eq!(runtime["drafts"], serde_json::json!(true));
        assert!(runtime.get("loop").is_none());
        // The proposer rides when the telemetry parses
        let stats = tensorfold_engine::Stats {
            telemetry_json: r#"{"kind": "ngram"}"#.into(),
            ..tensorfold_engine::Stats::default()
        };
        let (_, speculative) = runtime_objects(
            true, None, "metal", true, true, &tokens, &stats,
            received, None, None, received,
        );
        assert_eq!(speculative["proposer"], json!({"kind": "ngram"}));
    }
}

#[cfg(test)]
mod sampling_instruct_tests {
    use super::*;
    use serde_json::json;

    /// Upstream: `done_times_test.zig:184` / `server.zig:242`'s instruct set
    /// stays under the request's own fields and only for thinking-off chats.
    #[test]
    fn instruct_sampling_defaults_apply_to_thinking_off_chats_that_sample() {
        let mut state = AppState::new(crate::Config::new("m".into()));
        state.config.default_sampling = Some(json!({"temperature": 0.2}));
        state.config.instruct_sampling =
            Some(json!({"temperature": 0.7, "top_p": 0.8, "top_k": 20}));
        let ids = [7u32, 8];
        let off = resolve_sampling_with(&state, &json!({}), &ids, true)
            .unwrap()
            .unwrap();
        assert_eq!(off.temperature, 0.7);
        assert_eq!(off.top_p, 0.8);
        assert_eq!(off.top_k, 20);
        // the request's own fields win over the set
        let own = resolve_sampling_with(&state, &json!({"temperature": 0.3, "top_p": 0.9}), &ids, true)
            .unwrap()
            .unwrap();
        assert_eq!(own.temperature, 0.3);
        assert_eq!(own.top_p, 0.9);
        // thinking on keeps the plain defaults
        let thinking = resolve_sampling_with(&state, &json!({}), &ids, false)
            .unwrap()
            .unwrap();
        assert_eq!(thinking.temperature, 0.2);
        // a request that turns sampling off stays greedy
        assert!(resolve_sampling_with(&state, &json!({"temperature": 0}), &ids, true)
            .unwrap()
            .is_none());
    }
}
