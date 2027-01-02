//! `/v1/completions`: the legacy completion surface — the same engine
//! path the chat route runs, the prompt as the model reads it and the
//! reply a `text_completion`.
//!
//! Port of the completions half of `zig/src/server/openai.zig` (`run` with
//! `is_chat = false`): the plan (openai.zig:119) through
//! `chat::prepare_completion`, the whole reply `wholeBody`'s else branch
//! (openai.zig:376-395), and the stream the `Run`'s own with
//! `chunk_body`'s completion shape and the usage a chunk of its own when
//! `stream_options.include_usage` asked.

use crate::state::AppState;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{KeepAlive, Sse};
use axum::response::sse::Event as SseEvent;
use axum::response::IntoResponse;
use axum::Json;
use serde_json::{json, Value};
use std::sync::Arc;

/// POST /v1/completions (openai.zig:218's run with `is_chat = false`).
pub async fn completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: axum::body::Bytes,
) -> axum::response::Response {
    // The gate every engine-using POST passes (upstream request_gate.zig); the
    // counts and admission reservation stay held until the reply ends.
    let key_digest = state.auth.key_digest(&headers);
    let gate = crate::request_gate::enter(
        &state,
        key_digest,
        crate::load_ledger::RouteGroup::Completions,
        crate::request_gate::RouteKind::TEXT,
    );
    if let Some(refusal) = gate.refusal.clone() {
        return crate::request_gate::refuse_response(refusal, false);
    }
    let gate_held = gate.held;
    if state.engine.is_none() || state.text.is_none() {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({
                "error": {"message": state.engineless_problem, "type": "engine_unavailable"}
            })),
        )
            .into_response();
    }
    // ``json.loads`` on the raw bytes, Python's own decoder and its error
    // messages (the chat route's read — openai.run's one path)
    let body: Value = match crate::json_parse::parse(&body) {
        Ok(v) => v,
        Err(message) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({
                    "error": {"message": message}
                })),
            )
                .into_response()
        }
    };
    // A restricted key without read scope cannot bind the execution witness
    // (upstream openai.zig:59 witnessDenial).
    let scopes = state
        .auth
        .match_identity_headers(&headers)
        .map(|(_, _, scopes)| scopes)
        .unwrap_or(crate::auth_scope::FULL);
    if let Some(why) = crate::auth_scope::witness_denial(scopes, &body) {
        return crate::request_gate::deny_response(why);
    }
    let id = crate::ids::make("cmpl-", 32);
    // The request's trace: reply-log line, journal start and quarantine.
    let key_label = state.auth.match_headers(&headers).unwrap_or_default();
    let (mut trace, quarantined) =
        crate::request_trace::begin_request(&state.config, &id, &body, false, &key_label);
    if quarantined {
        let (status, body) = trace.refuse(&id);
        trace.finish();
        return (
            StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_REQUEST),
            Json(body),
        )
            .into_response();
    }
    // The unified host plan (openai.zig:119): all plan-stage checks in
    // upstream order before the prepare/render stage.
    let plan = match crate::openai_plan::plan(&state, false, &body, None, false, Some(&id)) {
        Ok(plan) => plan,
        Err(refused) => {
            let code = StatusCode::from_u16(refused.status()).unwrap_or(StatusCode::BAD_REQUEST);
            let body = crate::errors::wrap_error(crate::errors::error_body(
                &refused, "prompt",
            ));
            trace.reply(code.as_u16(), &body);
            trace.finish();
            return (code, Json(body)).into_response();
        }
    };
    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let model = plan.named.clone();
    let stream = plan.stream;
    let separate_usage = plan.separate_usage;
    let owner = key_digest;
    // A raw completion's prompt list fans one engine request per prompt and
    // merges the replies (prompt_list.zig; openai.zig:235). `n` above 1 fans
    // the one prompt into n engine requests with derived seeds (choices.zig).
    let fanned: Option<(Vec<Value>, bool, crate::prompt_list::PromptSum)> =
        if !plan.prompts.is_empty() {
            Some((
                plan.prompts
                    .iter()
                    .map(|prompt| {
                        let mut child = body.clone();
                        if let Some(o) = child.as_object_mut() {
                            o.insert("prompt".into(), Value::String(prompt.clone()));
                        }
                        child
                    })
                    .collect(),
                false,
                crate::prompt_list::PromptSum::Each,
            ))
        } else if plan.choices > 1 {
            Some((
                choice_children(&state, &body, &plan),
                true,
                crate::prompt_list::PromptSum::Once,
            ))
        } else {
            None
        };
    if let Some((children, prompt_logprobs, sum)) = fanned {
        let cancellation = crate::cancel_ids::Registration::new(&[id.as_str()], owner);
        let cancel_entry = cancellation.entry();
        if stream {
            return serve_fan_stream(
                state.clone(),
                children,
                body.clone(),
                plan.separate_usage,
                prompt_logprobs,
                sum,
                key_digest,
                id,
                model,
                created,
                gate_held,
                cancellation,
                cancel_entry,
                trace,
                false,
                Vec::new(),
                crate::tool_stream::Policy::new(false),
            );
        }
        let (status, payload) = tokio::task::block_in_place(|| {
            run_fan_whole(
                &state,
                &children,
                &body,
                &id,
                &model,
                created,
                key_digest,
                cancel_entry,
                prompt_logprobs,
                sum,
                false,
                &[],
                &crate::tool_stream::Policy::new(false),
            )
        });
        drop(cancellation);
        let code = StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_REQUEST);
        trace.reply(code.as_u16(), &payload);
        trace.finish();
        return (code, Json(payload)).into_response();
    }
    // The completion's plan: the prompt as the model reads it, the same
    // shared tail the chat plan runs
    let prepared = match tokio::task::block_in_place(|| {
        crate::chat::prepare_completion_from_plan(&state, &body, &plan, key_digest, false)
    }) {
        Ok(p) => p,
        Err(refused) => {
            let mut refused = refused;
            if refused.kind == crate::errors::Kind::Other {
                refused.kind = crate::errors::Kind::Server;
            }
            let code = StatusCode::from_u16(crate::openai_prepare::fail_status(&refused))
                .unwrap_or(StatusCode::BAD_REQUEST);
            let body = crate::errors::wrap_error(crate::errors::error_body(
                &refused, "prompt",
            ));
            trace.reply(code.as_u16(), &body);
            trace.finish();
            return (code, Json(body))
                .into_response();
        }
    };
    let cancellation = crate::cancel_ids::Registration::new(&[id.as_str()], owner);
    let cancel_entry = cancellation.entry();
    if stream {
        // The stream (openai.zig:456's Run.stream): the bridge's
        // completion shape, the usage a chunk of its own when asked, the
        // context refusal inside the stream
        let start = match tokio::task::block_in_place(|| {
            crate::chat::submit_prepared_streaming_cancel(
                &state,
                prepared,
                Value::Null,
                Some(cancel_entry.clone()),
            )
        }) {
            Ok(start) => start,
            Err(refused) if refused.kind == crate::errors::Kind::ContextLength => {
                trace.open();
                let error = crate::errors::wrap_error(crate::errors::error_body(
                    &refused, "prompt",
                ));
                trace.event(Some(&error));
                trace.event(None);
                trace.finish();
                return context_refused_stream(refused);
            }
            Err(refused) => {
                let code = StatusCode::from_u16(refused.status()).unwrap_or(StatusCode::BAD_REQUEST);
                let body = crate::errors::wrap_error(crate::errors::error_body(
                    &refused, "prompt",
                ));
                trace.reply(code.as_u16(), &body);
                trace.finish();
                return (code, Json(body))
                    .into_response();
            }
        };
        let (chunk_tx, mut chunk_rx) = tokio::sync::mpsc::channel::<crate::chat::ChunkOut>(16);
        let text_arc = state.text.clone().expect("checked above");
        let chunk_id = id.clone();
        let chunk_model = model.clone();
        let tools = Vec::new();
        let policy = crate::tool_stream::Policy::new(false);
        let call_ids = Some(crate::chat::BridgeCallIds {
            calls: crate::ids::Calls::new(&state.tool_ids, body.clone()),
            choice: 0,
        });
        std::thread::spawn(move || {
            let _cancellation = cancellation;
            let _gate = gate_held;
            let _ = crate::chat::bridge(
                start,
                chunk_tx,
                chunk_id,
                chunk_model,
                created,
                text_arc,
                tools,
                policy,
                false,
                separate_usage,
                state,
                call_ids,
            );
        });
        let (sse_tx, sse_rx) =
            tokio::sync::mpsc::channel::<Result<SseEvent, std::convert::Infallible>>(16);
        std::thread::spawn(move || {
            trace.open();
            let request_id = format!("req-{}", crate::confidential_output::next_serial());
            while let Some(out) = chunk_rx.blocking_recv() {
                let done = matches!(out, crate::chat::ChunkOut::Done);
                let event = match out {
                    crate::chat::ChunkOut::Chunk(body) => {
                        let shown = crate::confidential_output::event(body, &request_id);
                        trace.event(Some(&shown));
                        SseEvent::default().data(crate::json_write::dumps(&shown))
                    }
                    crate::chat::ChunkOut::Done => {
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
        return Sse::new(tokio_stream::wrappers::ReceiverStream::new(sse_rx))
            .keep_alive(KeepAlive::default())
            .into_response();
    }
    // The whole reply (openai.zig:355's whole): the completion body from
    // the chat reply, its extras the same
    let kept_probs = prepared.kept_probs;
    let reply = tokio::task::block_in_place(|| {
        crate::chat::generate_prepared_cancel(&state, prepared, Some(cancel_entry))
    });
    if let Some(refused) = &reply.failed {
        let code = StatusCode::from_u16(refused.status()).unwrap_or(StatusCode::BAD_REQUEST);
        let body = crate::errors::wrap_error(crate::errors::error_body(
            refused, "prompt",
        ));
        trace.reply(code.as_u16(), &body);
        trace.finish();
        return (code, Json(body))
            .into_response();
    }
    // wholeBody's else branch (openai.zig:389-406): the choice carries the
    // reply's text, its legacy logprobs when asked, and vLLM's prompt_logprobs
    let whole = completion_body(&id, &model, created, &reply, kept_probs);
    trace.reply(StatusCode::OK.as_u16(), &whole);
    trace.finish();
    (StatusCode::OK, Json(whole)).into_response()
}


/// One completion reply body (`openai.wholeBody`'s completion branch,
/// openai.zig:389-406): the choice's text, legacy logprobs, prompt rows, the
/// usage and the response extras.
pub(crate) fn completion_body(
    id: &str,
    model: &str,
    created: u64,
    reply: &crate::chat::Reply,
    kept_probs: bool,
) -> Value {
    let mut from: usize = 0;
    let legacy_logprobs = reply
        .logprobs
        .as_ref()
        .map(|rows| crate::logprobs::legacy(rows, &mut from, kept_probs))
        .unwrap_or(Value::Null);
    let mut choice = json!({
        "index": 0,
        "text": reply.content,
        "finish_reason": reply.finish_reason,
        "logprobs": legacy_logprobs,
    });
    if let Some(p) = &reply.prompt_logprobs {
        choice["prompt_logprobs"] = p.clone();
    }
    let mut whole = json!({
        "id": id,
        "object": "text_completion",
        "created": created,
        "model": model,
        "choices": [choice],
        "usage": {
            "prompt_tokens": reply.prompt_tokens,
            "completion_tokens": reply.completion_tokens,
            "total_tokens": reply.prompt_tokens + reply.completion_tokens,
            "prompt_tokens_details": {"cached_tokens": reply.cached_tokens},
            "completion_tokens_details": {"reasoning_tokens": reply.reasoning_tokens},
        },
    });
    crate::chat::response_extras(
        &mut whole,
        reply.stop_sequence.as_deref(),
        &reply.runtime,
        &reply.speculative,
    );
    whole
}

/// A fanned child's refusal in `Run.unsent`'s shape: `other` promotes to a
/// server failure, `failStatus` picks the status, the body names "prompt".
fn child_refusal(mut refused: crate::errors::Refused, field: &str) -> (u16, Value) {
    if refused.kind == crate::errors::Kind::Other {
        refused.kind = crate::errors::Kind::Server;
    }
    let status = crate::openai_prepare::fail_status(&refused);
    let body = crate::errors::wrap_error(crate::errors::error_body(&refused, field));
    (status, body)
}

/// The whole-reply fan sink: the merged body or first refusal stored once.
struct WholeOut(Arc<std::sync::Mutex<Option<(u16, Value)>>>);

impl crate::prompt_list::Out for WholeOut {
    fn open(&mut self, _prompt_len: usize) -> Result<(), crate::prompt_list::Closed> {
        Ok(())
    }
    fn event(&mut self, _payload: Option<Value>) -> Result<(), crate::prompt_list::Closed> {
        Ok(())
    }
    fn reply(&mut self, status: u16, payload: Value) {
        if let Ok(mut slot) = self.0.lock() {
            *slot = Some((status, payload));
        }
    }
}

/// The choices' child bodies: choice `i`'s seed is `seedOf(base, i)`, with
/// one fresh random 63-bit seed drawn for the request when none was named and
/// `--prompt-seed` is off (choices.zig:25-32).
pub(crate) fn choice_children(
    state: &AppState,
    raw: &Value,
    plan: &crate::openai_plan::Plan,
) -> Vec<Value> {
    let named = plan
        .fields
        .get("seed")
        .filter(|v| !v.is_null())
        .map(|v| crate::chat::seed_bits(Some(v)));
    let base = match named {
        Some(seed) => Some(seed),
        None if !state.config.prompt_seed => {
            let mut bytes = [0u8; 8];
            if getrandom::fill(&mut bytes).is_ok() {
                Some(u64::from_le_bytes(bytes) & 0x7fff_ffff_ffff_ffff)
            } else {
                None
            }
        }
        None => None,
    };
    (0..plan.choices)
        .map(|i| {
            let mut child = raw.clone();
            if let Some(base) = base {
                let seed = crate::choices::seed_of(base, i);
                let keep_named = i == 0 && named.is_some();
                if !keep_named {
                    if let Some(o) = child.as_object_mut() {
                        o.insert("seed".into(), json!(seed));
                    }
                }
            }
            child
        })
        .collect()
}

/// `prompt_list.run`/`choices.run`'s whole branch (prompt_list.zig:137,
/// choices.zig:38): each child body is the route's own request on its own
/// thread (sequential under admission caps), merged whole.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_fan_whole(
    state: &Arc<AppState>,
    children: &[Value],
    raw_body: &Value,
    id: &str,
    model: &str,
    created: u64,
    key_digest: Option<[u8; 32]>,
    cancel: Arc<crate::cancel_ids::Entry>,
    prompt_logprobs: bool,
    sum: crate::prompt_list::PromptSum,
    is_chat: bool,
    tools: &[Value],
    policy: &crate::tool_stream::Policy,
) -> (u16, Value) {
    let store = Arc::new(std::sync::Mutex::new(None));
    let fan = crate::prompt_list::Fan::new(
        Box::new(WholeOut(store.clone())),
        children.len(),
    );
    let capped = state.config.admission.max_inflight > 0
        || state.config.admission.max_inflight_per_key > 0;
    let next = std::sync::atomic::AtomicUsize::new(0);
    let work = |i: usize| {
        if fan.stopped() {
            return;
        }
        let choice =
            crate::prompt_list::Choice::new(Arc::clone(&fan), u32::try_from(i).unwrap_or(0));
        let field = if is_chat { "messages" } else { "prompt" };
        let child_plan =
            match crate::openai_plan::plan(state, is_chat, &children[i], None, true, None) {
                Ok(plan) => plan,
                Err(refused) => {
                    let (status, body) = child_refusal(refused, field);
                    choice.reply(status, body);
                    return;
                }
            };
        let mut reply = if is_chat {
            match state.config.compact_at {
                // Each choice is its own Run: when the server compacts, every
                // choice goes through compact.run (openai.zig:364/510,
                // choices.zig:47). Upstream chat::prepare is compact-aware.
                Some(at) => crate::compact::run_planned_cancel(
                    state,
                    &children[i],
                    &child_plan,
                    at,
                    Some(cancel.clone()),
                    key_digest,
                ),
                None => {
                    let prepared = match crate::chat::prepare_from_plan(
                        state,
                        &children[i],
                        &child_plan,
                        key_digest,
                        true,
                    ) {
                        Ok(p) => p,
                        Err(refused) => {
                            let (status, body) = child_refusal(refused, field);
                            choice.reply(status, body);
                            return;
                        }
                    };
                    crate::chat::generate_prepared_cancel(state, prepared, Some(cancel.clone()))
                }
            }
        } else {
            let prepared = match crate::chat::prepare_completion_from_plan(
                state,
                &children[i],
                &child_plan,
                key_digest,
                true,
            ) {
                Ok(p) => p,
                Err(refused) => {
                    let (status, body) = child_refusal(refused, field);
                    choice.reply(status, body);
                    return;
                }
            };
            crate::chat::generate_prepared_cancel(state, prepared, Some(cancel.clone()))
        };
        if let Some(refused) = reply.failed.clone() {
            let (status, body) = child_refusal(refused, field);
            choice.reply(status, body);
            return;
        }
        let (body, calls) = if is_chat {
            let mut call_ids = crate::ids::Calls::new(&state.tool_ids, raw_body.clone());
            let choice_index = if matches!(sum, crate::prompt_list::PromptSum::Once) {
                u32::try_from(i).unwrap_or(0)
            } else {
                0
            };
            let calls = crate::chat::attach_calls_numbered(
                &mut reply,
                tools,
                policy,
                Some(&state.metrics),
                &mut call_ids,
                choice_index,
            );
            let body = crate::chat::whole_body(id, model, created, &reply, calls.as_deref());
            (body, calls)
        } else {
            (completion_body(id, model, created, &reply, false), None)
        };
        choice.reply(200, body);
        // choices.zig:49 `warm = i == 0`: only choice 0 prefills the next
        // turn (openai.zig:370 warmNext).
        if is_chat && i == 0 {
            let conversation = children[i]
                .get("messages")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let salt = crate::cache_salt::request_salt(
                &state.tool_ids,
                state.config.cache_salt_per_key,
                &children[i],
                key_digest,
            )
            .unwrap_or(0);
            crate::warm::reply(
                state,
                &conversation,
                tools,
                &crate::warm::message_of(&reply, calls.as_ref()),
                reply.thinking,
                reply.effort.as_deref(),
                salt,
            );
        }
    };
    if capped || children.len() <= 1 {
        for i in 0..children.len() {
            work(i);
        }
    } else {
        let workers = crate::prompt_list::WORKERS.min(children.len());
        std::thread::scope(|scope| {
            for _ in 0..workers {
                let next = &next;
                let work = &work;
                let fan = Arc::clone(&fan);
                scope.spawn(move || loop {
                    if fan.stopped() {
                        return;
                    }
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if i >= children.len() {
                        return;
                    }
                    work(i);
                });
            }
        });
    }
    fan.whole(prompt_logprobs, sum);
    let out = store.lock().ok().and_then(|s| s.clone());
    out.unwrap_or_else(|| {
        (
            500,
            crate::errors::wrap_error(json!({"message": "the reply failed"})),
        )
    })
}

/// The streamed fan's route sink: transforms each event to the route's SSE
/// payload, records it on the trace and sends it on the channel.
struct SseOut {
    tx: tokio::sync::mpsc::Sender<Result<SseEvent, std::convert::Infallible>>,
    trace: Arc<std::sync::Mutex<crate::request_trace::Trace>>,
    request_id: String,
}

impl crate::prompt_list::Out for SseOut {
    fn open(&mut self, _prompt_len: usize) -> Result<(), crate::prompt_list::Closed> {
        if let Ok(mut trace) = self.trace.lock() {
            trace.open();
        }
        Ok(())
    }
    fn event(&mut self, payload: Option<Value>) -> Result<(), crate::prompt_list::Closed> {
        let event = match payload {
            Some(body) => {
                let shown = crate::confidential_output::event(body, &self.request_id);
                if let Ok(mut trace) = self.trace.lock() {
                    trace.event(Some(&shown));
                }
                SseEvent::default().data(crate::json_write::dumps(&shown))
            }
            None => {
                if let Ok(mut trace) = self.trace.lock() {
                    trace.event(None);
                }
                SseEvent::default().data("[DONE]")
            }
        };
        self.tx
            .blocking_send(Ok(event))
            .map_err(|_| crate::prompt_list::Closed)
    }
    fn reply(&mut self, status: u16, payload: Value) {
        if let Ok(mut trace) = self.trace.lock() {
            trace.reply(status, &payload);
        }
    }
    /// Per-choice keepalive (prompt_list.zig:130 Choice.keepalive): one SSE
    /// comment, recorded on the trace. The fan lock serializes it with events.
    fn keepalive(&mut self) -> Result<(), crate::prompt_list::Closed> {
        if let Ok(mut trace) = self.trace.lock() {
            trace.keepalive();
        }
        self.tx
            .blocking_send(Ok(SseEvent::default().comment("keepalive")))
            .map_err(|_| crate::prompt_list::Closed)
    }
}

/// `prompt_list.run`/`choices.run`'s stream branch (prompt_list.zig:137,
/// choices.zig:38): one head, each child's chunks indexed, held finishes in
/// index order, one usage chunk and one `[DONE]`.
#[allow(clippy::too_many_arguments)]
fn serve_fan_stream(
    state: Arc<AppState>,
    children: Vec<Value>,
    raw_body: Value,
    separate_usage: bool,
    prompt_logprobs: bool,
    sum: crate::prompt_list::PromptSum,
    key_digest: Option<[u8; 32]>,
    id: String,
    model: String,
    created: u64,
    gate_held: crate::request_gate::Held,
    cancellation: crate::cancel_ids::Registration,
    cancel_entry: Arc<crate::cancel_ids::Entry>,
    mut trace: crate::request_trace::Trace,
    is_chat: bool,
    tools: Vec<Value>,
    policy: crate::tool_stream::Policy,
) -> axum::response::Response {
    let field = if is_chat { "messages" } else { "prompt" };
    // Each choice prepares and submits on a bounded pool of `WORKERS`
    // (sequential under admission caps), in child order, stopping new
    // choices after a refusal (choices.zig:38, prompt_list.zig:142).
    let capped = state.config.admission.max_inflight > 0
        || state.config.admission.max_inflight_per_key > 0;
    let results: Vec<Option<Result<crate::chat::StreamStart, crate::errors::Refused>>> = {
        let slots: Vec<std::sync::Mutex<Option<Result<crate::chat::StreamStart, crate::errors::Refused>>>> =
            (0..children.len()).map(|_| std::sync::Mutex::new(None)).collect();
        let failed = std::sync::atomic::AtomicBool::new(false);
        let next = std::sync::atomic::AtomicUsize::new(0);
        let children_ref: &[Value] = &children;
        let work = |i: usize| {
            let child = &children_ref[i];
            let prepared = (|| {
                let plan =
                    crate::openai_plan::plan(&state, is_chat, child, None, true, None)?;
                if is_chat {
                    match state.config.compact_at {
                        Some(at) => crate::compact::prepare_compact_from_plan(
                            &state,
                            child,
                            &plan,
                            at,
                            key_digest,
                        )
                        .map(|(p, stamp)| (p, stamp.object())),
                        None => crate::chat::prepare_from_plan(
                            &state, child, &plan, key_digest, true,
                        )
                        .map(|p| (p, Value::Null)),
                    }
                } else {
                    crate::chat::prepare_completion_from_plan(
                        &state, child, &plan, key_digest, true,
                    )
                    .map(|p| (p, Value::Null))
                }
            })();
            let result = match prepared {
                Ok((prepared, compaction)) => {
                    crate::chat::submit_prepared_streaming_cancel(
                        &state,
                        prepared,
                        compaction,
                        Some(Arc::clone(&cancel_entry)),
                    )
                }
                Err(refused) => Err(refused),
            };
            if result.is_err() {
                failed.store(true, std::sync::atomic::Ordering::SeqCst);
            }
            *slots[i].lock().unwrap() = Some(result);
        };
        let run_workers = |workers: usize| {
            if workers <= 1 {
                for i in 0..children_ref.len() {
                    if failed.load(std::sync::atomic::Ordering::SeqCst) {
                        break;
                    }
                    work(i);
                }
            } else {
                std::thread::scope(|scope| {
                    for _ in 0..workers {
                        let next = &next;
                        let failed = &failed;
                        let work = &work;
                        scope.spawn(move || loop {
                            if failed.load(std::sync::atomic::Ordering::SeqCst) {
                                return;
                            }
                            let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if i >= children_ref.len() {
                                return;
                            }
                            work(i);
                        });
                    }
                });
            }
        };
        let workers = if capped || children_ref.len() <= 1 {
            1
        } else {
            crate::prompt_list::WORKERS.min(children_ref.len())
        };
        run_workers(workers);
        slots
            .into_iter()
            .map(|slot| slot.into_inner().unwrap())
            .collect()
    };
    let mut starts = Vec::new();
    let mut first_refusal = None;
    for result in results.into_iter().flatten() {
        match result {
            Ok(start) => {
                if first_refusal.is_none() {
                    starts.push(start);
                }
            }
            Err(refused) => {
                if first_refusal.is_none() {
                    first_refusal = Some(refused);
                }
            }
        }
    }
    if let Some(refused) = first_refusal {
        if refused.kind == crate::errors::Kind::ContextLength {
            let body = crate::errors::wrap_error(crate::errors::error_body(&refused, field));
            trace.open();
            trace.event(Some(&body));
            trace.event(None);
            trace.finish();
            return context_refused_stream(refused);
        }
        let (status, body) = child_refusal(refused, field);
        let code = StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_REQUEST);
        trace.reply(code.as_u16(), &body);
        trace.finish();
        return (code, Json(body)).into_response();
    }
    // Choice 0's warm-prefill inputs (choices.zig:49 warm = i == 0).
    let warm_zero = if is_chat && !children.is_empty() {
        let conversation = children[0]
            .get("messages")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let salt = crate::cache_salt::request_salt(
            &state.tool_ids,
            state.config.cache_salt_per_key,
            &children[0],
            key_digest,
        )
        .unwrap_or(0);
        Some((conversation, salt))
    } else {
        None
    };
    let _ = prompt_logprobs;
    let (sse_tx, sse_rx) =
        tokio::sync::mpsc::channel::<Result<SseEvent, std::convert::Infallible>>(16);
    let text = state.text.clone().expect("checked before the plan");
    let trace_shared = Arc::new(std::sync::Mutex::new(trace));
    let trace_out = Arc::clone(&trace_shared);
    std::thread::spawn(move || {
        let _cancellation = cancellation;
        let _gate = gate_held;
        let out = SseOut {
            tx: sse_tx,
            trace: trace_out,
            request_id: format!("req-{}", crate::confidential_output::next_serial()),
        };
        let fan = crate::prompt_list::Fan::new(Box::new(out), starts.len());
        for (i, start) in starts.iter().enumerate() {
            let choice =
                crate::prompt_list::Choice::new(Arc::clone(&fan), u32::try_from(i).unwrap_or(0));
            if choice.open(start.prompt_len).is_err() {
                break;
            }
        }
        let mut receivers = Vec::new();
        let mut bridges = Vec::new();
        for (i, start) in starts.into_iter().enumerate() {
            let (chunk_tx, chunk_rx) = tokio::sync::mpsc::channel::<crate::chat::ChunkOut>(16);
            receivers.push((i, chunk_rx));
            bridges.push((start, chunk_tx));
        }
        let state_for_bridge = Arc::clone(&state);
        let id_for_bridge = id.clone();
        let model_for_bridge = model.clone();
        let fan_for_workers = Arc::clone(&fan);
        let chunks_vec = Arc::new(std::sync::Mutex::new(receivers));
        let keepalive_every = (state.config.sse_keepalive_s > 0.0)
            .then(|| std::time::Duration::from_secs_f64(state.config.sse_keepalive_s));
        std::thread::scope(|scope| {
            for (i, (start, tx)) in bridges.into_iter().enumerate() {
                let state_b = Arc::clone(&state_for_bridge);
                let id_b = id_for_bridge.clone();
                let model_b = model_for_bridge.clone();
                let text_b = Arc::clone(&text);
                let tools_b = tools.clone();
                let policy_b = policy.clone();
                let warm_b = if i == 0 {
                    warm_zero.clone().map(|(conversation, salt)| crate::chat::BridgeWarm {
                        conversation,
                        tools: tools.clone(),
                        salt,
                    })
                } else {
                    None
                };
                let call_ids_b = if is_chat {
                    Some(crate::chat::BridgeCallIds {
                        calls: crate::ids::Calls::new(&state_for_bridge.tool_ids, raw_body.clone()),
                        choice: if matches!(sum, crate::prompt_list::PromptSum::Once) {
                            u32::try_from(i).unwrap_or(0)
                        } else {
                            0
                        },
                    })
                } else {
                    None
                };
                scope.spawn(move || {
                    let _ = crate::chat::bridge_with_warm(
                        start,
                        tx,
                        id_b,
                        model_b,
                        created,
                        text_b,
                        tools_b,
                        policy_b,
                        is_chat,
                        separate_usage,
                        warm_b,
                        state_b,
                        call_ids_b,
                    );
                });
                let fan_i = Arc::clone(&fan_for_workers);
                let rx = chunks_vec
                    .lock()
                    .ok()
                    .and_then(|list| list.iter().position(|(idx, _)| *idx == i))
                    .and_then(|pos| {
                        chunks_vec
                            .lock()
                            .ok()
                            .map(|mut list| list.remove(pos).1)
                    });
                if let Some(mut rx) = rx {
                    scope.spawn(move || {
                        let choice = crate::prompt_list::Choice::new(
                            fan_i,
                            u32::try_from(i).unwrap_or(0),
                        );
                        // Per-choice keepalive (prompt_list.zig:130): when
                        // this choice is silent past the interval and the head
                        // is open, Choice.keepalive sends through the fan lock.
                        let mut last = std::time::Instant::now();
                        loop {
                            match rx.try_recv() {
                                Ok(crate::chat::ChunkOut::Chunk(v)) => {
                                    last = std::time::Instant::now();
                                    if choice.event(Some(v)).is_err() {
                                        break;
                                    }
                                }
                                Ok(crate::chat::ChunkOut::Done) => break,
                                Err(tokio::sync::mpsc::error::TryRecvError::Empty) => {
                                    if let Some(every) = keepalive_every {
                                        if last.elapsed() >= every {
                                            if choice.keepalive().is_err() {
                                                break;
                                            }
                                            last = std::time::Instant::now();
                                        }
                                    }
                                    std::thread::sleep(std::time::Duration::from_millis(2));
                                }
                                Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => break,
                            }
                        }
                    });
                }
            }
        });
        fan.streamed(separate_usage, sum);
        if let Ok(mut t) = trace_shared.lock() {
            t.finish();
        }
    });
    Sse::new(tokio_stream::wrappers::ReceiverStream::new(sse_rx))
        .keep_alive(KeepAlive::default())
        .into_response()
}

/// The context refusal inside the stream (openai.zig:345's
/// streamedContext through the is_chat=false half): for a completion the
/// role chunk never opens (openai.zig:349's `is_chat` check) — the error
/// body, [DONE].
fn context_refused_stream(refused: crate::errors::Refused) -> axum::response::Response {
    let (sse_tx, sse_rx) =
        tokio::sync::mpsc::channel::<Result<SseEvent, std::convert::Infallible>>(8);
    std::thread::spawn(move || {
        let error =
            crate::errors::wrap_error(crate::errors::error_body(&refused, "prompt"));
        let _ = sse_tx.blocking_send(Ok(SseEvent::default().data(crate::json_write::dumps(
            &error,
        ))));
        let _ = sse_tx.blocking_send(Ok(SseEvent::default().data("[DONE]")));
    });
    Sse::new(tokio_stream::wrappers::ReceiverStream::new(sse_rx))
        .keep_alive(KeepAlive::default())
        .into_response()
}

/// The chat route's entry to the same streamed fan (its tools/policy gate
/// the parsed calls; the route already holds the gate/cancel/trace).
#[allow(clippy::too_many_arguments)]
pub(crate) fn serve_fan_stream_pub(
    state: Arc<AppState>,
    children: Vec<Value>,
    raw_body: Value,
    separate_usage: bool,
    is_chat: bool,
    sum: crate::prompt_list::PromptSum,
    key_digest: Option<[u8; 32]>,
    id: String,
    model: String,
    created: u64,
    gate_held: crate::request_gate::Held,
    cancellation: crate::cancel_ids::Registration,
    cancel_entry: Arc<crate::cancel_ids::Entry>,
    trace: crate::request_trace::Trace,
    tools: Vec<Value>,
    policy: crate::tool_stream::Policy,
) -> axum::response::Response {
    serve_fan_stream(
        state,
        children,
        raw_body,
        separate_usage,
        true,
        sum,
        key_digest,
        id,
        model,
        created,
        gate_held,
        cancellation,
        cancel_entry,
        trace,
        is_chat,
        tools,
        policy,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::Request as HttpRequest;
    use std::sync::{Arc, Mutex};
    use tensorfold_engine::engine::{EventSink, Info, Status, SubmitError};
    use tensorfold_engine::event::{Event, Finished, Reason, Stats};
    use tensorfold_engine::{Engine, Id, Request as EngineRequest};
    use tower::ServiceExt;

    /// The byte-text fixture tokenizer: every input byte one token.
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
            .unwrap();
        let mut inner = tokenizers::Tokenizer::new(bpe);
        inner.with_pre_tokenizer(Some(tokenizers::pre_tokenizers::byte_level::ByteLevel::new(
            false, false, false,
        )));
        inner.with_decoder(Some(tokenizers::pre_tokenizers::byte_level::ByteLevel::new(
            false, false, true,
        )));
        tensorfold_core::Tokenizer::for_tests(inner)
    }

    fn fixture_template(tag: &str) -> tensorfold_core::ChatTemplate {
        let dir = std::env::temp_dir().join(format!(
            "tf-completions-fixture-{}-{}",
            tag,
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("chat_template.jinja"),
            "{% for m in messages %}{{ m['content'] }}{% endfor %}",
        )
        .unwrap();
        tensorfold_core::ChatTemplate::open(&dir).unwrap()
    }

    /// Answers `reply` in two rounds; token i at -(i + 1) / 4, best itself
    /// then 'z'; even prompt rows rank their token 1. Upstream:
    /// `logprobs_test.zig:73  const Script`.
    struct Script {
        reply: Vec<u32>,
        asked: Mutex<Option<u8>>,
        max_tokens: Mutex<u32>,
        prompt_rows: bool,
        logprobs: bool,
        submits: Mutex<usize>,
    }

    impl Script {
        fn new(reply: &[u32], prompt_rows: bool, logprobs: bool) -> Arc<Script> {
            Arc::new(Script {
                reply: reply.to_vec(),
                asked: Mutex::new(None),
                max_tokens: Mutex::new(0),
                prompt_rows,
                logprobs,
                submits: Mutex::new(0),
            })
        }
    }

    impl Engine for Script {
        fn info(&self) -> Info {
            Info {
                context_window: 64,
                logprobs: self.logprobs,
                prompt_logprobs: self.prompt_rows,
                ..Info::default()
            }
        }
        fn submit(
            &self,
            id: Id,
            request: Box<EngineRequest<'static>>,
            mut sink: Box<dyn EventSink + Send>,
        ) -> Result<(), SubmitError> {
            *self.submits.lock().unwrap() += 1;
            *self.asked.lock().unwrap() = request.logprobs;
            *self.max_tokens.lock().unwrap() = request.max_tokens;
            let mut rows: Vec<tensorfold_engine::LogprobRow> =
                Vec::with_capacity(self.reply.len());
            for (i, &t) in self.reply.iter().enumerate() {
                let lp = -((i + 1) as f32) / 4.0;
                let count = request.logprobs.unwrap_or(0);
                let mut row = tensorfold_engine::logprob::LogprobRow {
                    token: t,
                    logprob: lp,
                    count,
                    ..tensorfold_engine::logprob::LogprobRow::default()
                };
                for k in 0..usize::from(count) {
                    row.ids[k] = if k == 0 { t } else { b'z' as u32 };
                    row.logprobs[k] = lp - k as f32;
                }
                rows.push(row);
            }
            sink.event(id, Event::Prefilled(0));
            if let Some(k) = request.prompt_logprobs {
                let mut prompt_rows = Vec::new();
                for (i, &t) in request.prompt[1..].iter().enumerate() {
                    let i = i + 1;
                    let top = i % 2 == 0;
                    let lp = -(i as f32) / 8.0;
                    let mut row = tensorfold_engine::logprob::LogprobRow {
                        token: t,
                        logprob: lp,
                        count: k,
                        rank: if top { 1 } else { 2 },
                        ..tensorfold_engine::logprob::LogprobRow::default()
                    };
                    for j in 0..usize::from(k) {
                        row.ids[j] = if j > 0 {
                            (b'A' as u32) + j as u32
                        } else if top {
                            t
                        } else {
                            b'z' as u32
                        };
                        row.logprobs[j] = if j == 0 && top { lp } else { -(j as f32) / 16.0 };
                    }
                    prompt_rows.push(row);
                }
                sink.event(id, Event::PromptLogprobs(&prompt_rows));
            }
            let half = self.reply.len() / 2;
            for (a, b) in [(0, half), (half, self.reply.len())] {
                if request.logprobs.is_some() {
                    sink.event(id, Event::Logprobs(&rows[a..b]));
                }
                sink.event(id, Event::Tokens(&self.reply[a..b]));
            }
            let ended = self
                .reply
                .last()
                .is_some_and(|&t| t == 301);
            sink.event(
                id,
                Event::Finished(Finished {
                    reason: if ended { Reason::Stop } else { Reason::Length },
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

    fn state_with(engine: Arc<Script>, tag: &str) -> Arc<AppState> {
        let tokenizer = byte_tokenizer();
        let template = fixture_template(tag);
        let text = Arc::new(crate::Text::read(tokenizer, template, vec![301]));
        let mut config = crate::Config::new("test-model".into());
        config.enable_thinking = false;
        config.use_drafts = false;
        Arc::new(AppState::new(config).with_engine(engine, text))
    }

    async fn post(state: Arc<AppState>, uri: &str, body: &str) -> (u16, Value) {
        let app = crate::routes::router(state);
        let response = app
            .oneshot(
                HttpRequest::builder()
                    .method("POST")
                    .uri(uri)
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))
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

    /// Upstream: `completion_echo_test.zig:40  test "completions echo: the prompt's tokens and rows come first, then the reply's entries as without echo"`.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn completions_echo_the_prompts_tokens_and_rows_come_first_then_the_replys_entries_as_without_echo() {
        let reply = vec![b'H' as u32, b'i' as u32];
        let head = r#"{"model":"test-model","prompt":"abc","max_tokens":2,"logprobs":1"#;
        let engine = Script::new(&reply, true, true);
        let (status, plain) = post(
            state_with(engine, "echo-plain"),
            "/v1/completions",
            &format!("{head}}}"),
        )
        .await;
        assert_eq!(status, 200, "{plain}");
        let engine = Script::new(&reply, true, true);
        let (status, echoed_reply) = post(
            state_with(engine, "echo-echoed"),
            "/v1/completions",
            &format!("{head},{}", r#""echo":true}"#),
        )
        .await;
        assert_eq!(status, 200, "{echoed_reply}");
        let plain_c = &plain["choices"][0];
        let echoed = &echoed_reply["choices"][0];
        assert_eq!(plain_c["text"], "Hi");
        assert_eq!(echoed["text"], "abcHi");
        assert_eq!(
            echoed["logprobs"]["tokens"],
            serde_json::json!(["a", "b", "c", "H", "i"])
        );
        assert_eq!(
            echoed["logprobs"]["token_logprobs"],
            serde_json::json!([null, -0.125, -0.25, -0.25, -0.5])
        );
        assert_eq!(
            echoed["logprobs"]["top_logprobs"],
            serde_json::json!([null, {"z": -0.0}, {"c": -0.25}, {"H": -0.25}, {"i": -0.5}])
        );
        assert_eq!(
            echoed["logprobs"]["text_offset"],
            serde_json::json!([0, 1, 2, 3, 4])
        );
        for key in ["tokens", "token_logprobs", "top_logprobs"] {
            let want = plain_c["logprobs"][key].as_array().unwrap();
            let got = echoed["logprobs"][key].as_array().unwrap();
            assert_eq!(&got[3..], want.as_slice(), "{key}");
        }
        assert_eq!(plain_c["logprobs"]["text_offset"], serde_json::json!([0, 1]));
        assert!(echoed_reply["choices"][0].get("prompt_logprobs").is_none());
        assert_eq!(
            echoed_reply["usage"],
            serde_json::json!({
                "prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5,
                "prompt_tokens_details": {"cached_tokens": 0},
                "completion_tokens_details": {"reasoning_tokens": 0},
            })
        );
        // token ids echo their text; logprobs 0 gives each row no alternatives
        let engine = Script::new(&reply, true, true);
        let (status, ids) = post(
            state_with(engine, "echo-ids"),
            "/v1/completions",
            r#"{"model":"test-model","prompt":[97,98,99],"max_tokens":2,"logprobs":0,"echo":true}"#,
        )
        .await;
        assert_eq!(status, 200, "{ids}");
        assert_eq!(ids["choices"][0]["text"], "abcHi");
        assert_eq!(
            ids["choices"][0]["logprobs"]["top_logprobs"],
            serde_json::json!([null, {}, {}, {}, {}])
        );
        // without logprobs, echo is the prompt's text alone
        let engine = Script::new(&reply, true, true);
        let (status, bare) = post(
            state_with(engine, "echo-bare"),
            "/v1/completions",
            r#"{"model":"test-model","prompt":"abc","max_tokens":2,"echo":true}"#,
        )
        .await;
        assert_eq!(status, 200, "{bare}");
        assert_eq!(bare["choices"][0]["text"], "abcHi");
        assert!(bare["choices"][0]["logprobs"].is_null());
    }

    /// Upstream: `completion_echo_test.zig:90  test "completions echo: max_tokens 0 returns the prompt alone, and without echo keeps meaning the default length"`.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn completions_echo_max_tokens_0_returns_the_prompt_alone_and_without_echo_keeps_the_default_length() {
        let reply = vec![b'H' as u32, b'i' as u32];
        for limit in [
            r#""max_tokens":0"#,
            r#""max_completion_tokens":0"#,
            r#""max_tokens":0,"max_completion_tokens":null"#,
        ] {
            let engine = Script::new(&reply, true, true);
            let body = format!(
                r#"{{"model":"test-model","prompt":"abc","logprobs":2,"echo":true,{limit}}}"#
            );
            let (status, got) = post(state_with(engine, "echo-zero"), "/v1/completions", &body).await;
            assert_eq!(status, 200, "{got}");
            let c = &got["choices"][0];
            assert_eq!(c["text"], "abc");
            assert_eq!(c["finish_reason"], "length");
            assert_eq!(
                c["logprobs"]["tokens"],
                serde_json::json!(["a", "b", "c"])
            );
            assert_eq!(
                c["logprobs"]["token_logprobs"],
                serde_json::json!([null, -0.125, -0.25])
            );
            assert_eq!(c["logprobs"]["text_offset"], serde_json::json!([0, 1, 2]));
            assert_eq!(got["usage"]["completion_tokens"], 0);
        }
        let engine = Script::new(&reply, true, true);
        let (status, bare) = post(
            state_with(engine, "echo-zero-bare"),
            "/v1/completions",
            r#"{"model":"test-model","prompt":"abc","max_tokens":0,"echo":true}"#,
        )
        .await;
        assert_eq!(status, 200, "{bare}");
        assert_eq!(bare["choices"][0]["text"], "abc");
        assert!(bare["choices"][0]["logprobs"].is_null());
        // the engine is asked for one token, not the server's default length
        let engine = Script::new(&reply, true, true);
        let (status, _) = post(
            Arc::clone(&state_with(Arc::clone(&engine), "echo-ask")),
            "/v1/completions",
            r#"{"model":"test-model","prompt":"abc","max_tokens":0,"logprobs":1,"echo":true}"#,
        )
        .await;
        assert_eq!(status, 200);
        assert_eq!(*engine.max_tokens.lock().unwrap(), 1);
        let engine = Script::new(&reply, true, true);
        let (status, plain) = post(
            state_with(engine, "echo-zero-plain"),
            "/v1/completions",
            r#"{"model":"test-model","prompt":"abc","max_tokens":0}"#,
        )
        .await;
        assert_eq!(status, 200, "{plain}");
        assert_eq!(plain["choices"][0]["text"], "Hi");
    }

    /// Upstream: `completion_echo_test.zig:116  test "completions echo: echo false, null or absent leaves the reply as it was"`.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn completions_echo_false_null_or_absent_leaves_the_reply_as_it_was() {
        let reply = vec![b'H' as u32, b'i' as u32];
        let head = r#"{"model":"test-model","prompt":"abc","max_tokens":2,"logprobs":2"#;
        let engine = Script::new(&reply, true, true);
        let (status, want) = post(
            state_with(engine, "echo-want"),
            "/v1/completions",
            &format!("{head}}}"),
        )
        .await;
        assert_eq!(status, 200, "{want}");
        for tail in [r#","echo":false}"#, r#","echo":null}"#] {
            let engine = Script::new(&reply, true, true);
            let (status, got) = post(
                state_with(engine, "echo-same"),
                "/v1/completions",
                &format!("{head}{tail}"),
            )
            .await;
            assert_eq!(status, 200, "{got}");
            assert_eq!(got["choices"], want["choices"]);
            assert_eq!(got["usage"], want["usage"]);
        }
    }

    /// Upstream: `completion_echo_test.zig:133  test "completions echo: beside prompt_logprobs each form keeps its own count of alternatives"`.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn completions_echo_beside_prompt_logprobs_each_form_keeps_its_own_count_of_alternatives() {
        let reply = vec![b'H' as u32, b'i' as u32];
        let engine = Script::new(&reply, true, true);
        let (status, wide) = post(
            state_with(engine, "echo-wide"),
            "/v1/completions",
            r#"{"model":"test-model","prompt":"abc","max_tokens":2,"logprobs":2,"prompt_logprobs":1,"echo":true}"#,
        )
        .await;
        assert_eq!(status, 200, "{wide}");
        assert_eq!(
            wide["choices"][0]["prompt_logprobs"],
            serde_json::json!([
                null,
                {"98": {"logprob": -0.125, "rank": 2, "decoded_token": "b"},
                 "122": {"logprob": -0.0, "rank": 1, "decoded_token": "z"}},
                {"99": {"logprob": -0.25, "rank": 1, "decoded_token": "c"}},
            ])
        );
        assert_eq!(
            wide["choices"][0]["logprobs"]["top_logprobs"][1],
            serde_json::json!({"z": -0.0, "B": -0.0625})
        );
        let engine = Script::new(&reply, true, true);
        let (status, narrow) = post(
            state_with(engine, "echo-narrow"),
            "/v1/completions",
            r#"{"model":"test-model","prompt":"abc","max_tokens":2,"logprobs":1,"prompt_logprobs":2,"echo":true}"#,
        )
        .await;
        assert_eq!(status, 200, "{narrow}");
        assert_eq!(
            narrow["choices"][0]["logprobs"]["top_logprobs"][1],
            serde_json::json!({"z": -0.0})
        );
        assert_eq!(
            narrow["choices"][0]["prompt_logprobs"][1]
                .as_object()
                .unwrap()
                .len(),
            3
        );
        assert_eq!(
            narrow["choices"][0]["prompt_logprobs"][2]
                .as_object()
                .unwrap()
                .len(),
            2
        );
    }

    /// Upstream: `completion_echo_test.zig:143  test "completions echo: kept sets cover only reply tokens and the wider engine row stays hidden"`.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn completion_echo_kept_sets_cover_only_reply_tokens_and_the_wider_engine_row_stays_hidden() {
        let reply = vec![b'H' as u32, b'i' as u32];
        let engine = Script::new(&reply, true, true);
        let (status, got) = post(
            state_with(Arc::clone(&engine), "echo-kept"),
            "/v1/completions",
            r#"{"model":"test-model","prompt":"abc","max_tokens":2,"logprobs":2,"temperature":0,"echo":true,"kept_probs":true}"#,
        )
        .await;
        assert_eq!(status, 200, "{got}");
        assert_eq!(*engine.asked.lock().unwrap(), Some(20));
        let choice = &got["choices"][0];
        assert_eq!(choice["text"], "abcHi");
        let lp = &choice["logprobs"];
        let kept = lp["kept_probs"].as_array().unwrap();
        let tops = lp["top_logprobs"].as_array().unwrap();
        assert_eq!(kept.len(), 5);
        assert_eq!(tops.len(), 5);
        for i in 0..3 {
            assert!(kept[i].is_null(), "prompt position {i}: {kept:?}");
            if i > 0 {
                assert_eq!(tops[i].as_object().unwrap().len(), 2);
            }
        }
        for (set, token) in kept[3..].iter().zip(["H", "i"]) {
            let arr = set.as_array().unwrap();
            assert_eq!(arr.len(), 1);
            assert_eq!(arr[0]["token"], token);
            assert_eq!(arr[0]["prob"], 1.0);
        }
        for row in &tops[3..] {
            assert_eq!(row.as_object().unwrap().len(), 2);
        }
    }

    /// Port-added: kept_probs validation precedes submission on the route.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn kept_probs_refusals_happen_before_submission() {
        let reply = vec![b'H' as u32];
        let engine = Script::new(&reply, true, true);
        let (status, got) = post(
            state_with(Arc::clone(&engine), "kept-refuse"),
            "/v1/completions",
            r#"{"model":"test-model","prompt":"abc","max_tokens":2,"kept_probs":true}"#,
        )
        .await;
        assert_eq!(status, 400, "{got}");
        assert!(got["error"]["message"]
            .as_str()
            .unwrap_or("")
            .contains("kept_probs requires logprobs"));
        assert_eq!(*engine.submits.lock().unwrap(), 0);
        let (status, got) = post(
            state_with(Arc::clone(&engine), "kept-topk"),
            "/v1/completions",
            r#"{"model":"test-model","prompt":"abc","max_tokens":2,"logprobs":1,"kept_probs":true,"temperature":0.7,"top_k":25}"#,
        )
        .await;
        assert_eq!(status, 400, "{got}");
        assert!(got["error"]["message"]
            .as_str()
            .unwrap_or("")
            .contains("top_k from 1 to 20"));
        assert_eq!(*engine.submits.lock().unwrap(), 0);
    }

    /// Upstream: `completion_echo_test.zig:186  test "completions echo: refused by name before anything is submitted, while chat routes still ignore the field"`.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn completions_echo_refused_by_name_before_anything_is_submitted_while_chat_ignores_it() {
        let reply = vec![b'H' as u32, b'i' as u32];
        let cases = [
            (r#"{"prompt":"abc","echo":true,"stream":true}"#, "echo is supported on /v1/completions without streaming only", true),
            (r#"{"prompt":"abc","echo":"yes"}"#, "echo must be a boolean or null", true),
            (r#"{"prompt":"abc","echo":1}"#, "echo must be a boolean or null", true),
            (r#"{"messages":[{"role":"user","content":"x"}],"echo":true}"#, "echo is supported with a prompt, not messages", true),
            (r#"{"model":"test-model","prompt":"abc","messages":[],"echo":true}"#, "echo is supported with a prompt, not messages", true),
            (r#"{"prompt":"abc","echo":true}"#, "echo is not supported by this model or backend", false),
            (r#"{"prompt":"abc","echo":true,"max_tokens":0,"logprobs":1}"#, "echo is not supported by this model or backend", false),
        ];
        for (body, message, rows) in cases {
            let engine = Script::new(&reply, rows, true);
            let (status, got) = post(
                state_with(Arc::clone(&engine), "echo-refuse"),
                "/v1/completions",
                body,
            )
            .await;
            assert_eq!(status, 400, "{body}: {got}");
            assert!(
                got["error"]["message"]
                    .as_str()
                    .unwrap_or("")
                    .contains(message),
                "{body}: {got}"
            );
            assert_eq!(*engine.submits.lock().unwrap(), 0, "{body}");
        }
        let engine = Script::new(&reply, false, true);
        let (status, got) = post(
            state_with(engine, "echo-chat"),
            "/v1/chat/completions",
            r#"{"messages":[{"role":"user","content":"x"}],"max_tokens":2,"echo":true}"#,
        )
        .await;
        assert_eq!(status, 200, "{got}");
        assert!(got["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or("")
            .contains("Hi"));
    }
}
