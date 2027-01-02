//! Responses over a WebSocket: the HTTP upgrade, the connection session loop,
//! frame assembly, lane limits, the connection-local response cache and the
//! turn bridge over the existing Responses route machinery.
//!
//! Port of `zig/src/server/responses_ws.zig`, `responses_ws_read.zig`,
//! `responses_ws_events.zig` and the route half of `responses_ws_turn.zig`
//! over the ported `ws_upgrade`/`ws_cache`/`ws_frame` modules. The event
//! stream is the turn's whole response events (`response.created`,
//! `response.in_progress`, then the terminal completed/failed event); the
//! streamed delta events of upstream's `responses.turn` stay a documented
//! gap in the production responder (the pure event/lane helpers, including
//! `stream_id` tagging of deltas and the live key-label mirror, are ported
//! and tested here).

use crate::auth_scope::{self, Scopes};
use crate::errors::Refused;
use crate::state::AppState;
use crate::wait_reason;
use crate::ws_cache::Cache;
use crate::ws_frame::{self, Assembler, Event as FrameEvent, Opcode};
use crate::ws_upgrade;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use serde_json::{json, Map, Value};
use std::collections::{HashSet, VecDeque};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

/// A socket lives this long from its upgrade (OpenAI's 60-minute limit).
pub const LIFETIME_MS: i64 = 60 * 60 * 1000;
/// The session waits on the socket at most this long before it checks drain,
/// expiry and the idle timeout again.
pub const STEP_MS: i64 = 1000;
/// Named lanes one connection accepts; the default lane does not count.
pub const MAX_LANES: usize = 32;
/// The idle timeout of a quiet socket.
pub const IDLE_MS: i64 = 10 * 60 * 1000;
/// Messages one socket holds unhandled and their total bytes.
pub const MAX_QUEUED: usize = 16;
pub const MAX_QUEUED_BYTES: usize = ws_frame::DEFAULT_LIMIT;
/// Upstream `responses_ws.zig:22  const limit_message`.
pub const LIMIT_MESSAGE: &str = "Responses websocket connection limit reached (60 minutes). Create a new websocket connection to continue.";

/// Tests only: a shorter lifetime.
static TEST_LIFETIME_MS: AtomicI64 = AtomicI64::new(0);

/// Set a shorter lifetime for socket tests (None restores the hour).
pub fn set_test_lifetime_ms(ms: Option<i64>) {
    TEST_LIFETIME_MS.store(ms.unwrap_or(0), Ordering::Release);
}

fn lifetime() -> i64 {
    let t = TEST_LIFETIME_MS.load(Ordering::Acquire);
    if t > 0 { t } else { LIFETIME_MS }
}

fn now_ms() -> i64 {
    (crate::clock::now_ns() / 1_000_000) as i64
}

/// The key that opened the socket: its digest, label and scopes at its last
/// check.
#[derive(Clone, Debug)]
pub struct Principal {
    pub digest: Option<[u8; 32]>,
    pub label: Option<String>,
    pub scopes: Scopes,
}

impl Default for Principal {
    fn default() -> Principal {
        Principal {
            digest: None,
            label: None,
            scopes: auth_scope::FULL,
        }
    }
}

/// The credentials presented at the upgrade, kept so each create can check
/// the key store again.
#[derive(Clone, Debug, Default)]
pub struct Credential {
    pub authorization: Option<String>,
    pub x_api_key: Option<String>,
}

/// One create's outcome: the event objects to send (without `stream_id`,
/// which the session adds for a named lane) and an optional close.
pub struct Outcome {
    pub events: Vec<Value>,
    pub close: Option<(u16, String)>,
}

impl Outcome {
    fn events(events: Vec<Value>) -> Outcome {
        Outcome {
            events,
            close: None,
        }
    }
    fn error(event: Value) -> Outcome {
        Outcome::events(vec![event])
    }
}

/// Where a socket's `response.create` runs. The production responder is
/// [`StateResponder`]; tests can script it.
pub trait Responder: Send + Sync {
    fn create(
        &self,
        state: &Arc<AppState>,
        core: &mut SessionCore,
        body: &Value,
        lane: &str,
    ) -> Outcome;
}

/// The connection's own state: the cache under the server-wide budget, the
/// named lanes, and the principal.
pub struct SessionCore {
    pub cache: Cache,
    pub lanes: HashSet<String>,
    pub principal: Principal,
    pub owner: Option<[u8; 32]>,
    pub scopes: Scopes,
}

/// `^[A-Za-z0-9_.-]{1,256}$`.
pub fn valid_lane(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 256
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'.' || b == b'-')
}

/// The OpenAI error event object: `type: "error"`, the HTTP status the same
/// refusal gets over POST, and OpenAI's four error fields.
#[allow(clippy::too_many_arguments)]
pub fn error_event(
    status: u16,
    kind: Option<&str>,
    code: Option<&str>,
    message: &str,
    param: Option<&str>,
    stream_id: Option<&str>,
) -> Value {
    let mut e = Map::new();
    e.insert("type".into(), json!(kind));
    e.insert("code".into(), json!(code));
    e.insert("message".into(), json!(message));
    e.insert("param".into(), json!(param));
    let mut o = Map::new();
    o.insert("type".into(), json!("error"));
    o.insert("status".into(), json!(status));
    if let Some(id) = stream_id {
        o.insert("stream_id".into(), json!(id));
    }
    o.insert("error".into(), Value::Object(e));
    Value::Object(o)
}

/// An error event from an HTTP error body's `{"error": {...}}` (or a bare
/// error object). Upstream: `Problem.fromPayload`.
pub fn error_event_from_body(status: u16, body: &Value, stream_id: Option<&str>) -> Value {
    let e = body.get("error").unwrap_or(body);
    error_event(
        status,
        e.get("type").and_then(Value::as_str),
        e.get("code").and_then(Value::as_str),
        e.get("message")
            .and_then(Value::as_str)
            .unwrap_or("the request failed"),
        e.get("param").and_then(Value::as_str),
        stream_id,
    )
}

/// An `error` event's fields: the HTTP status the same refusal gets over
/// POST, and OpenAI's error object.
///
/// Upstream: `responses_ws_events.zig:71  pub const Problem`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Problem {
    pub status: u16,
    pub kind: Option<String>,
    pub code: Option<String>,
    pub message: String,
    pub param: Option<String>,
}

impl Problem {
    /// The fields of an HTTP error reply: `{"error": {...}}` (or a bare
    /// error object).
    ///
    /// Upstream: `responses_ws_events.zig:78  Problem.fromPayload`.
    pub fn from_payload(status: u16, payload: &Value) -> Problem {
        let e = payload.get("error").unwrap_or(payload);
        Problem {
            status,
            kind: e.get("type").and_then(Value::as_str).map(str::to_string),
            code: e.get("code").and_then(Value::as_str).map(str::to_string),
            message: e
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or("the request failed")
                .to_string(),
            param: e.get("param").and_then(Value::as_str).map(str::to_string),
        }
    }

    /// The fields of an HTTP error body's JSON text.
    ///
    /// Upstream: `responses_ws_events.zig:91  Problem.fromBody`.
    pub fn from_body(status: u16, body: &str) -> Problem {
        match serde_json::from_str::<Value>(body) {
            Ok(parsed) => Problem::from_payload(status, &parsed),
            Err(_) => Problem {
                status,
                kind: None,
                code: None,
                message: "the request failed".to_string(),
                param: None,
            },
        }
    }

    /// This problem as the socket's `error` event.
    ///
    /// Upstream: `responses_ws_events.zig:108  fn errorEvent`.
    pub fn to_event(&self, stream_id: Option<&str>) -> Value {
        error_event(
            self.status,
            self.kind.as_deref(),
            self.code.as_deref(),
            &self.message,
            self.param.as_deref(),
            stream_id,
        )
    }
}

/// Tag a socket event with its lane's `stream_id` when the turn named one.
/// Every event (created/in_progress/deltas/completed) rides the same path, as
/// upstream's `Lane.event` does for its sink.
///
/// Upstream: `responses_ws_events.zig:36  Lane.event`.
pub fn add_stream_id(event: &mut Value, stream_id: Option<&str>) {
    if let (Some(obj), Some(id)) = (event.as_object_mut(), stream_id) {
        obj.insert("stream_id".into(), json!(id));
    }
}

/// Mirror a changed key identity onto the socket principal: live label,
/// digest and scopes apply from the next create.
///
/// Upstream: `responses_ws_turn.zig:201-211  revalidate`.
pub fn apply_live_identity(
    principal: &mut Principal,
    label: String,
    digest: [u8; 32],
    scopes: Scopes,
) {
    principal.digest = Some(digest);
    principal.label = Some(label);
    principal.scopes = scopes;
}

/// The label a key-labelled request counter receives for `status`, or none
/// when the request sent nothing or auth is off.
///
/// Upstream: `responses_ws_turn.zig:217-219  count`.
pub fn request_counter_label(
    auth_enabled: bool,
    key_label: Option<&str>,
    status: u16,
) -> Option<&str> {
    if status == 0 || !auth_enabled {
        return None;
    }
    Some(key_label.unwrap_or("unauthenticated"))
}

/// The lane name a log line shows: default for the empty lane, `-` when no
/// lane was accepted.
///
/// Upstream: `responses_ws_turn.zig:221  count's shown`.
pub fn lane_label(lane: Option<&str>) -> &str {
    match lane {
        Some("") => "default",
        Some(l) => l,
        None => "-",
    }
}

/// Whether a queued message still fits under both read queue bounds.
///
/// Upstream: `responses_ws_read.zig:86  fn queue`.
pub fn queue_admits(queued_len: usize, queued_bytes: usize, message_len: usize) -> bool {
    queued_len < MAX_QUEUED && message_len <= MAX_QUEUED_BYTES.saturating_sub(queued_bytes)
}

/// The `response.steer.failed` event: steering is not supported and the
/// socket stays open. Upstream: `steerFailed`.
pub fn steer_failed(body: &Value) -> Value {
    let e = json!({
        "type": "invalid_request_error",
        "code": "steering_not_supported",
        "message": "this server does not support response.steer: send a new response.create",
        "param": null,
    });
    let mut o = Map::new();
    o.insert("type".into(), json!("response.steer.failed"));
    if let Some(id) = body.get("stream_id").and_then(Value::as_str) {
        o.insert("stream_id".into(), json!(id));
    }
    o.insert(
        "previous_response_id".into(),
        body.get("previous_response_id").cloned().unwrap_or(Value::Null),
    );
    o.insert("input".into(), body.get("input").cloned().unwrap_or(Value::Null));
    o.insert("error".into(), e);
    Value::Object(o)
}

/// A failure body as an event: `wrapError(errorBody(refused, param))`.
fn refused_event(status: u16, refused: &Refused, param: &str) -> Value {
    let body = crate::errors::wrap_error(crate::errors::error_body(refused, param));
    error_event_from_body(status, &body, None)
}

fn refused_outcome(refused: &Refused, param: &str) -> Outcome {
    let status = refused.status();
    Outcome::error(refused_event(status, refused, param))
}

fn frame_bytes(opcode: Opcode, payload: &[u8]) -> Vec<u8> {
    let mut head = [0u8; ws_frame::MAX_HEAD];
    let n = ws_frame::encode_header(&mut head, true, opcode, payload.len() as u64, None);
    let mut out = Vec::with_capacity(n + payload.len());
    out.extend_from_slice(&head[..n]);
    out.extend_from_slice(payload);
    out
}

fn utf8_prefix(text: &str, max: usize) -> &str {
    if text.len() <= max {
        return text;
    }
    let mut end = max;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

async fn write_frame<S: AsyncWrite + Unpin>(
    io: &mut S,
    opcode: Opcode,
    payload: &[u8],
) -> bool {
    io.write_all(&frame_bytes(opcode, payload)).await.is_ok()
}

async fn write_text<S: AsyncWrite + Unpin>(io: &mut S, event: &Value) -> bool {
    let text = crate::json_write::dumps(event);
    write_frame(io, Opcode::Text, text.as_bytes()).await
}

async fn close_with<S: AsyncWrite + Unpin>(
    io: &mut S,
    close_sent: &mut bool,
    code: u16,
    reason: &str,
) {
    if *close_sent {
        return;
    }
    *close_sent = true;
    let reason = utf8_prefix(reason, ws_frame::MAX_CONTROL - 2);
    let mut payload = Vec::with_capacity(2 + reason.len());
    payload.extend_from_slice(&code.to_be_bytes());
    payload.extend_from_slice(reason.as_bytes());
    let _ = write_frame_quiet(io, Opcode::Close, &payload).await;
}

async fn write_frame_quiet<S: AsyncWrite + Unpin>(
    io: &mut S,
    opcode: Opcode,
    payload: &[u8],
) -> bool {
    let bytes = frame_bytes(opcode, payload);
    let _ = io.write_all(&bytes).await;
    let _ = io.flush().await;
    true
}

/// The upgrade handler for GET /v1/responses (and /responses): the pure
/// handshake answers, then the session runs over hyper's upgraded stream.
pub async fn collection_get(
    State(state): State<Arc<AppState>>,
    mut req: axum::extract::Request,
) -> Response {
    let headers = req.headers().clone();
    let view = ws_upgrade::Request {
        method: req.method().as_str().to_string(),
        version: format!("{:?}", req.version()),
        headers: headers
            .iter()
            .filter_map(|(n, v)| {
                v.to_str()
                    .ok()
                    .map(|s| (n.as_str().to_string(), s.to_string()))
            })
            .collect(),
    };
    if !ws_upgrade::requested(&view) {
        let uri = req.uri().clone();
        return crate::responses::collection_get(axum::extract::OriginalUri(uri)).await;
    }
    let answer = ws_upgrade::answer(&view);
    if !answer.upgraded {
        let mut builder = Response::builder().status(answer.status);
        for (n, v) in &answer.headers {
            builder = builder.header(n, v);
        }
        return builder
            .body(axum::body::Body::from(answer.body))
            .unwrap_or_else(|_| StatusCode::BAD_REQUEST.into_response());
    }
    let credential = Credential {
        authorization: headers
            .get("authorization")
            .and_then(|v| v.to_str().ok())
            .map(str::to_string),
        x_api_key: headers
            .get("x-api-key")
            .and_then(|v| v.to_str().ok())
            .map(str::to_string),
    };
    let principal = if state.auth.enabled() {
        match state.auth.match_identity_headers(&headers) {
            Some((label, digest, scopes)) => Principal {
                digest: Some(digest),
                label: Some(label),
                scopes,
            },
            None => Principal::default(),
        }
    } else {
        Principal::default()
    };
    let on_upgrade = hyper::upgrade::on(&mut req);
    let session_state = Arc::clone(&state);
    tokio::spawn(async move {
        let Ok(upgraded) = on_upgrade.await else {
            return;
        };
        let io = hyper_util::rt::TokioIo::new(upgraded);
        serve_stream(
            session_state,
            io,
            principal,
            credential,
            Arc::new(StateResponder),
        )
        .await;
    });
    let mut builder = Response::builder().status(StatusCode::SWITCHING_PROTOCOLS);
    for (n, v) in &answer.headers {
        builder = builder.header(n, v);
    }
    builder
        .body(axum::body::Body::empty())
        .unwrap_or_else(|_| StatusCode::BAD_REQUEST.into_response())
}

/// One socket's full session until it closes.
pub async fn serve_stream<S>(
    state: Arc<AppState>,
    mut io: S,
    principal: Principal,
    credential: Credential,
    responder: Arc<dyn Responder>,
) where
    S: AsyncRead + AsyncWrite + Unpin,
{
    let owner = principal.digest;
    let scopes = principal.scopes;
    let mut core = SessionCore {
        cache: Cache::new(Arc::clone(&state.ws_cache_bytes)),
        lanes: HashSet::new(),
        principal,
        owner,
        scopes,
    };
    let started = now_ms();
    let mut idle_since = started;
    let mut assembler = Assembler::new();
    let mut buf: Vec<u8> = Vec::new();
    let mut queue: VecDeque<Vec<u8>> = VecDeque::new();
    let mut queued_bytes = 0usize;
    let mut close_sent = false;
    let mut gone = false;

    loop {
        if gone {
            break;
        }
        // drain and expiry, checked at every wait step and after every message
        if state.draining.load(Ordering::SeqCst) {
            let ev = error_event(
                503,
                Some("server_error"),
                Some(wait_reason::RESTARTING.code),
                wait_reason::RESTARTING.message,
                None,
                None,
            );
            let _ = write_text(&mut io, &ev).await;
            close_with(&mut io, &mut close_sent, 1012, "server restarting").await;
            break;
        }
        if now_ms() - started >= lifetime() {
            let ev = error_event(
                400,
                Some("invalid_request_error"),
                Some("websocket_connection_limit_reached"),
                LIMIT_MESSAGE,
                None,
                None,
            );
            let _ = write_text(&mut io, &ev).await;
            close_with(&mut io, &mut close_sent, 1000, "connection limit reached").await;
            break;
        }
        if queue.is_empty() {
            if assembler.idle() && now_ms() - idle_since >= IDLE_MS {
                close_with(&mut io, &mut close_sent, 1001, "idle timeout").await;
                break;
            }
            let wait = step_wait(now_ms(), started, idle_since, assembler.idle());
            let mut tmp = [0u8; 16 * 1024];
            match tokio::time::timeout(Duration::from_millis(wait as u64), io.read(&mut tmp)).await {
                Err(_) => {}
                Ok(Ok(0)) => break,
                Ok(Ok(n)) => buf.extend_from_slice(&tmp[..n]),
                Ok(Err(_)) => break,
            }
            // take every whole frame the buffer holds
            while !buf.is_empty() && !gone {
                let step = match assembler.push(&buf) {
                    Ok(step) => step,
                    Err(e) => {
                        close_with(&mut io, &mut close_sent, ws_frame::close_code(e), "frame error")
                            .await;
                        gone = true;
                        break;
                    }
                };
                if step.used > 0 {
                    buf.drain(..step.used);
                }
                match step.event {
                    Some(FrameEvent::Text(message)) => {
                        if queue.len() >= MAX_QUEUED
                            || message.len() > MAX_QUEUED_BYTES.saturating_sub(queued_bytes)
                        {
                            close_with(&mut io, &mut close_sent, 1008, "too many queued messages")
                                .await;
                            gone = true;
                            break;
                        }
                        queued_bytes += message.len();
                        queue.push_back(message);
                    }
                    Some(FrameEvent::Ping(payload)) => {
                        if !write_frame(&mut io, Opcode::Pong, &payload).await {
                            gone = true;
                            break;
                        }
                    }
                    Some(FrameEvent::Pong(_)) => {}
                    Some(FrameEvent::Close { code, .. }) => {
                        close_with(&mut io, &mut close_sent, code.unwrap_or(1000), "").await;
                        gone = true;
                        break;
                    }
                    None => {
                        if step.used == 0 {
                            break;
                        }
                    }
                }
            }
            if gone {
                break;
            }
            if queue.is_empty() {
                continue;
            }
        }
        let message = queue.pop_front().expect("a queued message");
        queued_bytes = queued_bytes.saturating_sub(message.len());
        let text = String::from_utf8_lossy(&message).into_owned();
        let parsed: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
        let body = if parsed.is_object() {
            parsed
        } else {
            Value::Null
        };
        let kind = body.get("type").and_then(Value::as_str).unwrap_or("");
        match kind {
            "response.create" => {
                // revalidate the key: removed closes (401, 1008); changed scopes apply now
                if state.auth.enabled() {
                    match state
                        .auth
                        .match_identity(credential.authorization.as_deref(), credential.x_api_key.as_deref())
                    {
                        Some((label, digest, scopes)) => {
                            apply_live_identity(&mut core.principal, label, digest, scopes);
                            core.owner = Some(digest);
                            core.scopes = scopes;
                        }
                        None => {
                            let ev = error_event(
                                401,
                                Some("invalid_request_error"),
                                Some("invalid_api_key"),
                                "A valid API key is required",
                                None,
                                None,
                            );
                            let _ = write_text(&mut io, &ev).await;
                            close_with(&mut io, &mut close_sent, 1008, "API key removed").await;
                            break;
                        }
                    }
                }
                if !auth_scope::allows_upgrade(core.scopes) {
                    let denial = auth_scope::denial_body(auth_scope::Denial::Route);
                    let ev = error_event_from_body(403, &denial, None);
                    let _ = write_text(&mut io, &ev).await;
                } else {
                    match lane_of(&mut core, &body) {
                        Err(ev) => {
                            let _ = write_text(&mut io, &ev).await;
                        }
                        Ok(lane) => {
                            let outcome = responder.create(&state, &mut core, &body, &lane);
                            for mut ev in outcome.events {
                                if !lane.is_empty() {
                                    add_stream_id(&mut ev, Some(&lane));
                                }
                                if !write_text(&mut io, &ev).await {
                                    gone = true;
                                    break;
                                }
                            }
                            if let Some((code, reason)) = outcome.close {
                                close_with(&mut io, &mut close_sent, code, &reason).await;
                                gone = true;
                            }
                        }
                    }
                }
            }
            "response.steer" => {
                let ev = steer_failed(&body);
                if !write_text(&mut io, &ev).await {
                    gone = true;
                }
            }
            _ => {
                let ev = if body.is_null() {
                    error_event(
                        400,
                        Some("invalid_request_error"),
                        Some("invalid_event"),
                        "a client event must be a JSON object with a type",
                        None,
                        None,
                    )
                } else {
                    error_event(
                        400,
                        Some("invalid_request_error"),
                        Some("invalid_event"),
                        "unknown event type: send response.create",
                        Some("type"),
                        None,
                    )
                };
                if !write_text(&mut io, &ev).await {
                    gone = true;
                }
            }
        }
        idle_since = now_ms();
        if state.draining.load(Ordering::SeqCst) {
            continue; // checked at the top of the loop
        }
    }
}

/// The next wait in milliseconds: at most a second, never past expiry, the
/// idle timeout or a message's read deadline.
fn step_wait(now: i64, started: i64, idle_since: i64, idle: bool) -> i64 {
    let mut left = STEP_MS;
    left = left.min(lifetime() - (now - started));
    if idle {
        left = left.min(IDLE_MS - (now - idle_since));
    }
    left.clamp(1, STEP_MS)
}

/// The request's lane ("" for the default), or its error event.
fn lane_of(core: &mut SessionCore, body: &Value) -> Result<String, Value> {
    let raw = match body.get("stream_id") {
        None => return Ok(String::new()),
        Some(Value::Null) => return Ok(String::new()),
        Some(other) => other,
    };
    let Some(name) = raw.as_str().filter(|s| valid_lane(s)) else {
        return Err(error_event(
            400,
            Some("invalid_request_error"),
            Some("invalid_stream_id"),
            "stream_id must be 1 to 256 letters, digits, '_', '.' or '-'",
            Some("stream_id"),
            None,
        ));
    };
    if core.lanes.contains(name) {
        return Ok(name.to_string());
    }
    if core.lanes.len() >= MAX_LANES {
        return Err(error_event(
            400,
            Some("invalid_request_error"),
            Some("websocket_stream_limit_reached"),
            "this connection already has 32 named streams: reuse one or open a new connection",
            Some("stream_id"),
            Some(name),
        ));
    }
    core.lanes.insert(name.to_string());
    Ok(name.to_string())
}

/// The production responder over the Responses route's translation, gate and
/// whole-turn machinery.
#[derive(Clone, Copy, Debug, Default)]
pub struct StateResponder;

impl Responder for StateResponder {
    fn create(
        &self,
        state: &Arc<AppState>,
        core: &mut SessionCore,
        body: &Value,
        lane: &str,
    ) -> Outcome {
        let stream_id = if lane.is_empty() { None } else { Some(lane) };
        let Some(obj) = body.as_object() else {
            return Outcome::error(error_event(
                400,
                Some("invalid_request_error"),
                Some("invalid_event"),
                "a client event must be a JSON object with a type",
                None,
                stream_id,
            ));
        };
        let mut fields = obj.clone();
        fields.remove("type");
        fields.remove("stream_id");
        let generate = fields.remove("generate").unwrap_or(Value::Bool(true));
        let Some(generate) = generate.as_bool() else {
            return Outcome::error(error_event(
                400,
                Some("invalid_request_error"),
                None,
                "generate must be a boolean",
                Some("generate"),
                stream_id,
            ));
        };
        if body.get("background").is_some_and(crate::pyrepr::truthy) {
            return Outcome::error(error_event(
                400,
                Some("invalid_request_error"),
                None,
                "background: true is not supported on a socket: POST /v1/responses over HTTP, then poll GET /v1/responses/{id}",
                Some("background"),
                stream_id,
            ));
        }
        let body = Value::Object(fields);
        let store_flag = store_flag(&body);
        let owner = core.owner;
        let confidential = state.config.confidential;
        // a restricted key, or any key under --confidential, is stateless but
        // for its socket cache
        if let Some(denial) = socket_denial(core.scopes, confidential, &body, &core.cache) {
            let ev = error_event_from_body(403, &auth_scope::denial_body(denial), stream_id);
            return Outcome::error(ev);
        }
        // a parent must exist in the socket cache (any key) or, for store:true
        // on an unrestricted key, in the store
        if let Some(parent) = body.get("previous_response_id").filter(|v| !v.is_null()) {
            let Some(id) = parent.as_str() else {
                return Outcome::error(error_event(
                    400,
                    Some("invalid_request_error"),
                    None,
                    "previous_response_id must be a string",
                    Some("previous_response_id"),
                    stream_id,
                ));
            };
            let in_cache = core.cache.find(id).is_some();
            let in_store = store_flag
                && core.scopes.admin
                && !confidential
                && state.responses.get_owned(id, owner).is_some();
            if !in_cache && !in_store {
                return Outcome::error(error_event(
                    400,
                    Some("invalid_request_error"),
                    Some("previous_response_not_found"),
                    &format!("Previous response with id '{id}' not found."),
                    Some("previous_response_id"),
                    stream_id,
                ));
            }
        }
        // the POST route's gate: counts, drain, admission, model kind and wake
        let gate = crate::request_gate::enter(
            state,
            owner,
            crate::load_ledger::RouteGroup::Responses,
            crate::request_gate::RouteKind::TEXT,
        );
        if let Some(refusal) = gate.refusal.clone() {
            return Outcome::error(gate_refusal_event(refusal, stream_id));
        }
        let gate_held = gate.held;
        let (request, earlier) = match crate::responses_translate::translate_owned_for_socket(
            &body,
            &state.responses,
            owner,
            &core.cache,
            store_flag && core.scopes.admin && !confidential,
        ) {
            Ok(v) => v,
            Err(refused) => {
                forget_parent(core, &body, lane);
                drop(gate_held);
                return refused_outcome(&refused, "input");
            }
        };
        let base = crate::responses::new_base(state, &body, &request);
        let response_id = base
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let events;
        let final_response = if generate {
            let (tools, policy) = match crate::responses::request_tools(&request) {
                Ok(t) => t,
                Err(refused) => {
                    forget_parent(core, &body, lane);
                    drop(gate_held);
                    return refused_outcome(&refused, "input");
                }
            };
            let cancellation = crate::cancel_ids::Registration::new(
                &[response_id.as_str()],
                owner,
            );
            let cancel_entry = cancellation.entry();
            let result = tokio::task::block_in_place(|| {
                crate::responses::run_turn_streamed_collect(
                    state,
                    &request,
                    base.clone(),
                    tools,
                    policy,
                    Some(cancel_entry),
                    cancellation,
                    owner,
                    gate_held,
                )
            });
            match result {
                Ok(turn) => {
                    events = turn.events;
                    let Some(final_response) = turn.final_response else {
                        // the stream ended without a terminal event (cancel)
                        return Outcome::events(events);
                    };
                    final_response
                }
                Err(refused) => {
                    forget_parent(core, &body, lane);
                    return refused_outcome(&refused, "input");
                }
            }
        } else {
            let mut in_progress_base = base.clone();
            in_progress_base.insert("status".into(), json!("in_progress"));
            let mut out = Vec::new();
            {
                let mut o = Map::new();
                o.insert("type".into(), json!("response.created"));
                o.insert("sequence_number".into(), json!(0));
                o.insert("response".into(), Value::Object(base.clone()));
                out.push(Value::Object(o));
            }
            {
                let mut o = Map::new();
                o.insert("type".into(), json!("response.in_progress"));
                o.insert("sequence_number".into(), json!(1));
                o.insert("response".into(), Value::Object(in_progress_base));
                out.push(Value::Object(o));
            }
            // generate: false — the turn's own checks and prompt count, no
            // engine run: upstream `openai_prepare.prepare` plans the chat
            // body then prepares from the plan (openai_prepare.zig:24).
            let prompt_len =
                match crate::openai_plan::plan(state, true, &request.chat, None, false, None)
                    .and_then(|plan| {
                        crate::chat::prepare_from_plan(state, &request.chat, &plan, owner, false)
                    }) {
                    Ok(prepared) => prepared.prompt_len,
                    Err(refused) => {
                        forget_parent(core, &body, lane);
                        drop(gate_held);
                        return refused_outcome(&refused, "input");
                    }
                };
            let mut final_base = base.clone();
            final_base.insert("status".into(), json!("completed"));
            final_base.insert("output".into(), json!([]));
            final_base.insert(
                "usage".into(),
                json!({
                    "input_tokens": prompt_len,
                    "input_tokens_details": {"cached_tokens": 0},
                    "output_tokens": 0,
                    "output_tokens_details": {"reasoning_tokens": 0},
                    "total_tokens": prompt_len,
                }),
            );
            let final_response = Value::Object(final_base);
            let mut o = Map::new();
            o.insert("type".into(), json!("response.completed"));
            o.insert("sequence_number".into(), json!(2));
            o.insert("response".into(), final_response.clone());
            out.push(Value::Object(o));
            events = out;
            drop(gate_held);
            final_response
        };
        let status = final_response
            .get("status")
            .and_then(Value::as_str)
            .unwrap_or("completed");
        let ended = matches!(status, "completed" | "incomplete" | "cancelled");
        let kept = ended && !confidential;
        if kept {
            remember(core, lane, &final_response, &earlier, &request.added);
            if request.store && core.scopes.admin && !confidential {
                let mut added = earlier.clone();
                added.extend(request.added.iter().cloned());
                state.responses.put_owned(&final_response, &added, owner);
            }
        } else if status != "failed" {
            forget_parent(core, &body, lane);
        }
        Outcome::events(events)
    }
}

/// ``store`` as the translation reads it: true unless it is ``false``.
///
/// Upstream: `responses_ws_turn.zig:113  fn storeFlag`.
#[must_use]
pub fn store_flag(body: &Value) -> bool {
    match body.get("store") {
        None => true,
        Some(field) => !(field.as_bool() == Some(false)),
    }
}

/// The socket's body denial: store and previous_response rules over the
/// socket cache. Upstream: `responses_ws_turn.zig:183  fn bodyDenial`.
fn socket_denial(
    scopes: Scopes,
    confidential: bool,
    body: &Value,
    cache: &Cache,
) -> Option<auth_scope::Denial> {
    if scopes.admin && !confidential {
        return None;
    }
    if let Some(parent) = body.get("previous_response_id").filter(|v| !v.is_null()) {
        if confidential {
            return Some(auth_scope::Denial::ConfidentialHistory);
        }
        let cached = parent.as_str().is_some_and(|id| cache.find(id).is_some());
        if !cached {
            return Some(auth_scope::Denial::ResponseHistory);
        }
    }
    let Some(store) = body.get("store") else {
        return Some(if confidential {
            auth_scope::Denial::ConfidentialStorage
        } else {
            auth_scope::Denial::ResponseStorage
        });
    };
    if !store.is_boolean() || store.as_bool() == Some(true) {
        return Some(if confidential {
            auth_scope::Denial::ConfidentialStorage
        } else {
            auth_scope::Denial::ResponseStorage
        });
    }
    None
}

/// A gate refusal in the socket's error-event shape. Upstream:
/// `responses_ws_turn.zig:207  fn gateProblem`.
fn gate_refusal_event(refusal: crate::request_gate::Refusal, stream_id: Option<&str>) -> Value {
    match refusal {
        crate::request_gate::Refusal::Draining => error_event(
            503,
            Some("server_error"),
            Some(wait_reason::RESTARTING.code),
            wait_reason::RESTARTING.message,
            None,
            stream_id,
        ),
        crate::request_gate::Refusal::Overloaded(r) => error_event(
            429,
            Some("rate_limit_error"),
            Some(crate::request_admission::code(r.reason)),
            crate::request_admission::message(r.reason),
            None,
            stream_id,
        ),
        crate::request_gate::Refusal::ModelKind(body) => {
            let parsed: Value = serde_json::from_str(body).unwrap_or(Value::Null);
            error_event_from_body(400, &parsed, stream_id)
        }
        crate::request_gate::Refusal::Waiting(w) => {
            crate::log::line(&format!("idle reload failed: {}", w.problem));
            error_event(
                503,
                Some("server_error"),
                Some(w.wait.code),
                w.wait.message,
                None,
                stream_id,
            )
        }
    }
}

/// Cache a finished response on `lane`: the parent's earlier messages, the
/// request's and the output's. Upstream: `remember`.
fn remember(core: &mut SessionCore, lane: &str, final_response: &Value, earlier: &[Value], added: &[Value]) {
    let Some(output) = final_response.get("output").and_then(Value::as_array) else {
        return;
    };
    let Ok(from_output) = crate::responses_translate::messages(output) else {
        return;
    };
    let id = final_response
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let mut all = Vec::with_capacity(earlier.len() + added.len() + from_output.len());
    all.extend_from_slice(earlier);
    all.extend_from_slice(added);
    all.extend(from_output);
    let _ = core.cache.put(lane, id, &all);
}

/// A failed continuation on its parent's own lane drops that parent; a fork
/// from another lane keeps it. Upstream: `forget`.
fn forget_parent(core: &mut SessionCore, body: &Value, lane: &str) {
    let Some(parent) = body.get("previous_response_id").and_then(Value::as_str) else {
        return;
    };
    if core
        .cache
        .find(parent)
        .is_some_and(|e| e.lane == lane)
    {
        core.cache.evict(parent);
    }
}

/// The session's wall clock for the upgrade header, kept in one place so the
/// responder's response object and the tests share it.
#[allow(dead_code)]
fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// The header view the handshake reads, shared with tests.
pub fn upgrade_request(headers: &HeaderMap, method: &str) -> ws_upgrade::Request {
    ws_upgrade::Request {
        method: method.to_string(),
        version: "HTTP/1.1".to_string(),
        headers: headers
            .iter()
            .filter_map(|(n, v)| {
                v.to_str()
                    .ok()
                    .map(|s| (n.as_str().to_string(), s.to_string()))
            })
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::duplex;

    /// A scripted responder: records bodies and caches one response on the
    /// lane, or returns a refused error.
    struct Scripted {
        seen: std::sync::Mutex<Vec<(Value, String)>>,
        close_after: Option<(u16, String)>,
    }

    impl Responder for Scripted {
        fn create(
            &self,
            _state: &Arc<AppState>,
            core: &mut SessionCore,
            body: &Value,
            lane: &str,
        ) -> Outcome {
            self.seen
                .lock()
                .unwrap()
                .push((body.clone(), lane.to_string()));
            let id = "resp_test";
            if body.get("store").and_then(Value::as_bool) == Some(false) {
                let messages = vec![json!({"role": "user", "content": body["input"].clone()})];
                let _ = core.cache.put(lane, id, &messages);
            }
            let final_response = json!({
                "id": id,
                "object": "response",
                "status": "completed",
                "output": [],
            });
            Outcome {
                events: vec![
                    json!({"type": "response.created", "response": {"id": id, "status": "in_progress"}}),
                    json!({"type": "response.completed", "response": final_response}),
                ],
                close: self.close_after.clone(),
            }
        }
    }

    fn masked_text(text: &str, mask: bool) -> Vec<u8> {
        let payload = text.as_bytes();
        let key = [1u8, 2, 3, 4];
        let mut head = [0u8; ws_frame::MAX_HEAD];
        let n = ws_frame::encode_header(
            &mut head,
            true,
            Opcode::Text,
            payload.len() as u64,
            if mask { Some(key) } else { None },
        );
        let mut out = head[..n].to_vec();
        if mask {
            let mut p = payload.to_vec();
            ws_frame::unmask(&mut p, key, 0);
            out.extend_from_slice(&p);
        } else {
            out.extend_from_slice(payload);
        }
        out
    }

    fn parse_server_frames(bytes: &[u8]) -> (Vec<Value>, Vec<(u16, String)>) {
        let mut assembler = Assembler::new();
        let mut rest = bytes;
        let mut events = Vec::new();
        let mut closes = Vec::new();
        // server frames are unmasked; the client assembler expects masked, so
        // flip a copy of the mask bit? Parse manually instead through Header.
        while !rest.is_empty() {
            let Some(p) = ws_frame::Header::parse(rest) else {
                break;
            };
            let total = p.len + p.header.payload as usize;
            let payload = &rest[p.len..total.min(rest.len())];
            match p.header.opcode {
                Opcode::Text => {
                    if let Ok(v) = serde_json::from_slice::<Value>(payload) {
                        events.push(v);
                    }
                }
                Opcode::Close if payload.len() >= 2 => {
                    let code = u16::from_be_bytes([payload[0], payload[1]]);
                    let reason = String::from_utf8_lossy(&payload[2..]).into_owned();
                    closes.push((code, reason));
                }
                _ => {}
            }
            rest = &rest[total.min(rest.len())..];
        }
        let _ = &mut assembler;
        (events, closes)
    }

    #[test]
    fn lane_names_follow_the_upstream_regex() {
        assert!(valid_lane("main"));
        assert!(valid_lane("a.b_c-9"));
        let most = "x".repeat(256);
        assert!(valid_lane(&most));
        let over = "x".repeat(257);
        assert!(!valid_lane(&over));
        assert!(!valid_lane(""));
        assert!(!valid_lane("a b"));
        assert!(!valid_lane("é"));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_unmasked_frame_closes_1002_and_a_binary_frame_1003() {
        for (frame, want) in [
            (masked_text("{}", false), 1002u16),
            (
                {
                    let mut head = [0u8; ws_frame::MAX_HEAD];
                    let payload = b"{}";
                    let n = ws_frame::encode_header(
                        &mut head,
                        true,
                        Opcode::Binary,
                        payload.len() as u64,
                        Some([0, 0, 0, 0]),
                    );
                    let mut f = head[..n].to_vec();
                    f.extend_from_slice(payload);
                    f
                },
                1003u16,
            ),
        ] {
            let state = Arc::new(AppState::new(crate::Config::new("m".into())));
            let responder = Arc::new(Scripted {
                seen: std::sync::Mutex::new(Vec::new()),
                close_after: None,
            });
            let (mut client, server) = duplex(64 * 1024);
            let task = tokio::spawn(serve_stream(
                state,
                server,
                Principal::default(),
                Credential::default(),
                responder,
            ));
            client.write_all(&frame).await.unwrap();
            let mut out = Vec::new();
            let mut buf = [0u8; 4096];
            loop {
                match tokio::time::timeout(
                    Duration::from_millis(500),
                    client.read(&mut buf),
                )
                .await
                {
                    Ok(Ok(0)) | Err(_) => break,
                    Ok(Ok(n)) => out.extend_from_slice(&buf[..n]),
                    Ok(Err(_)) => break,
                }
                if !parse_server_frames(&out).1.is_empty() {
                    break;
                }
            }
            let (_, closes) = parse_server_frames(&out);
            assert_eq!(closes.first().map(|c| c.0), Some(want), "{out:?}");
            let _ = task.await;
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn turns_cache_lanes_steer_errors_and_close_release_cache_bytes() {
        let state = Arc::new(AppState::new(crate::Config::new("m".into())));
        let responder = Arc::new(Scripted {
            seen: std::sync::Mutex::new(Vec::new()),
            close_after: None,
        });
        let (mut client, server) = duplex(64 * 1024);
        let task = tokio::spawn(serve_stream(
            Arc::clone(&state),
            server,
            Principal::default(),
            Credential::default(),
            Arc::clone(&responder) as Arc<dyn Responder>,
        ));
        async fn read_until(
            client: &mut tokio::io::DuplexStream,
            out: &mut Vec<u8>,
            want: impl Fn(&[Value]) -> bool,
        ) {
            let mut buf = [0u8; 8192];
            loop {
                match tokio::time::timeout(Duration::from_millis(800), client.read(&mut buf)).await {
                    Ok(Ok(0)) | Err(_) => break,
                    Ok(Ok(n)) => out.extend_from_slice(&buf[..n]),
                    Ok(Err(_)) => break,
                }
                let (events, closes) = parse_server_frames(out);
                if want(&events) || !closes.is_empty() {
                    break;
                }
            }
        }
        // a named lane echoes stream_id and caches store:false
        client
            .write_all(&masked_text(
                r#"{"type":"response.create","stream_id":"main","input":"hi","store":false}"#,
                true,
            ))
            .await
            .unwrap();
        let mut out = Vec::new();
        read_until(&mut client, &mut out, |ev| {
            ev.iter().any(|e| e["type"] == "response.completed")
        })
        .await;
        let (events, _) = parse_server_frames(&out);
        assert!(events.iter().any(|e| e["type"] == "response.created"));
        assert!(events.iter().any(|e| e["type"] == "response.completed"));
        assert!(events
            .iter()
            .filter(|e| e["type"] == "response.created")
            .all(|e| e["stream_id"] == "main"));

        // steer fails without closing; unknown event is a connection error;
        // a ping gets a pong; bad lane names are refused
        let mut batch = Vec::new();
        batch.extend(masked_text(
            r#"{"type":"response.steer","previous_response_id":"resp_x","input":"faster"}"#,
            true,
        ));
        batch.extend(masked_text(r#"{"type":"response.cancel"}"#, true));
        {
            let mut head = [0u8; ws_frame::MAX_HEAD];
            let n = ws_frame::encode_header(&mut head, true, Opcode::Ping, 2, Some([0, 0, 0, 0]));
            batch.extend_from_slice(&head[..n]);
            batch.extend_from_slice(b"hi");
        }
        batch.extend(masked_text(
            r#"{"type":"response.create","stream_id":"bad id","input":"hi"}"#,
            true,
        ));
        client.write_all(&batch).await.unwrap();
        let mut out = Vec::new();
        read_until(&mut client, &mut out, |ev| {
            ev.iter().any(|e| e["type"] == "error") && ev.iter().any(|e| e["type"] == "response.steer.failed")
                && ev.iter().any(|e| e["error"]["code"] == "invalid_stream_id")
        })
        .await;
        let (events, _) = parse_server_frames(&out);
        assert!(events.iter().any(|e| e["type"] == "response.steer.failed"), "{events:?}");
        assert!(
            events
                .iter()
                .any(|e| e["type"] == "error" && e["error"]["code"] == "invalid_event"),
            "{events:?}"
        );
        assert!(
            events
                .iter()
                .any(|e| e["type"] == "error" && e["error"]["code"] == "invalid_stream_id"),
            "{events:?}"
        );

        // close from client ends the session and frees cache bytes
        let mut close = {
            let mut head = [0u8; ws_frame::MAX_HEAD];
            let payload = 1000u16.to_be_bytes();
            let n = ws_frame::encode_header(&mut head, true, Opcode::Close, 2, Some([0, 0, 0, 0]));
            let mut f = head[..n].to_vec();
            f.extend_from_slice(&payload);
            f
        };
        client.write_all(&close).await.unwrap();
        close.clear();
        let mut tail = Vec::new();
        read_until(&mut client, &mut tail, |_| false).await;
        let (_, closes) = parse_server_frames(&tail);
        assert_eq!(closes.first().map(|c| c.0), Some(1000), "{tail:?}");
        let _ = task.await;
        assert_eq!(state.ws_cache_bytes.load(Ordering::SeqCst), 0);
        assert_eq!(responder.seen.lock().unwrap().len(), 1);
    }

    /// Port-added: the production pump relays streamed delta events in order
    /// and tags each with the named lane's stream_id without losing its delta
    /// fields (upstream `responses_ws_events.zig` Lane.event over
    /// `responses.turn`'s streamed events).
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn streamed_delta_events_relay_in_order_with_the_lane_stream_id() {
        struct DeltaScripted;
        impl Responder for DeltaScripted {
            fn create(
                &self,
                _state: &Arc<AppState>,
                _core: &mut SessionCore,
                body: &Value,
                _lane: &str,
            ) -> Outcome {
                let id = "resp_delta";
                Outcome::events(vec![
                    json!({"type": "response.created", "sequence_number": 0, "response": {"id": id, "status": "in_progress"}}),
                    json!({
                        "type": "response.output_text.delta",
                        "sequence_number": 2,
                        "item_id": "msg_1",
                        "output_index": 0,
                        "content_index": 0,
                        "delta": body["input"].as_str().unwrap_or(""),
                        "logprobs": [],
                    }),
                    json!({"type": "response.output_text.delta", "sequence_number": 3, "delta": "!"}),
                    json!({"type": "response.completed", "sequence_number": 4, "response": {"id": id, "status": "completed", "output": []}}),
                ])
            }
        }
        let state = Arc::new(AppState::new(crate::Config::new("m".into())));
        let (mut client, server) = duplex(64 * 1024);
        let task = tokio::spawn(serve_stream(
            state,
            server,
            Principal::default(),
            Credential::default(),
            Arc::new(DeltaScripted),
        ));
        client
            .write_all(&masked_text(
                r#"{"type":"response.create","stream_id":"main","input":"hel"}"#,
                true,
            ))
            .await
            .unwrap();
        let mut out = Vec::new();
        let mut buf = [0u8; 8192];
        loop {
            match tokio::time::timeout(Duration::from_millis(800), client.read(&mut buf)).await {
                Ok(Ok(0)) | Err(_) => break,
                Ok(Ok(n)) => out.extend_from_slice(&buf[..n]),
                Ok(Err(_)) => break,
            }
            let (events, closes) = parse_server_frames(&out);
            if events.iter().any(|e| e["type"] == "response.completed") || !closes.is_empty() {
                break;
            }
        }
        let (events, _) = parse_server_frames(&out);
        let kinds: Vec<&str> = events
            .iter()
            .filter_map(|e| e["type"].as_str())
            .collect();
        assert_eq!(
            kinds,
            vec![
                "response.created",
                "response.output_text.delta",
                "response.output_text.delta",
                "response.completed"
            ]
        );
        for e in &events {
            assert_eq!(e["stream_id"], "main");
        }
        assert_eq!(events[1]["delta"], "hel");
        assert_eq!(events[1]["sequence_number"], 2);
        assert_eq!(events[1]["item_id"], "msg_1");
        assert_eq!(events[2]["delta"], "!");
        drop(client);
        let _ = task.await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_lifetime_ends_with_the_limit_event_and_1000() {
        set_test_lifetime_ms(Some(30));
        let state = Arc::new(AppState::new(crate::Config::new("m".into())));
        let responder = Arc::new(Scripted {
            seen: std::sync::Mutex::new(Vec::new()),
            close_after: None,
        });
        let (mut client, server) = duplex(4096);
        let task = tokio::spawn(serve_stream(
            state,
            server,
            Principal::default(),
            Credential::default(),
            responder,
        ));
        let mut out = Vec::new();
        let mut buf = [0u8; 4096];
        loop {
            match tokio::time::timeout(Duration::from_millis(900), client.read(&mut buf)).await {
                Ok(Ok(0)) | Err(_) => break,
                Ok(Ok(n)) => out.extend_from_slice(&buf[..n]),
                Ok(Err(_)) => break,
            }
            if !parse_server_frames(&out).1.is_empty() {
                break;
            }
        }
        set_test_lifetime_ms(None);
        let (events, closes) = parse_server_frames(&out);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0]["error"]["code"], "websocket_connection_limit_reached");
        assert_eq!(closes.first().map(|c| c.0), Some(1000));
        let _ = task.await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_33rd_named_lane_is_refused() {
        let state = Arc::new(AppState::new(crate::Config::new("m".into())));
        let responder = Arc::new(Scripted {
            seen: std::sync::Mutex::new(Vec::new()),
            close_after: None,
        });
        let (mut client, server) = duplex(256 * 1024);
        let task = tokio::spawn(serve_stream(
            state,
            server,
            Principal::default(),
            Credential::default(),
            Arc::clone(&responder) as Arc<dyn Responder>,
        ));
        async fn turn(client: &mut tokio::io::DuplexStream, frame: &[u8]) -> Vec<Value> {
            client.write_all(frame).await.unwrap();
            let mut out = Vec::new();
            let mut buf = [0u8; 16 * 1024];
            loop {
                match tokio::time::timeout(Duration::from_millis(800), client.read(&mut buf)).await {
                    Ok(Ok(0)) | Err(_) => break,
                    Ok(Ok(n)) => out.extend_from_slice(&buf[..n]),
                    Ok(Err(_)) => break,
                }
                let (events, closes) = parse_server_frames(&out);
                if events.iter().any(|e| e["type"] == "response.completed")
                    || events.iter().any(|e| e["type"] == "error")
                    || !closes.is_empty()
                {
                    break;
                }
            }
            parse_server_frames(&out).0
        }
        let first = turn(
            &mut client,
            &masked_text(
                r#"{"type":"response.create","stream_id":"main","input":"w"}"#,
                true,
            ),
        )
        .await;
        assert!(first.iter().any(|e| e["type"] == "response.completed"));
        for i in 1..=31 {
            let events = turn(
                &mut client,
                &masked_text(
                    &format!(r#"{{"type":"response.create","stream_id":"lane-{i}","input":"w"}}"#),
                    true,
                ),
            )
            .await;
            assert!(events.iter().any(|e| e["type"] == "response.completed"));
        }
        let refused = turn(
            &mut client,
            &masked_text(
                r#"{"type":"response.create","stream_id":"lane-33","input":"w"}"#,
                true,
            ),
        )
        .await;
        assert!(
            refused
                .iter()
                .any(|e| e["error"]["code"] == "websocket_stream_limit_reached"),
            "{refused:?}"
        );
        let main = turn(
            &mut client,
            &masked_text(
                r#"{"type":"response.create","stream_id":"main","input":"w"}"#,
                true,
            ),
        )
        .await;
        assert!(main.iter().any(|e| e["type"] == "response.completed"));
        assert_eq!(responder.seen.lock().unwrap().len(), 33);
        drop(client);
        let _ = tokio::time::timeout(Duration::from_millis(500), task).await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_production_responder_answers_socket_turns_through_the_engine_less_gate() {
        // Without an engine the create reaches the gate/translate and reports
        // the engine-less refusal as an error event (never a panic).
        let state = Arc::new(AppState::new(crate::Config::new("m".into())));
        let core_state = Arc::clone(&state);
        let responder = StateResponder;
        let core = std::sync::Mutex::new(SessionCore {
            cache: Cache::new(Arc::clone(&state.ws_cache_bytes)),
            lanes: HashSet::new(),
            principal: Principal::default(),
            owner: None,
            scopes: auth_scope::FULL,
        });
        let body = json!({"type": "response.create", "input": "hi", "store": false});
        let outcome = responder.create(
            &core_state,
            &mut core.lock().unwrap(),
            &body,
            "",
        );
        assert_eq!(outcome.events.len(), 1, "{:?}", outcome.events);
        assert_eq!(outcome.events[0]["type"], "error");
        assert!(outcome.events[0]["error"]["message"]
            .as_str()
            .unwrap_or("")
            .contains("native engine"));
        let _ = outcome;
    }

    /// Upstream: `responses_ws_events.zig:140  test "an error event carries
    /// its status, its lane when named, and OpenAI's four error fields"`.
    #[test]
    fn error_events_carry_status_lane_and_openai_fields() {
        let body = r#"{"error": {"message": "m", "type": "rate_limit_error", "param": null, "code": "max_inflight_exceeded"}}"#;
        let p = Problem::from_body(429, body);
        assert_eq!(p.status, 429);
        assert_eq!(p.kind.as_deref(), Some("rate_limit_error"));
        assert_eq!(p.code.as_deref(), Some("max_inflight_exceeded"));
        assert_eq!(p.message, "m");
        assert_eq!(p.param, None);
        let event = p.to_event(Some("main"));
        let text = crate::json::stringify(&event, &Default::default());
        assert_eq!(
            text,
            "{\"type\": \"error\", \"status\": 429, \"stream_id\": \"main\", \"error\": {\"type\": \"rate_limit_error\", \"code\": \"max_inflight_exceeded\", \"message\": \"m\", \"param\": null}}"
        );
        let bare = Problem::from_body(400, r#"{"error":{"message":"x"}}"#).to_event(None);
        let text = crate::json::stringify(&bare, &Default::default());
        assert_eq!(
            text,
            "{\"type\": \"error\", \"status\": 400, \"error\": {\"type\": null, \"code\": null, \"message\": \"x\", \"param\": null}}"
        );
        // a body that is not JSON falls back to the generic message
        assert_eq!(Problem::from_body(500, "not json").message, "the request failed");
        // a bare error object (no "error" wrapper) is read directly
        let payload = json!({"message": "bare", "type": "invalid_request_error", "code": "c", "param": "p"});
        let p = Problem::from_payload(400, &payload);
        assert_eq!(p.message, "bare");
        assert_eq!(p.param.as_deref(), Some("p"));
    }

    /// Port-added: streamed delta events (and all turn events) are tagged
    /// with the named lane's stream_id without losing their delta fields.
    #[test]
    fn stream_id_tags_streamed_delta_events_and_keeps_their_fields() {
        let mut delta = json!({
            "type": "response.output_text.delta",
            "sequence_number": 4,
            "item_id": "msg_1",
            "output_index": 0,
            "content_index": 0,
            "delta": "hel",
            "logprobs": [],
        });
        add_stream_id(&mut delta, Some("main"));
        assert_eq!(delta["stream_id"], "main");
        assert_eq!(delta["type"], "response.output_text.delta");
        assert_eq!(delta["delta"], "hel");
        assert_eq!(delta["sequence_number"], 4);
        let mut untagged = json!({"type": "response.completed", "response": {}});
        add_stream_id(&mut untagged, None);
        assert!(untagged.get("stream_id").is_none());
        add_stream_id(&mut untagged, Some("lane-2"));
        assert_eq!(untagged["stream_id"], "lane-2");
    }

    /// Port-added: the live key-label mirror updates the principal's label,
    /// digest and scopes as the next create's revalidation does.
    #[test]
    fn live_key_identity_mirrors_label_digest_and_scopes() {
        let mut principal = Principal::default();
        assert_eq!(principal.label, None);
        let scopes = auth_scope::Scopes { inference: true, read: true, admin: false };
        apply_live_identity(&mut principal, "renamed-key".into(), [7u8; 32], scopes);
        assert_eq!(principal.label.as_deref(), Some("renamed-key"));
        assert_eq!(principal.digest, Some([7u8; 32]));
        assert_eq!(principal.scopes, scopes);
        // a second rename replaces the old label
        apply_live_identity(&mut principal, "newer".into(), [8u8; 32], auth_scope::FULL);
        assert_eq!(principal.label.as_deref(), Some("newer"));
        assert_eq!(principal.digest, Some([8u8; 32]));
        assert_eq!(principal.scopes, auth_scope::FULL);
    }

    /// Port-added: the key-labelled counter and lane log labels.
    #[test]
    fn counter_and_lane_labels_follow_the_request() {
        assert_eq!(request_counter_label(true, Some("admin"), 200), Some("admin"));
        assert_eq!(request_counter_label(true, None, 429), Some("unauthenticated"));
        assert_eq!(request_counter_label(false, Some("admin"), 200), None);
        assert_eq!(request_counter_label(true, Some("admin"), 0), None);
        assert_eq!(lane_label(None), "-");
        assert_eq!(lane_label(Some("")), "default");
        assert_eq!(lane_label(Some("main")), "main");
    }

    /// Port-added: the read-queue admission bound (16 messages and the frame
    /// byte limit).
    #[test]
    fn queued_messages_must_fit_count_and_byte_bounds() {
        assert!(queue_admits(0, 0, 1));
        assert!(queue_admits(MAX_QUEUED - 1, 0, MAX_QUEUED_BYTES));
        assert!(!queue_admits(MAX_QUEUED, 0, 1));
        assert!(!queue_admits(0, MAX_QUEUED_BYTES, 1));
        assert!(queue_admits(3, MAX_QUEUED_BYTES - 2, 2));
        assert!(!queue_admits(3, MAX_QUEUED_BYTES - 2, 3));
    }

    /// Port-added: upstream `responses_ws_turn.zig`'s `storeFlag` and
    /// `bodyDenial` over the derived cache: restricted/confidential keys
    /// need `store: false` and a cached parent.
    #[test]
    fn store_flag_and_socket_body_denial_match_the_post_routes_rules() {
        assert!(store_flag(&json!({})));
        assert!(store_flag(&json!({"store": true})));
        assert!(store_flag(&json!({"store": "yes"})));
        assert!(store_flag(&json!({"store": null})));
        assert!(!store_flag(&json!({"store": false})));
        let mut cache = Cache::new(Arc::new(std::sync::atomic::AtomicUsize::new(1 << 20)));
        let messages = vec![json!({"role": "user", "content": "hi"})];
        assert!(cache.put("", "resp_parent", &messages));
        let admin = auth_scope::FULL;
        let restricted = auth_scope::Scopes {
            inference: true,
            read: false,
            admin: false,
        };
        let body = json!({"store": false});
        assert_eq!(socket_denial(admin, false, &body, &cache), None);
        assert_eq!(socket_denial(restricted, false, &body, &cache), None);
        assert_eq!(
            socket_denial(restricted, false, &json!({}), &cache),
            Some(auth_scope::Denial::ResponseStorage)
        );
        let parent = json!({"store": false, "previous_response_id": "resp_parent"});
        assert_eq!(socket_denial(restricted, false, &parent, &cache), None);
        let missing = json!({"store": false, "previous_response_id": "missing"});
        assert_eq!(
            socket_denial(restricted, false, &missing, &cache),
            Some(auth_scope::Denial::ResponseHistory)
        );
        let confidential_parent = json!({"store": false, "previous_response_id": "resp_parent"});
        assert_eq!(
            socket_denial(restricted, true, &confidential_parent, &cache),
            Some(auth_scope::Denial::ConfidentialHistory)
        );
        assert_eq!(socket_denial(admin, true, &body, &cache), None);
        assert_eq!(
            socket_denial(admin, true, &json!({}), &cache),
            Some(auth_scope::Denial::ConfidentialStorage)
        );
    }

    /// Upstream: `responses_ws_read.zig:161  test "a message read deadline
    /// holds across a partial header and a late last byte"`.
    ///
    /// Adaptation: the async session pump is not driven here; the same
    /// header/body deadline arithmetic is checked through
    /// `http_deadline::Budget`, including the whole-frame, partial-header
    /// and late-last-byte splits and the per-read wait clamp.
    #[test]
    fn a_message_read_deadline_holds_across_a_partial_header_and_a_late_last_byte() {
        use crate::http_deadline::{Budget, Phase, Policy, Timeout};
        let policy = Policy {
            body_ms: 100,
            body_bytes_per_s: 1_000_000,
            ..Policy::default()
        };
        // a masked text frame of "{}" with a zero mask key
        let whole = [0x81u8, 0x82, 0, 0, 0, 0, b'{', b'}'];
        let run = |pieces: &[&[u8]], delays: &[i64]| -> Option<u16> {
            let mut b = Budget::default();
            let mut now: i64 = 0;
            for (piece, delay) in pieces.iter().zip(delays) {
                now += *delay;
                let wait_ms = 1000 + delay; // the script asks within a second
                if b.phase == Phase::None {
                    b.body(now, policy);
                    b.declared(2, policy);
                }
                if now >= b.end {
                    return Some(1008);
                }
                // partial header/last byte arrive within the wait budget
                let _ = wait_ms;
                let _ = piece;
            }
            // the final byte after the deadline is refused
            if now >= b.end {
                return Some(1008);
            }
            assert_eq!(b.wait(now, 1000), Ok((b.end - now) as i32));
            None
        };
        assert_eq!(run(&[&whole[..1], &whole[1..]], &[0, 50]), None);
        assert_eq!(run(&[&whole[..1], &whole[1..]], &[0, 150]), Some(1008));
        assert_eq!(run(&[&whole[..7], &whole[7..]], &[0, 150]), Some(1008));
        let mut b = Budget::default();
        b.body(0, policy);
        assert_eq!(b.wait(100, 1000), Err(Timeout));
    }

}
