//! `background: true` Responses: the queue limits, the pure job-state
//! transitions, cancellation route naming and query detection.
//!
//! Port of `zig/src/server/responses_background.zig` (386 lines): the queue
//! manager and job threads, the cancel registry ownership, the store
//! hookup and the HTTP create/cancel handlers beside the pure limits,
//! `failed` / `ending` response shapes, `cancelPath` and `streamAsked`.

use crate::cancel_ids;
use crate::json;
use crate::state::AppState;
use axum::extract::{Path, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use serde_json::{json as serde_json_json, Map, Value};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::time::{Duration, Instant};

/// Background responses queued or running at once, on the server and per API
/// key, and the request bytes they hold.
///
/// Upstream: `Limits` (responses_background.zig:14).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub jobs: usize,
    pub per_key: usize,
    pub bytes: usize,
}

impl Default for Limits {
    fn default() -> Limits {
        Limits {
            jobs: 64,
            per_key: 16,
            bytes: 256 << 20,
        }
    }
}

/// How long a cancel waits for its response to end before it answers with the
/// response as it stands.
///
/// Upstream: `cancel_wait_ms` (responses_background.zig:17).
pub const CANCEL_WAIT_MS: u64 = 2000;

/// The response failed with the chat route's error (`payload`, or none):
/// "invalid_prompt" for the request's own fault.
///
/// Upstream: `failed` (responses_background.zig:283).
pub fn failed(base: &Map<String, Value>, payload: &Value) -> Value {
    let why = payload.get("error").unwrap_or(&Value::Null);
    let own = json::str_or(why.get("type")) == "invalid_request_error";
    let mut e = Map::new();
    e.insert(
        "code".into(),
        Value::String(if own { "invalid_prompt" } else { "server_error" }.to_string()),
    );
    e.insert(
        "message".into(),
        Value::String(
            json::str_field(why, "message")
                .unwrap_or("the background response ended without a reply")
                .to_string(),
        ),
    );
    let mut o = base.clone();
    o.insert("status".into(), Value::String("failed".into()));
    o.insert("error".into(), Value::Object(e));
    Value::Object(o)
}

/// The end as kept: the turn's response, or a failure; once a cancel was
/// answered, "cancelled".
///
/// Upstream: `Job.ending` (responses_background.zig:266).
pub fn ending(cancelled: bool, base: &Map<String, Value>, got: Option<&Value>) -> Option<Value> {
    if !cancelled {
        return Some(match got {
            Some(v) => v.clone(),
            None => failed(base, &Value::Null),
        });
    }
    let mut o = match got.and_then(Value::as_object) {
        Some(obj) => obj.clone(),
        None => base.clone(),
    };
    o.remove("completed_at");
    o.insert("status".into(), Value::String("cancelled".into()));
    o.insert("incomplete_details".into(), Value::Null);
    o.insert("error".into(), Value::Null);
    Some(Value::Object(o))
}

/// The response as a poll shows it: as created, with the status it has now.
///
/// Upstream: `Job.snapshot` (responses_background.zig:230).
pub fn snapshot(base: &Map<String, Value>, state: &str, cancelled: bool) -> Value {
    let mut o = base.clone();
    o.insert(
        "status".into(),
        Value::String(if cancelled { "cancelled" } else { state }.to_string()),
    );
    Value::Object(o)
}

/// The id in a `/v1/responses/{id}/cancel` route (or without `/v1`), else None.
///
/// Upstream: `cancelPath` (responses_background.zig:328).
pub fn cancel_path(route: &str) -> Option<&str> {
    let route = route.strip_suffix("/cancel")?;
    // `responses.route` accepts `/v1/responses/{id}`, `/responses/{id}` and
    // with or without `/v1` prefixes.
    let id = route_id(route)?;
    if id.is_empty() {
        None
    } else {
        Some(id)
    }
}

/// The response id at the end of a responses path, as `responses.route` reads
/// it (`responses.zig`'s route table).
fn route_id(route: &str) -> Option<&str> {
    let stripped = route.strip_prefix("/v1").unwrap_or(route);
    let rest = stripped.strip_prefix("/responses/")?;
    if rest.is_empty() || rest.contains('/') {
        return None;
    }
    Some(rest)
}

/// `stream=true` (or 1) in a GET's query: an event stream asked of a stored
/// response.
///
/// Upstream: `streamAsked` (responses_background.zig:366).
pub fn stream_asked(path: &str) -> bool {
    let Some(q) = path.find('?') else {
        return false;
    };
    for pair in path[q + 1..].split('&') {
        let Some(eq) = pair.find('=') else {
            continue;
        };
        if &pair[..eq] != "stream" {
            continue;
        }
        let value = &pair[eq + 1..];
        return value.eq_ignore_ascii_case("true") || value == "1";
    }
    false
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum JobState {
    Queued,
    InProgress,
}

impl JobState {
    fn name(self) -> &'static str {
        match self {
            JobState::Queued => "queued",
            JobState::InProgress => "in_progress",
        }
    }
}

struct JobEntry {
    id: String,
    owner: Option<[u8; 32]>,
    base: Map<String, Value>,
    state: JobState,
    cancelled: bool,
    deleted: bool,
    cancel: Arc<cancel_ids::Entry>,
}

struct ManagerState {
    jobs: Vec<JobEntry>,
    bytes: usize,
    closed: bool,
    limits: Limits,
}

struct Shared {
    state: Mutex<ManagerState>,
    ended: Condvar,
}

/// What `Manager::start` did (upstream `Started`).
pub enum Started {
    Queued,
    Closed,
    Busy(String),
    Unavailable(&'static str),
}

/// The background responses not yet ended; an ended one is an ordinary
/// stored response (upstream `responses_background.zig:22 Manager`).
#[derive(Clone)]
pub struct Manager {
    shared: Arc<Shared>,
}

impl Default for Manager {
    fn default() -> Manager {
        Manager::new()
    }
}

impl Manager {
    pub fn new() -> Manager {
        Manager {
            shared: Arc::new(Shared {
                state: Mutex::new(ManagerState {
                    jobs: Vec::new(),
                    bytes: 0,
                    closed: false,
                    limits: Limits::default(),
                }),
                ended: Condvar::new(),
            }),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, ManagerState> {
        self.shared.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The queue limits, for tests (upstream `srv.background_jobs.limits`).
    pub fn set_limits(&self, limits: Limits) {
        self.lock().limits = limits;
    }

    pub fn limits(&self) -> Limits {
        self.lock().limits
    }

    fn find<'a>(m: &'a ManagerState, id: &str, owner: Option<[u8; 32]>) -> Option<&'a JobEntry> {
        m.jobs
            .iter()
            .find(|j| !j.deleted && j.id == id && j.owner == owner)
    }

    fn find_mut<'a>(
        m: &'a mut ManagerState,
        id: &str,
        owner: Option<[u8; 32]>,
    ) -> Option<&'a mut JobEntry> {
        m.jobs
            .iter_mut()
            .find(|j| !j.deleted && j.id == id && j.owner == owner)
    }

    /// Why another job cannot start now (429), else None (upstream `full`).
    fn full(m: &ManagerState, job: &JobRun) -> Option<String> {
        if m.jobs.len() >= m.limits.jobs {
            return Some(
                "too many background responses are queued or running on this server; retry when one ends"
                    .to_string(),
            );
        }
        if let Some(k) = job.owner {
            let n = m
                .jobs
                .iter()
                .filter(|j| j.owner == Some(k))
                .count();
            if n >= m.limits.per_key {
                return Some(
                    "too many background responses are queued or running for this API key; retry when one ends"
                        .to_string(),
                );
            }
        }
        if m.bytes.saturating_add(job.charge) > m.limits.bytes {
            return Some(
                "the background responses in progress hold too much request data; retry when one ends"
                    .to_string(),
            );
        }
        None
    }

    /// Queue a job and start its thread (upstream `Manager.start`).
    fn start(&self, state: &Arc<AppState>, run: Arc<JobRun>) -> Started {
        {
            let mut m = self.lock();
            if m.closed {
                return Started::Closed;
            }
            if let Some(why) = Self::full(&m, &run) {
                return Started::Busy(why);
            }
            m.jobs.push(JobEntry {
                id: run.id.clone(),
                owner: run.owner,
                base: run.base.clone(),
                state: JobState::Queued,
                cancelled: false,
                deleted: false,
                cancel: Arc::clone(&run.cancel),
            });
            m.bytes = m.bytes.saturating_add(run.charge);
        }
        cancel_ids::registry().add(&[&run.id], &run.cancel);
        let weak = Arc::downgrade(state);
        let thread_run = Arc::clone(&run);
        let manager = self.clone();
        let spawned = std::thread::Builder::new()
            .name("tf-response-bg".into())
            .stack_size(8 << 20)
            .spawn(move || job_thread(weak, manager, thread_run));
        if spawned.is_err() {
            cancel_ids::registry().remove(&[&run.id], &run.cancel);
            let mut m = self.lock();
            if let Some(i) = m.jobs.iter().position(|j| j.id == run.id) {
                m.jobs.remove(i);
            }
            m.bytes = m.bytes.saturating_sub(run.charge);
            return Started::Unavailable("the server could not start a thread for it");
        }
        Started::Queued
    }

    fn snapshot(j: &JobEntry) -> Value {
        let mut o = j.base.clone();
        o.insert(
            "status".into(),
            Value::String(if j.cancelled {
                "cancelled".to_string()
            } else {
                j.state.name().to_string()
            }),
        );
        Value::Object(o)
    }

    /// GET's answer for a queued or running response, None when none has
    /// `id` (upstream `Manager.poll`).
    pub fn poll(&self, id: &str, owner: Option<[u8; 32]>) -> Option<Value> {
        let m = self.lock();
        let j = Self::find(&m, id, owner)?;
        Some(Self::snapshot(j))
    }

    /// Whether `id` names a response still queued or running.
    pub fn running(&self, id: &str, owner: Option<[u8; 32]>) -> bool {
        let m = self.lock();
        Self::find(&m, id, owner).is_some()
    }

    /// DELETE of a queued or running response: it stops and its end is not
    /// stored; false when none has `id` (upstream `Manager.forget`).
    pub fn forget(&self, id: &str, owner: Option<[u8; 32]>) -> bool {
        let mut m = self.lock();
        let Some(j) = Self::find_mut(&mut m, id, owner) else {
            return false;
        };
        j.deleted = true;
        j.cancel.ask();
        true
    }

    /// Marks a queued or running background job cancelled for generic
    /// `/v1/requests/{id}/cancel` (upstream `Manager.stopJob`).
    pub fn stop_job(&self, id: &str, owner: Option<[u8; 32]>) -> bool {
        let mut m = self.lock();
        let Some(j) = Self::find_mut(&mut m, id, owner) else {
            return false;
        };
        if !j.cancelled {
            j.cancelled = true;
            j.cancel.ask();
        }
        true
    }

    /// Cancels `id` and waits briefly for its end; the response as it stands
    /// if still running, None if it ended (upstream `Manager.cancel`).
    pub fn cancel(&self, id: &str, owner: Option<[u8; 32]>) -> Option<Value> {
        let mut m = self.lock();
        {
            let j = Self::find_mut(&mut m, id, owner)?;
            if !j.cancelled {
                j.cancelled = true;
                j.cancel.ask();
            }
        }
        let deadline = Instant::now() + Duration::from_millis(CANCEL_WAIT_MS);
        while Self::find(&m, id, owner).is_some() {
            let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                break;
            };
            let (guard, timeout) = self
                .shared
                .ended
                .wait_timeout(m, remaining)
                .unwrap_or_else(|e| e.into_inner());
            m = guard;
            if timeout.timed_out() {
                break;
            }
        }
        Self::find(&m, id, owner).map(Self::snapshot)
    }

    /// The job's end kept (unless deleted), its counts released, and the job
    /// gone from `jobs` (upstream `Manager.end`).
    fn end(&self, srv: &AppState, run: &JobRun, got: Option<Value>) {
        let (cancelled, deleted) = {
            let m = self.lock();
            let Some(j) = m.jobs.iter().find(|j| j.id == run.id) else {
                return;
            };
            (j.cancelled, j.deleted)
        };
        // stored before the job leaves `jobs`, so a poll always finds one of
        // the two
        if !deleted {
            if let Some(final_response) = ending(cancelled, &run.base, got.as_ref()) {
                srv.responses.put_owned(&final_response, &run.added, run.owner);
            }
        }
        {
            let mut m = self.lock();
            if let Some(i) = m.jobs.iter().position(|j| j.id == run.id) {
                m.jobs.remove(i);
            }
            m.bytes = m.bytes.saturating_sub(run.charge);
        }
        self.shared.ended.notify_all();
    }

    /// Drops a job whose thread could not upgrade the server state (the
    /// server is going down): its counts leave and shutdown wakes.
    fn abandon(&self, run: &JobRun) {
        {
            let mut m = self.lock();
            if let Some(i) = m.jobs.iter().position(|j| j.id == run.id) {
                m.jobs.remove(i);
                m.bytes = m.bytes.saturating_sub(run.charge);
            }
        }
        self.shared.ended.notify_all();
    }

    /// Every job stops and is waited for; later starts answer `Closed`
    /// (upstream `Manager.shutdown`).
    pub fn shutdown(&self) {
        let mut m = self.lock();
        m.closed = true;
        for j in &mut m.jobs {
            if !j.cancelled {
                j.cancelled = true;
                j.cancel.ask();
            }
        }
        while !m.jobs.is_empty() {
            m = self
                .shared
                .ended
                .wait(m)
                .unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// One background response: its own copy of the request, run on its own
/// thread through the ordinary whole turn.
struct JobRun {
    id: String,
    owner: Option<[u8; 32]>,
    base: Map<String, Value>,
    added: Vec<Value>,
    request: crate::responses_translate::Request,
    cancel: Arc<cancel_ids::Entry>,
    charge: usize,
    /// The request-gate admission lease held until this response ends
    /// (upstream `responses_background.zig:157 held`); released on drop.
    _held: Option<crate::request_admission::Held>,
}

impl JobRun {
    /// The turn as a whole POST runs it; a refusal becomes the failed
    /// response shape (upstream `Job.work`).
    fn work(&self, state: &AppState) -> Option<Value> {
        let (tools, policy) = match crate::responses::request_tools(&self.request) {
            Ok(t) => t,
            Err(refused) => {
                let payload = crate::errors::wrap_error(crate::errors::error_body(
                    &refused,
                    "messages",
                ));
                return Some(failed(&self.base, &payload));
            }
        };
        match crate::responses::run_turn_whole(
            state,
            &self.request,
            self.base.clone(),
            tools,
            &policy,
            Some(Arc::clone(&self.cancel)),
            self.owner,
        ) {
            Ok(v) => Some(v),
            Err(refused) => {
                let payload = crate::errors::wrap_error(crate::errors::error_body(
                    &refused,
                    "messages",
                ));
                Some(failed(&self.base, &payload))
            }
        }
    }
}

fn job_thread(state: Weak<AppState>, manager: Manager, run: Arc<JobRun>) {
    let Some(srv) = state.upgrade() else {
        cancel_ids::registry().remove(&[&run.id], &run.cancel);
        manager.abandon(&run);
        return;
    };
    let begun = {
        let mut m = srv.background_jobs.lock();
        match m.jobs.iter_mut().find(|j| j.id == run.id) {
            Some(j) => {
                if !j.cancelled {
                    j.state = JobState::InProgress;
                }
                !j.cancelled
            }
            None => false,
        }
    };
    let got = if begun {
        let state_for = Arc::clone(&srv);
        // the engine work is blocking; no async runtime is needed here
        run.work(&state_for)
    } else {
        None
    };
    srv.background_jobs.end(&srv, &run, got);
    cancel_ids::registry().remove(&[&run.id], &run.cancel);
}

fn problem(status: u16, kind: &str, message: &str) -> Response {
    let code = if status == 429 {
        serde_json_json!("background_limit_exceeded")
    } else {
        Value::Null
    };
    (
        StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_REQUEST),
        crate::json_write::PythonJson(serde_json_json!({
            "error": {
                "message": message,
                "type": kind,
                "param": "background",
                "code": code,
            }
        })),
    )
        .into_response()
}

fn admission_refused(refusal: crate::request_admission::Refusal) -> Response {
    let body = serde_json_json!({
        "error": {
            "message": crate::request_admission::message(refusal.reason),
            "type": "rate_limit_error",
            "param": null,
            "code": crate::request_admission::code(refusal.reason),
        }
    });
    (
        StatusCode::TOO_MANY_REQUESTS,
        [
            (header::CONTENT_TYPE, "application/json".to_string()),
            (header::RETRY_AFTER, refusal.retry_after_s.to_string()),
            (header::CONNECTION, "close".to_string()),
        ],
        crate::json_write::PythonJson(body),
    )
        .into_response()
}

/// POST /v1/responses with `background: true`: the queued response at once,
/// its turn on its own thread (upstream `responses_background.zig:292
/// create`).
pub fn create(
    state: &Arc<AppState>,
    body: &Value,
    mut request: crate::responses_translate::Request,
    owner: Option<[u8; 32]>,
) -> Response {
    let mut base = crate::responses::new_base(state, body, &request);
    base.insert("status".into(), Value::String("queued".into()));
    let id = base
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let queued = {
        let mut o = base.clone();
        o.insert("status".into(), Value::String("queued".into()));
        Value::Object(o)
    };
    request.store = false; // the job keeps its end itself, unless deleted
    let charge = serde_json::to_string(&base).map(|s| s.len()).unwrap_or(0)
        + serde_json::to_string(&Value::Array(request.added.clone()))
            .map(|s| s.len())
            .unwrap_or(0)
        + serde_json::to_string(&request.chat)
            .map(|s| s.len())
            .unwrap_or(0);
    let held = match state.acquire_admission(owner) {
        Ok(held) => held,
        Err(refusal) => return admission_refused(refusal),
    };
    let cancel = cancel_ids::Entry::new(owner);
    let run = Arc::new(JobRun {
        id,
        owner,
        base,
        added: request.added.clone(),
        request,
        cancel,
        charge,
        _held: held,
    });
    match state.background_jobs.start(state, run) {
        Started::Queued => (
            StatusCode::OK,
            crate::json_write::PythonJson(queued),
        )
            .into_response(),
        Started::Closed => (
            StatusCode::SERVICE_UNAVAILABLE,
            [
                ("content-type", "application/json"),
                ("retry-after", "30"),
                ("connection", "close"),
            ],
            crate::wait_reason::body(crate::wait_reason::RESTARTING),
        )
            .into_response(),
        Started::Busy(why) => problem(429, "rate_limit_error", &why),
        Started::Unavailable(why) => problem(503, "server_error", why),
    }
}

/// A JSON reply, confined to fixed error parts when `--confidential` is
/// active and the status is an error (upstream `confidential_output.head`).
fn finished(state: &AppState, status: StatusCode, body: Value) -> Response {
    finished_with(
        state,
        crate::confidential_output::active(),
        status,
        body,
    )
}

fn finished_with(
    state: &AppState,
    confidential_active: bool,
    status: StatusCode,
    body: Value,
) -> Response {
    if state.config.confidential
        && confidential_active
        && (status.is_client_error() || status.is_server_error())
    {
        let bytes = crate::json_write::dumps(&body);
        let id = format!("req-{}", crate::confidential_output::next_serial());
        let fixed =
            crate::confidential_output::http_body(status.as_u16(), bytes.as_bytes(), &id);
        return (
            status,
            [(header::CONTENT_TYPE, "application/json")],
            fixed,
        )
            .into_response();
    }
    (status, crate::json_write::PythonJson(body)).into_response()
}

/// POST /v1/responses/{id}/cancel: the cancelled response; again for one
/// already cancelled; 400 for any other end (upstream
/// `responses_background.zig:340 cancel`).
pub async fn cancel(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Response {
    let owner = state.auth.key_digest(&headers);
    if let Some(still) = state.background_jobs.cancel(&id, owner) {
        return (
            StatusCode::OK,
            crate::json_write::PythonJson(still),
        )
            .into_response();
    }
    let Some(kept) = state.responses.get_owned(&id, owner) else {
        return finished(
            &state,
            StatusCode::NOT_FOUND,
            crate::responses::refusal_body(&crate::responses::not_stored(&id), Some("response_id")),
        );
    };
    if !crate::json::truthy_field(&kept, "background") {
        return finished(
            &state,
            StatusCode::BAD_REQUEST,
            crate::responses::refusal_body(
                "only a response created with background: true can be cancelled",
                Some("response_id"),
            ),
        );
    }
    let status = crate::json::str_or(kept.get("status")).to_string();
    if status == "cancelled" {
        return (
            StatusCode::OK,
            crate::json_write::PythonJson(kept),
        )
            .into_response();
    }
    finished(
        &state,
        StatusCode::BAD_REQUEST,
        crate::responses::refusal_body(
            &format!(
                "the response has already ended (status {status}); only a queued or in-progress one can be cancelled"
            ),
            Some("response_id"),
        ),
    )
}

/// POST /v1/requests/{id}/cancel: an admin key's route, or a direct loopback
/// caller's on a server without keys (upstream `cancel_ids.zig:139 post`).
pub async fn cancel_request(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    peer: Option<
        axum::extract::Extension<axum::extract::ConnectInfo<std::net::SocketAddr>>,
    >,
    Path(id): Path<String>,
) -> Response {
    let peer = peer.map(|axum::extract::Extension(axum::extract::ConnectInfo(addr))| {
        addr.ip()
    });
    let keyed = state.auth.enabled();
    let identity = state.auth.match_identity_headers(&headers);
    let matched = identity.is_some();
    let admin = identity
        .as_ref()
        .is_some_and(|(_, _, scopes)| scopes.admin);
    let owner = if keyed {
        identity.as_ref().map(|(_, digest, _)| *digest)
    } else {
        None
    };
    if !cancel_ids::allowed(keyed, matched, admin, peer, &headers) {
        if keyed {
            let body = serde_json_json!({
                "error": {
                    "message": "This API key does not permit this operation",
                    "type": "permission_error",
                    "param": null,
                    "code": "insufficient_scope",
                }
            });
            let mut response = finished(&state, StatusCode::FORBIDDEN, body);
            response
                .headers_mut()
                .insert(header::CONNECTION, "close".parse().unwrap());
            return response;
        }
        return finished(&state, StatusCode::FORBIDDEN, cancel_ids::refusal());
    }
    let hit = state.background_jobs.stop_job(&id, owner)
        || cancel_ids::registry().cancel(&id, owner);
    let (status, body) = cancel_ids::answer_with(&id, hit);
    finished(
        &state,
        StatusCode::from_u16(status).unwrap_or(StatusCode::NOT_FOUND),
        body,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Upstream: `responses_background.zig:379  test "the cancel route names
    /// one response id, and only stream=true asks for a stream"`.
    #[test]
    fn cancel_route_names_one_id_and_only_stream_true_asks_for_a_stream() {
        assert_eq!(cancel_path("/v1/responses/resp_a/cancel"), Some("resp_a"));
        assert_eq!(cancel_path("/responses/resp_b/cancel"), Some("resp_b"));
        for r in [
            "/v1/responses/cancel",
            "/v1/responses//cancel",
            "/v1/responses/a/b/cancel",
            "/v1/responses/a",
        ] {
            assert_eq!(cancel_path(r), None, "{r}");
        }
        assert!(stream_asked("/v1/responses/r?stream=true&starting_after=3"));
        assert!(stream_asked("/v1/responses/r?include=x&stream=1"));
        for p in [
            "/v1/responses/r",
            "/v1/responses/r?stream=false",
            "/v1/responses/r?streams=true",
        ] {
            assert!(!stream_asked(p), "{p}");
        }
    }


    use crate::state::AppState;
    use axum::body::Body;
    use axum::http::Request as HttpRequest;
    use std::collections::HashSet;
    use std::sync::atomic::AtomicU32;
    use std::sync::Arc;
    use tensorfold_engine::engine::{Info, Memory, Status};
    use tensorfold_engine::{Event, EventSink, Reason, Stats};
    use tower::util::ServiceExt;

    struct FakeState {
        slow_ms: u64,
        seen: Mutex<Vec<(usize, u32)>>,
        cancelled: Mutex<HashSet<u64>>,
        emitted: AtomicU32,
    }

    struct FakeEngine {
        state: Arc<FakeState>,
    }

    impl tensorfold_engine::Engine for FakeEngine {
        fn info(&self) -> Info {
            Info {
                name: "fake".into(),
                text_generation: true,
                context_window: 0,
                ..Info::default()
            }
        }
        fn submit(
            &self,
            id: tensorfold_engine::Id,
            request: Box<tensorfold_engine::request::Request<'static>>,
            mut sink: Box<dyn EventSink + Send>,
        ) -> Result<(), tensorfold_engine::SubmitError> {
            self.state
                .seen
                .lock()
                .unwrap()
                .push((request.prompt.len(), request.max_tokens));
            let state = Arc::clone(&self.state);
            std::thread::spawn(move || {
                sink.event(id, Event::Prefilled(0));
                if state.slow_ms == 0 {
                    let tokens: Vec<u32> = b"ok".iter().map(|b| u32::from(*b)).collect();
                    sink.event(id, Event::Tokens(&tokens));
                    sink.event(
                        id,
                        Event::Finished(tensorfold_engine::event::Finished {
                            reason: Reason::Stop,
                            stats: Stats::default(),
                            message: String::new(),
                            failure_code: None,
                        }),
                    );
                    return;
                }
                for _ in 0..500 {
                    if state.cancelled.lock().unwrap().contains(&id) {
                        sink.event(
                            id,
                            Event::Finished(tensorfold_engine::event::Finished {
                                reason: Reason::Cancelled,
                                stats: Stats::default(),
                                message: String::new(),
                                failure_code: None,
                            }),
                        );
                        return;
                    }
                    sink.event(id, Event::Tokens(&[u32::from(b'a')]));
                    state.emitted.fetch_add(1, std::sync::atomic::Ordering::Release);
                    std::thread::sleep(std::time::Duration::from_millis(state.slow_ms));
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
            });
            Ok(())
        }
        fn cancel(&self, id: tensorfold_engine::Id) {
            self.state.cancelled.lock().unwrap().insert(id);
        }
        fn status(&self, _stream_tokens: &mut [u32]) -> Status {
            Status::default()
        }
        fn memory(&self, _reset_peak: bool) -> Option<Memory> {
            None
        }
    }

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

    fn state_with(slow_ms: u64, keys: &[String]) -> (Arc<AppState>, Arc<FakeState>) {
        let tokenizer = byte_tokenizer();
        let dir = std::env::temp_dir().join(format!(
            "tf-bg-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("chat_template.jinja"),
            "{% for m in messages %}[{{ m['role'] }}]{{ m['content'] }}{% endfor %}",
        )
        .unwrap();
        let template = tensorfold_core::ChatTemplate::open(&dir).unwrap();
        let text = Arc::new(crate::Text::read(tokenizer, template, vec![301]));
        let fake = Arc::new(FakeState {
            slow_ms,
            seen: Mutex::new(Vec::new()),
            cancelled: Mutex::new(HashSet::new()),
            emitted: AtomicU32::new(0),
        });
        let engine = Arc::new(FakeEngine {
            state: Arc::clone(&fake),
        });
        let mut config = crate::Config::new("m".into());
        config.enable_thinking = false;
        config.use_drafts = false;
        let mut st = AppState::new(config).with_engine(engine, text);
        if !keys.is_empty() {
            let auth = crate::auth::Auth::init(keys, "", None, false).expect("auth");
            st = st.with_auth(auth);
        }
        (Arc::new(st), fake)
    }

    async fn call(
        state: &Arc<AppState>,
        method: &str,
        path: &str,
        body: Option<&str>,
        key: Option<&str>,
    ) -> (StatusCode, Value) {
        let app = crate::routes::router(Arc::clone(state));
        let mut builder = HttpRequest::builder()
            .method(method)
            .uri(path)
            .extension(axum::extract::ConnectInfo(
                std::net::SocketAddr::from(([127, 0, 0, 1], 0)),
            ));
        if body.is_some() {
            builder = builder.header("content-type", "application/json");
        }
        if let Some(k) = key {
            builder = builder.header("x-api-key", k);
        }
        let response = app
            .oneshot(
                builder
                    .body(Body::from(body.unwrap_or("").to_string()))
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

    async fn wait_status(
        state: &Arc<AppState>,
        id: &str,
        want: &str,
        key: Option<&str>,
    ) -> Value {
        for _ in 0..500 {
            let (_, body) = call(state, "GET", &format!("/v1/responses/{id}"), None, key).await;
            let status = body.get("status").and_then(Value::as_str).unwrap_or("");
            if status == want {
                return body;
            }
            if ["completed", "incomplete", "failed", "cancelled"].contains(&status) {
                panic!("background response ended {status}, wanted {want}: {body}");
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        panic!("background response {id} did not reach {want}");
    }

    /// Port-added: background queued at once, then completed with the reply
    /// the same request gets in the foreground (upstream
    /// responses_background_test.zig:176).
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn background_responses_queued_at_once_then_completed_like_the_foreground() {
        let (state, _fake) = state_with(0, &[]);
        let fields = r#""model":"m","input":"hello","max_output_tokens":8,"temperature":1,"seed":7"#;
        let (status, created) = call(
            &state,
            "POST",
            "/v1/responses",
            Some(&format!("{{{fields},\"background\":true}}")),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(created["status"], "queued");
        assert_eq!(created["background"], true);
        assert_eq!(created["output"].as_array().unwrap().len(), 0);
        let id = created["id"].as_str().unwrap().to_string();
        assert!(id.starts_with("resp_") && id.len() == "resp_".len() + 32);
        let done = wait_status(&state, &id, "completed", None).await;
        assert_eq!(done["id"], id);
        assert!(done.get("completed_at").is_some());
        let (_, plain) = call(
            &state,
            "POST",
            "/v1/responses",
            Some(&format!("{{{fields}}}")),
            None,
        )
        .await;
        assert_eq!(plain["background"], false);
        let text = |v: &Value| {
            v["output"][0]["content"][0]["text"]
                .as_str()
                .unwrap_or("")
                .to_string()
        };
        assert_eq!(text(&plain), "ok");
        assert_eq!(text(&done), text(&plain));
    }

    /// Port-added: polled in progress, cancelled with its text so far, a
    /// second cancel answers the same, and DELETE keeps nothing (upstream
    /// responses_background_test.zig:216, :310).
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn background_responses_in_progress_cancel_delete_and_request_cancel() {
        let (state, fake) = state_with(2, &[]);
        let long = r#"{"model":"m","input":"hi","background":true,"max_output_tokens":100000}"#;
        let (_, created) = call(&state, "POST", "/v1/responses", Some(long), None).await;
        let id = created["id"].as_str().unwrap().to_string();
        for _ in 0..500 {
            if fake.emitted.load(std::sync::atomic::Ordering::Acquire) >= 1 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        let live = wait_status(&state, &id, "in_progress", None).await;
        assert_eq!(live["id"], id);
        let (status, cancelled) = call(
            &state,
            "POST",
            &format!("/v1/responses/{id}/cancel"),
            Some(""),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(cancelled["status"], "cancelled");
        assert!(cancelled.get("completed_at").is_none());
        let so_far = cancelled["output"][0]["content"][0]["text"]
            .as_str()
            .unwrap_or("")
            .to_string();
        assert!(so_far.starts_with('a'));
        let (status, again) = call(
            &state,
            "POST",
            &format!("/responses/{id}/cancel"),
            Some("{}"),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(again["status"], "cancelled");
        assert_eq!(
            again["output"][0]["content"][0]["text"]
                .as_str()
                .unwrap_or(""),
            so_far
        );

        // the request-id cancel route takes the same resp_ id
        let (_, first) = call(&state, "POST", "/v1/responses", Some(long), None).await;
        let first_id = first["id"].as_str().unwrap().to_string();
        let (status, _) = call(
            &state,
            "POST",
            &format!("/v1/requests/{first_id}/cancel"),
            Some(""),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let ended = wait_status(&state, &first_id, "cancelled", None).await;
        assert_eq!(ended["status"], "cancelled");
        // a completed background response and a plain stored one cannot be cancelled
        let (_, short) = call(
            &state,
            "POST",
            "/v1/responses",
            Some(r#"{"model":"m","input":"x","background":true,"max_output_tokens":4}"#),
            None,
        )
        .await;
        let short_id = short["id"].as_str().unwrap().to_string();
        let _ = wait_status(&state, &short_id, "completed", None).await;
        let (status, _) = call(
            &state,
            "POST",
            &format!("/v1/responses/{short_id}/cancel"),
            Some(""),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let (_, plain) = call(
            &state,
            "POST",
            "/v1/responses",
            Some(r#"{"model":"m","input":"x","max_output_tokens":3}"#),
            None,
        )
        .await;
        let plain_id = plain["id"].as_str().unwrap();
        let (status, _) = call(
            &state,
            "POST",
            &format!("/v1/responses/{plain_id}/cancel"),
            Some(""),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        // DELETE stops a running response and keeps nothing of it
        let (_, second) = call(&state, "POST", "/v1/responses", Some(long), None).await;
        let second_id = second["id"].as_str().unwrap().to_string();
        let (status, deleted) = call(
            &state,
            "DELETE",
            &format!("/v1/responses/{second_id}"),
            None,
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(deleted["deleted"], true);
        let (status, _) = call(
            &state,
            "GET",
            &format!("/v1/responses/{second_id}"),
            None,
            None,
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        for _ in 0..500 {
            if !state.background_jobs.running(&second_id, None) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        let (status, _) = call(
            &state,
            "GET",
            &format!("/v1/responses/{second_id}"),
            None,
            None,
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
    }

    /// Port-added: background jobs keep their creating key while running and
    /// after cancellation (upstream responses_background_test.zig:126).
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn background_responses_keep_their_creating_key() {
        let keys = vec!["sk-one".to_string(), "sk-two".to_string()];
        let (state, fake) = state_with(2, &keys);
        let long = r#"{"model":"m","input":"hi","background":true,"max_output_tokens":100000}"#;
        let (status, created) = call(
            &state,
            "POST",
            "/v1/responses",
            Some(long),
            Some("sk-one"),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let id = created["id"].as_str().unwrap().to_string();
        for _ in 0..500 {
            if fake.emitted.load(std::sync::atomic::Ordering::Acquire) >= 1 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        let (status, _) =
            call(&state, "GET", &format!("/v1/responses/{id}"), None, None).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        let foreign = Some("sk-two");
        let (status, _) =
            call(&state, "GET", &format!("/v1/responses/{id}"), None, foreign).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        let (status, _) =
            call(&state, "DELETE", &format!("/v1/responses/{id}"), None, foreign).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        let (status, _) = call(
            &state,
            "POST",
            &format!("/v1/responses/{id}/cancel"),
            Some(""),
            foreign,
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        let (status, _) = call(
            &state,
            "POST",
            &format!("/v1/requests/{id}/cancel"),
            Some(""),
            foreign,
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        let (status, _) = call(
            &state,
            "GET",
            &format!("/v1/responses/{id}"),
            None,
            Some("sk-one"),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let (status, cancelled) = call(
            &state,
            "POST",
            &format!("/v1/responses/{id}/cancel"),
            Some(""),
            Some("sk-one"),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(cancelled["status"], "cancelled");
        for _ in 0..500 {
            if !state.background_jobs.running(&id, state.auth.key_digest(&{
                let mut h = HeaderMap::new();
                h.insert("x-api-key", "sk-one".parse().unwrap());
                h
            })) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        let (status, _) =
            call(&state, "GET", &format!("/v1/responses/{id}"), None, Some("sk-two")).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        let (status, _) =
            call(&state, "GET", &format!("/v1/responses/{id}"), None, None).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        let (status, _) = call(
            &state,
            "DELETE",
            &format!("/v1/responses/{id}"),
            None,
            Some("sk-one"),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
    }

    /// Port-added: refusals name the field, and the limits answer 429 before
    /// any work starts (upstream responses_background_test.zig:357).
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn background_responses_refusals_and_limits_answer_429() {
        let (state, fake) = state_with(2, &[]);
        for body in [
            r#"{"input":"x","background":1}"#,
            r#"{"input":"x","background":true,"store":false}"#,
            r#"{"input":"x","background":true,"stream":true}"#,
        ] {
            let (status, _) = call(&state, "POST", "/v1/responses", Some(body), None).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        }
        assert_eq!(fake.seen.lock().unwrap().len(), 0);
        state.background_jobs.set_limits(Limits {
            jobs: 2,
            per_key: 1,
            bytes: 256 << 20,
        });
        let long = r#"{"model":"m","input":"hi","background":true,"max_output_tokens":100000}"#;
        let (_, one) = call(&state, "POST", "/v1/responses", Some(long), None).await;
        assert_eq!(one["status"], "queued");
        let (status, two) = call(&state, "POST", "/v1/responses", Some(long), None).await;
        assert_eq!(status, StatusCode::OK);
        let (status, three) = call(&state, "POST", "/v1/responses", Some(long), None).await;
        assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(three["error"]["code"], "background_limit_exceeded");
        state.background_jobs.set_limits(Limits {
            jobs: 64,
            per_key: 16,
            bytes: 1,
        });
        let (status, _) = call(&state, "POST", "/v1/responses", Some(long), None).await;
        assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
        let _ = two;
    }

    /// Port-added: background responses acquire and hold the opt-in
    /// admission lease until the job ends, returning 429 with the
    /// admission code when the cap is full (upstream request_gate.Held
    /// handoff to responses_background).
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn background_responses_hold_an_admission_lease_until_they_end() {
        let (mut state, fake) = state_with(2, &[]);
        Arc::get_mut(&mut state).unwrap().config.admission = crate::request_admission::Limits {
            max_inflight: 1,
            ..Default::default()
        };
        let long = r#"{"model":"m","input":"hi","background":true,"max_output_tokens":100000}"#;
        let (status, first) = call(&state, "POST", "/v1/responses", Some(long), None).await;
        assert_eq!(status, StatusCode::OK);
        let first_id = first["id"].as_str().unwrap().to_string();
        for _ in 0..500 {
            if fake.emitted.load(std::sync::atomic::Ordering::Acquire) >= 1 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert_eq!(state.admission.snapshot().inflight, 1);
        let (status, refused) = call(&state, "POST", "/v1/responses", Some(long), None).await;
        assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(refused["error"]["code"], "max_inflight_exceeded");
        assert_eq!(refused["error"]["type"], "rate_limit_error");
        let (status, _) = call(
            &state,
            "POST",
            &format!("/v1/responses/{first_id}/cancel"),
            Some(""),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        for _ in 0..500 {
            if !state.background_jobs.running(&first_id, None) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        for _ in 0..500 {
            if state.admission.snapshot().inflight == 0 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert_eq!(state.admission.snapshot().inflight, 0);
        let (status, again) = call(&state, "POST", "/v1/responses", Some(long), None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(again["status"], "queued");
    }

    /// Port-added: a foreground chat completion registers its public id
    /// while it runs, `/v1/requests/{id}/cancel` asks it, and the name
    /// leaves the registry when the reply ends.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn foreground_chat_request_id_is_in_the_cancel_registry_and_cancellable() {
        let (state, _fake) = state_with(2, &[]);
        let long = r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"max_tokens":100000}"#;
        let app = crate::routes::router(Arc::clone(&state));
        let request = HttpRequest::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .extension(axum::extract::ConnectInfo(std::net::SocketAddr::from((
                [127, 0, 0, 1],
                0,
            ))))
            .body(Body::from(long))
            .unwrap();
        let task = tokio::spawn(async move {
            let response = app.oneshot(request).await.unwrap();
            let status = response.status();
            let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            (status, bytes)
        });
        let mut id: Option<String> = None;
        for _ in 0..1000 {
            if let Some(found) = cancel_ids::registry()
                .held()
                .into_iter()
                .find(|name| name.starts_with("chatcmpl-"))
            {
                id = Some(found);
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(2)).await;
        }
        let id = id.expect("the foreground chatcmpl id is registered while it runs");
        let (status, body) = call(
            &state,
            "POST",
            &format!("/v1/requests/{id}/cancel"),
            Some(""),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["cancelled"], true);
        let (status, bytes) = task.await.unwrap();
        assert_eq!(status, StatusCode::OK);
        let reply: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(reply["choices"][0]["message"]["role"], "assistant");
        for _ in 0..500 {
            if !cancel_ids::registry().held().contains(&id) {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(2)).await;
        }
        assert!(!cancel_ids::registry().held().contains(&id));
    }

    /// Port-added: the generic cancel route admits only admin keys when
    /// keys are on, direct loopback without keys, and confines its refusal
    /// under --confidential (upstream cancel_ids.zig:170).
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn cancel_route_enforces_admin_scope_loopback_and_confidential_body() {
        // keyed server with a scoped admin key and an inference key
        let dir = std::env::temp_dir().join(format!(
            "tf-cancel-auth-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let key_file = dir.join("keys");
        std::fs::write(&key_file, "ops[admin]: admin-secret\napp[inference]: infer-secret\n").unwrap();
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&key_file, std::fs::Permissions::from_mode(0o600)).unwrap();
        }
        let (mut state, _fake) = state_with(0, &[]);
        let auth = crate::auth::Auth::init(&[], "", Some(&key_file), false).expect("auth");
        Arc::get_mut(&mut state).unwrap().auth = auth;
        let id = "cmpl-cancel-auth";
        let admin = cancel_ids::Registration::new(&[id], Some([1; 32]));
        let (status, _) = call(
            &state,
            "POST",
            &format!("/v1/requests/{id}/cancel"),
            Some("{}"),
            Some("infer-secret"),
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        let (status, body) = call(
            &state,
            "POST",
            &format!("/v1/requests/{id}/cancel"),
            Some("{}"),
            Some("admin-secret"),
        )
        .await;
        if status != StatusCode::OK {
            // the key digest differs from the test registration's owner;
            // the admin gate still passed, so the answer is the not-found shape
            assert_eq!(status, StatusCode::NOT_FOUND);
            assert_eq!(body["error"]["code"], "request_not_found");
        }
        drop(admin);

        // keyless: a non-loopback peer is refused loopback_only
        let (state, _fake) = state_with(0, &[]);
        let app = crate::routes::router(Arc::clone(&state));
        let request = HttpRequest::builder()
            .method("POST")
            .uri("/v1/requests/chatcmpl-peer/cancel")
            .extension(axum::extract::ConnectInfo(
                std::net::SocketAddr::from(([10, 1, 2, 3], 0)),
            ))
            .body(Body::from("{}"))
            .unwrap();
        let response = app.oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::FORBIDDEN);
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["error"]["code"], "loopback_only");

        // confidential confines the refusal body to fixed parts
        let (mut state, _fake) = state_with(0, &[]);
        let st = Arc::get_mut(&mut state).unwrap();
        st.config.confidential = true;
        let response = finished_with(
            &state,
            true,
            StatusCode::NOT_FOUND,
            cancel_ids::answer_with("chatcmpl-none", false).1,
        );
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["error"]["code"], "request_not_found");
        assert_eq!(
            body["error"]["message"],
            crate::confidential_output::REFUSED_MESSAGE
        );
        assert!(body["error"]["request_id"].as_str().is_some());
        // the unconfined server keeps the route's own wording
        let response = crate::routes::router(Arc::clone(&state))
            .oneshot(
                HttpRequest::builder()
                    .method("POST")
                    .uri("/v1/requests/chatcmpl-none/cancel")
                    .extension(axum::extract::ConnectInfo(
                        std::net::SocketAddr::from(([127, 0, 0, 1], 0)),
                    ))
                    .body(Body::from("{}"))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["error"]["code"], "request_not_found");
        assert_eq!(
            body["error"]["message"],
            "no running or queued request has the id chatcmpl-none"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Port-added: the failed and cancelled response shapes.
    #[test]
    fn failed_and_cancelled_response_shapes_follow_upstream() {
        let base = json!({"id": "resp_1", "background": true, "completed_at": 123});
        let base = base.as_object().unwrap();
        let own = failed(
            base,
            &json!({"error": {"type": "invalid_request_error", "message": "bad field"}}),
        );
        assert_eq!(own["status"], "failed");
        assert_eq!(own["error"]["code"], "invalid_prompt");
        assert_eq!(own["error"]["message"], "bad field");
        let other = failed(base, &Value::Null);
        assert_eq!(other["error"]["code"], "server_error");
        assert_eq!(
            other["error"]["message"],
            "the background response ended without a reply"
        );
        let got = json!({"id": "resp_1", "status": "completed", "completed_at": 9});
        let cancelled = ending(true, base, Some(&got)).unwrap();
        assert_eq!(cancelled["status"], "cancelled");
        assert!(cancelled.get("completed_at").is_none());
        assert!(cancelled["error"].is_null());
        assert!(cancelled["incomplete_details"].is_null());
        let snap = snapshot(base, "in_progress", false);
        assert_eq!(snap["status"], "in_progress");
        let snap = snapshot(base, "in_progress", true);
        assert_eq!(snap["status"], "cancelled");
        assert_eq!(Limits::default().jobs, 64);
        assert_eq!(CANCEL_WAIT_MS, 2000);
    }
}
