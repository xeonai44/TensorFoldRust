//! POST /v1/prompt_cache/flush: full by default, or retain the newest states
//! after active requests end.
//!
//! Port of `zig/src/server/cache_flush.zig` (108 lines): the flush ask over
//! the engine's `imprint` seam, the route's permission rule (an admin key, or
//! a direct loopback caller), retain parsing and the 200/400/403/501/503
//! replies.

use crate::state::AppState;
use axum::extract::{ConnectInfo, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Extension;
use serde_json::{json, Value};
use std::sync::Arc;
use tensorfold_engine::Engine;
use tensorfold_lanes::rows_ask::{Ask, Op, Queued};

/// Upstream: `cache_flush.zig:14  pub const path`.
pub const PATH: &str = "/v1/prompt_cache/flush";
/// The engine answers once the requests in flight have ended; a long reply
/// can hold it this long.
///
/// Upstream: `cache_flush.zig:17  pub const wait_ms`.
pub const WAIT_MS: u32 = 10 * 60 * 1000;

/// Upstream: `cache_flush.zig:19  pub const Reply`.
#[derive(Clone, Debug, PartialEq)]
pub struct Reply {
    pub status: u16,
    pub body: Value,
}

/// The flush asked of `engine` and waited for: 200 with what it dropped, 501
/// where no store keeps states, else 503.
///
/// Upstream: `cache_flush.zig:22  pub fn answer`.
pub fn answer(engine: &dyn Engine, ms: u32) -> Reply {
    answer_retaining(engine, ms, 0)
}

/// A full flush at `retain == 0`; otherwise retain that many newest complete
/// states on the store's existing clock.
///
/// Upstream: `cache_flush.zig:28  pub fn answerRetaining`.
pub fn answer_retaining(engine: &dyn Engine, ms: u32, retain: u32) -> Reply {
    let mut ask = Ask::new(Op::Flush);
    ask.retain = retain;
    let queued = Queued::new(ask);
    let t0 = crate::clock::now_ns();
    if !engine.imprint(Box::new(queued.clone())) {
        return Reply {
            status: 501,
            body: failure(
                "this engine keeps no prompt states it can drop",
                "invalid_request_error",
                "not_supported",
            ),
        };
    }
    if !queued.wait(ms) {
        let withdrawn = queued.withdraw(); // not yet taken: it never runs, and admissions go on at once
        if withdrawn || !queued.wait(ms) {
            crate::log::line(&format!(
                "prompt cache flush: the engine did not answer in {} s",
                ms / 1000
            ));
            let why = if withdrawn {
                "the requests in flight did not end in time: the flush was withdrawn and nothing was dropped"
            } else {
                "the engine did not finish the flush in time"
            };
            return Reply {
                status: 503,
                body: failure(why, "server_error", "timeout"),
            };
        }
    }
    let (dropped, ram_freed, freed, disk) = {
        let a = queued.lock();
        (a.dropped, a.ram_freed, a.freed, a.disk)
    };
    let waited = (crate::clock::now_ns() - t0) as f64 / 1e9;
    Reply {
        status: 200,
        body: json!({
            "object": "prompt_cache.flush",
            "states": dropped,
            "ram_bytes": ram_freed,
            "disk_bytes": freed,
            "disk": disk,
            "waited_seconds": waited,
        }),
    }
}

/// Upstream: `cache_flush.zig:59  fn failure`.
pub fn failure(message: &str, kind: &str, code: &str) -> Value {
    json!({
        "error": {
            "message": message,
            "type": kind,
            "code": code,
        }
    })
}

/// Why a retain field was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RetainError {
    InvalidRetain,
}

/// `retain` from the raw body: absent, unreadable or non-object bodies keep
/// the old full flush; a present non-u32 value is refused.
///
/// Upstream: `cache_flush.zig:78  fn retainFromBody`.
pub fn retain_from_body(raw: &[u8]) -> Result<u32, RetainError> {
    if raw.is_empty() {
        return Ok(0);
    }
    let Ok(parsed) = serde_json::from_slice::<Value>(raw) else {
        return Ok(0); // a body without usable retain JSON remains the old full flush
    };
    let Some(body) = parsed.as_object() else {
        return Ok(0);
    };
    let Some(field) = body.get("retain") else {
        return Ok(0);
    };
    let n = match field {
        Value::Number(n) => n
            .as_i64()
            .map(i128::from)
            .or_else(|| n.as_u64().map(i128::from)),
        _ => None,
    };
    match n {
        Some(v) if (0..=i128::from(u32::MAX)).contains(&v) => Ok(v as u32),
        _ => Err(RetainError::InvalidRetain),
    }
}

/// POST /v1/prompt_cache/flush under the request cancel route's rule: an
/// admin key, or a direct loopback caller.
///
/// Upstream: `cache_flush.zig:92  pub fn post`.
pub async fn post(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    peer: Option<Extension<ConnectInfo<std::net::SocketAddr>>>,
    body: axum::body::Bytes,
) -> Response {
    let peer = peer.map(|Extension(ConnectInfo(addr))| addr.ip());
    let keyed = state.auth.enabled();
    let identity = state.auth.match_identity_headers(&headers);
    let matched = identity.is_some();
    let admin = identity
        .as_ref()
        .is_some_and(|(_, _, scopes)| scopes.admin);
    if !crate::cancel_ids::allowed(keyed, matched, admin, peer, &headers) {
        if keyed {
            return crate::request_gate::deny_response(crate::auth_scope::Denial::Route);
        }
        let body = failure(
            "without API keys, only a direct loopback caller may flush the prompt cache",
            "permission_error",
            "loopback_only",
        );
        return (
            StatusCode::FORBIDDEN,
            crate::json_write::PythonJson(body),
        )
            .into_response();
    }
    // --idle-unload: a resident engine is not parked under the flush; a
    // parked one is not loaded for it.
    let idle = state.idle_manager();
    if let Some(m) = &idle {
        m.begin();
    }
    let answer = (|| -> Response {
        if let Some(m) = &idle {
            if m.is_parked() {
                let message = "the model is unloaded: no state is in RAM, and those on disk stay until a flush while it is loaded";
                return (
                    StatusCode::SERVICE_UNAVAILABLE,
                    crate::json_write::PythonJson(failure(
                        message,
                        "server_error",
                        "model_unloaded",
                    )),
                )
                    .into_response();
            }
        }
        let retain = match retain_from_body(&body) {
            Ok(retain) => retain,
            Err(RetainError::InvalidRetain) => {
                return (
                    StatusCode::BAD_REQUEST,
                    crate::json_write::PythonJson(failure(
                        "retain must be a nonnegative 32-bit integer",
                        "invalid_request_error",
                        "invalid_request_error",
                    )),
                )
                    .into_response();
            }
        };
        let reply = match state.engine.as_deref() {
            Some(engine) => answer_retaining(engine, WAIT_MS, retain),
            None => Reply {
                status: 501,
                body: failure(
                    "this engine keeps no prompt states it can drop",
                    "invalid_request_error",
                    "not_supported",
                ),
            },
        };
        (
            StatusCode::from_u16(reply.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
            crate::json_write::PythonJson(reply.body),
        )
            .into_response()
    })();
    if let Some(m) = &idle {
        m.end();
    }
    answer
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    use std::sync::Mutex;
    use tensorfold_engine::{EventSink, Id, Info, Memory, Request, Status, SubmitError};
    use tower::ServiceExt;

    /// An engine whose flush answers at once with fixed counts, or (`answers`
    /// false) holds the ask as long requests would.
    struct FakeEngine {
        asks: AtomicU32,
        answers: AtomicBool,
        takes: AtomicBool,
        held: Mutex<Option<Queued>>,
        retain_seen: AtomicU32,
    }

    impl FakeEngine {
        fn new() -> Arc<FakeEngine> {
            Arc::new(FakeEngine {
                asks: AtomicU32::new(0),
                answers: AtomicBool::new(true),
                takes: AtomicBool::new(false),
                held: Mutex::new(None),
                retain_seen: AtomicU32::new(0),
            })
        }
    }

    impl Engine for FakeEngine {
        fn info(&self) -> Info {
            Info::default()
        }

        fn submit(
            &self,
            _id: Id,
            _request: Box<Request<'static>>,
            _sink: Box<dyn EventSink + Send>,
        ) -> Result<(), SubmitError> {
            Err(SubmitError::Busy)
        }

        fn cancel(&self, _id: Id) {}

        fn status(&self, _stream_tokens: &mut [u32]) -> Status {
            Status::default()
        }

        fn memory(&self, _reset_peak: bool) -> Option<Memory> {
            None
        }

        fn imprint(&self, ask: Box<dyn std::any::Any + Send + Sync>) -> bool {
            let Ok(queued) = ask.downcast::<Queued>() else {
                return false;
            };
            self.asks.fetch_add(1, Ordering::AcqRel);
            let mut a = queued.lock();
            self.retain_seen.store(a.retain, Ordering::Release);
            if !self.answers.load(Ordering::Acquire) {
                if self.takes.load(Ordering::Acquire) {
                    // Claim::Taken
                    a.claim.store(1, Ordering::Release);
                }
                *self.held.lock().unwrap() = Some((*queued).clone());
                return true;
            }
            a.dropped = 3;
            a.ram_freed = 4096;
            a.freed = 512;
            a.disk = true;
            a.done.store(true, Ordering::Release);
            true
        }
    }

    /// An engine with no imprint slot at all.
    struct BareEngine;
    impl Engine for BareEngine {
        fn info(&self) -> Info {
            Info::default()
        }
        fn submit(
            &self,
            _id: Id,
            _request: Box<Request<'static>>,
            _sink: Box<dyn EventSink + Send>,
        ) -> Result<(), SubmitError> {
            Err(SubmitError::Busy)
        }
        fn cancel(&self, _id: Id) {}
        fn status(&self, _stream_tokens: &mut [u32]) -> Status {
            Status::default()
        }
        fn memory(&self, _reset_peak: bool) -> Option<Memory> {
            None
        }
    }

    fn code(body: &Value) -> &str {
        body["error"]["code"].as_str().unwrap_or("")
    }

    fn state_with(engine: Arc<dyn Engine>, auth: Option<crate::auth::Auth>) -> Arc<AppState> {
        let mut state = AppState::new(crate::Config::new("m".into()));
        state.engine = Some(engine);
        if let Some(auth) = auth {
            state = state.with_auth(auth);
        }
        Arc::new(state)
    }

    async fn call(
        state: &Arc<AppState>,
        peer: Option<std::net::SocketAddr>,
        key: Option<&str>,
        headers: &[(&str, &str)],
        body: &str,
    ) -> (StatusCode, Value) {
        let app = crate::routes::router(Arc::clone(state));
        let mut builder = axum::http::Request::builder()
            .method("POST")
            .uri(PATH)
            .header("content-type", "application/json");
        for (name, value) in headers {
            builder = builder.header(*name, *value);
        }
        if let Some(key) = key {
            builder = builder.header("authorization", format!("Bearer {key}"));
        }
        if let Some(peer) = peer {
            builder = builder.extension(extension(peer));
        }
        let response = app
            .oneshot(builder.body(axum::body::Body::from(body.to_string())).unwrap())
            .await
            .unwrap();
        let status = response.status();
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let json = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
        (status, json)
    }

    fn extension(peer: std::net::SocketAddr) -> axum::extract::ConnectInfo<std::net::SocketAddr> {
        axum::extract::ConnectInfo(peer)
    }

    /// Mirrors `cache_flush_test.zig:78  test "security: prompt cache flush: a keyless server answers only a direct loopback caller"`.
    #[tokio::test]
    async fn security_prompt_cache_flush_a_keyless_server_answers_only_a_direct_loopback_caller() {
        let engine = FakeEngine::new();
        let state = state_with(Arc::clone(&engine) as Arc<dyn Engine>, None);
        for peer in ["10.1.2.3:1", "172.16.0.7:1", "[2001:db8::1]:1", "0.0.0.0:1"] {
            let addr: std::net::SocketAddr = peer.parse().unwrap();
            let (status, body) = call(&state, Some(addr), None, &[], "{}").await;
            assert_eq!(status, StatusCode::FORBIDDEN);
            assert_eq!(code(&body), "loopback_only");
        }
        let (status, body) = call(&state, None, None, &[], "{}").await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert_eq!(code(&body), "loopback_only");
        for name in [
            "Forwarded",
            "X-Forwarded-For",
            "x-real-ip",
            "Via",
            "CF-Connecting-IP",
            "True-Client-IP",
            "X-Forwarded-Host",
        ] {
            let addr: std::net::SocketAddr = "127.0.0.1:1".parse().unwrap();
            let (status, body) =
                call(&state, Some(addr), None, &[(name, "127.0.0.1")], "{}").await;
            assert_eq!(status, StatusCode::FORBIDDEN);
            assert_eq!(code(&body), "loopback_only");
        }
        assert_eq!(engine.asks.load(Ordering::Acquire), 0);
        for peer in [
            "127.0.0.1:1",
            "127.8.9.10:1",
            "[::1]:1",
            "[::ffff:7f00:1]:1",
        ] {
            let addr: std::net::SocketAddr = peer.parse().unwrap();
            let (status, body) = call(&state, Some(addr), None, &[], "{}").await;
            assert_eq!(status, StatusCode::OK);
            assert_eq!(body["object"], "prompt_cache.flush");
            assert_eq!(body["states"], 3);
            assert_eq!(body["ram_bytes"], 4096);
            assert_eq!(body["disk_bytes"], 512);
            assert_eq!(body["disk"], true);
            assert!(body.get("waited_seconds").is_some());
        }
        assert_eq!(engine.asks.load(Ordering::Acquire), 4);
    }

    /// Mirrors `cache_flush_test.zig:118  test "security: prompt cache flush: with API keys the route checks the matched key's admin scope itself"`.
    #[cfg(unix)]
    #[tokio::test]
    async fn security_prompt_cache_flush_with_api_keys_the_route_checks_the_matched_keys_admin_scope_itself() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!(
            "tf-flush-keys-{}-{}",
            std::process::id(),
            crate::clock::now_ns()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("keys.txt");
        std::fs::write(
            &file,
            "infer[inference]: sk-infer\nread[read]: sk-read\nboth[inference,read]: sk-both\nops[admin]: sk-ops\n",
        )
        .unwrap();
        std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o600)).unwrap();
        let auth = crate::auth::Auth::init(&[], "", Some(&file), false).unwrap();
        let engine = FakeEngine::new();
        let state = state_with(Arc::clone(&engine) as Arc<dyn Engine>, Some(auth));
        for key in ["sk-infer", "sk-read", "sk-both"] {
            let (status, body) = call(
                &state,
                Some("127.0.0.1:1".parse().unwrap()),
                Some(key),
                &[],
                "{}",
            )
            .await;
            assert_eq!(status, StatusCode::FORBIDDEN, "{key}");
            assert_eq!(code(&body), "insufficient_scope", "{key}");
        }
        let (status, body) = call(
            &state,
            Some("127.0.0.1:1".parse().unwrap()),
            None,
            &[],
            "{}",
        )
        .await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        let _ = body;
        assert_eq!(engine.asks.load(Ordering::Acquire), 0);
        let (status, body) = call(
            &state,
            Some("10.1.2.3:1".parse().unwrap()),
            Some("sk-ops"),
            &[("x-forwarded-for", "10.9.9.9")],
            "{}",
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["object"], "prompt_cache.flush");
        assert_eq!(engine.asks.load(Ordering::Acquire), 1);
    }

    /// Mirrors `cache_flush_test.zig:146  test "prompt cache flush: 501 where no store keeps states, and a 503 whose flush was withdrawn"`.
    #[test]
    fn prompt_cache_flush_501_where_no_store_keeps_states_and_a_503_whose_flush_was_withdrawn() {
        let bare = answer(&BareEngine, 20);
        assert_eq!(bare.status, 501);
        assert_eq!(code(&bare.body), "not_supported");
        let e = FakeEngine::new();
        e.answers.store(false, Ordering::Release);
        let late = answer(e.as_ref(), 20);
        assert_eq!(late.status, 503);
        assert_eq!(code(&late.body), "timeout");
        let withdrawn = e.held.lock().unwrap().clone().expect("held");
        assert_eq!(withdrawn.lock().claim_state(), tensorfold_lanes::rows_ask::Claim::Withdrawn);
        assert!(!withdrawn.lock().done.load(Ordering::Acquire));
        e.takes.store(true, Ordering::Release);
        let taken = answer(e.as_ref(), 20);
        assert_eq!(taken.status, 503);
        assert_eq!(
            e.held.lock().unwrap().clone().unwrap().lock().claim_state(),
            tensorfold_lanes::rows_ask::Claim::Taken
        );
        assert!(!taken.body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("withdrawn"));
    }

    /// Mirrors `cache_flush_test.zig:174  test "prompt cache flush: the body retains explicitly, while absent and unrecognized bodies still flush all"`.
    #[tokio::test]
    async fn prompt_cache_flush_the_body_retains_explicitly_while_absent_and_unrecognized_bodies_still_flush_all() {
        let engine = FakeEngine::new();
        let state = state_with(Arc::clone(&engine) as Arc<dyn Engine>, None);
        let loopback: std::net::SocketAddr = "127.0.0.1:1".parse().unwrap();
        for (body, retain) in [
            ("{}", 0u32),
            ("", 0),
            ("not JSON", 0),
            ("[]", 0),
            ("{\"unrelated\":1}", 0),
            ("{\"retain\":0}", 0),
            ("{\"retain\":2}", 2),
            ("{\"retain\":1,\"unrelated\":true}", 1),
        ] {
            let before = engine.asks.load(Ordering::Acquire);
            let (status, got) = call(&state, Some(loopback), None, &[], body).await;
            assert_eq!(status, StatusCode::OK);
            assert_eq!(engine.asks.load(Ordering::Acquire), before + 1);
            assert_eq!(engine.retain_seen.load(Ordering::Acquire), retain);
            assert_eq!(got["object"], "prompt_cache.flush");
        }
        for body in [
            "{\"retain\":-1}",
            "{\"retain\":1.5}",
            "{\"retain\":\"1\"}",
            "{\"retain\":4294967296}",
        ] {
            let before = engine.asks.load(Ordering::Acquire);
            let (status, _) = call(&state, Some(loopback), None, &[], body).await;
            assert_eq!(status, StatusCode::BAD_REQUEST);
            assert_eq!(engine.asks.load(Ordering::Acquire), before);
        }
    }

    /// Port-added: an engine absent from state answers the unsupported 501.
    #[tokio::test]
    async fn prompt_cache_flush_refuses_engine_less_with_not_supported() {
        let state = Arc::new(AppState::new(crate::Config::new("m".into())));
        let loopback: std::net::SocketAddr = "127.0.0.1:1".parse().unwrap();
        let (status, body) = call(&state, Some(loopback), None, &[], "{}").await;
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
        assert_eq!(code(&body), "not_supported");
        assert_eq!(
            crate::wait_reason::UNLOADING_PROBLEM,
            "the engine is still unloading; send the request again"
        );
    }

    /// Port-added: a parked idle-unload engine answers the flush with 503
    /// `model_unloaded` without waking or loading it (upstream
    /// `cache_flush.zig:99-104`).
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_parked_engine_answers_the_flush_with_503_model_unloaded() {
        use crate::idle_state::StateHost;
        let engine = FakeEngine::new();
        let engine_dyn: Arc<dyn Engine> = Arc::clone(&engine) as Arc<dyn Engine>;
        let host = StateHost::new(engine_dyn, 0, |_| Ok(None), || {});
        let manager = Arc::new(
            crate::idle_unload::Manager::start(
                Arc::clone(&host) as Arc<dyn crate::idle_unload::Host>,
                1,
            )
            .unwrap(),
        );
        let mut st = AppState::new(crate::Config::new("m".into()));
        st.engine = Some(host.proxy());
        st.idle_unload = Some(Arc::clone(&manager));
        let state = Arc::new(st);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(4);
        while !manager.is_parked() && std::time::Instant::now() < deadline {
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        assert!(manager.is_parked(), "the idle manager parked");
        let addr: std::net::SocketAddr = "127.0.0.1:1".parse().unwrap();
        let (status, body) = call(&state, Some(addr), None, &[], "{}").await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(code(&body), "model_unloaded");
        assert_eq!(engine.asks.load(Ordering::Acquire), 0);
        manager.stop_timer();
    }

}
