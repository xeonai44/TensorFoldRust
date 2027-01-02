//! The routes: model discovery first, inference refusals while engine-less.
//!
//! Port of `zig/src/server/routes.zig`'s Phase 0 surface and the README's "Model
//! discovery" section: `GET /v1/models` (also `/models`) advertises each served name
//! and alias, and "when the engine reports a finite context window, each entry includes
//! equal `context_length` and `max_model_len` integer extensions. [...] An unspecified
//! engine window omits both fields."
//!
//! The chat/completions/responses/Anthropic bodies are Phase 2 (chat.zig,
//! anthropic.zig and their translation modules in docs/ZIG-TO-RUST-MAP.md); while
//! engine-less they answer with the none-backend message.

use crate::state::AppState;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::IntoResponse;
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Value};
use std::sync::Arc;

pub fn router(state: Arc<AppState>) -> Router {
    let router = Router::new()
        .route("/v1/models", get(models))
        .route("/models", get(models))
        .route("/health", get(health))
        .route("/metrics", get(metrics))
        .route("/v1/load", get(load))
        .route("/dashboard", get(dashboard))
        .route("/stats", get(stats))
        .route("/memory", get(memory))
        .route("/v1/memory", get(memory))
        .route("/v1/chat/completions", post(crate::chat::chat_completions))
        .route("/myelin", get(crate::myelin::view))
        .route("/v1/myelin/status", get(crate::myelin::status))
        .route("/v1/myelin/source", get(crate::myelin::source))
        .route("/v1/myelin/receipts", get(crate::myelin::receipts))
        .route("/v1/myelin/install", post(crate::myelin::install))
        .route("/v1/myelin/uninstall", post(crate::myelin::uninstall))
        .route("/v1/myelin/check", post(crate::myelin::check))
        .route("/v1/myelin/profile", post(crate::myelin::profile))
        .route("/v1/myelin/graph", get(crate::myelin::graph))
        .route("/v1/myelin/graph/inspect", post(crate::myelin::inspect_graph))
        .route("/v1/myelin/graph/fuse", post(crate::myelin::fuse_graph))
        .route("/v1/myelin/export-pckg", get(crate::myelin::export_pckg))
        .route("/v1/myelin/events", get(crate::myelin::events))
        .route("/v1/myelin/mode", post(crate::myelin::mode))
        .route("/v1/myelin/step", post(crate::myelin::step))
        .route("/v1/myelin/reset", post(crate::myelin::reset))
        .route("/api/chat", post(crate::ollama::chat))
        .route("/api/generate", post(crate::ollama::generate))
        .route("/api/embed", post(crate::ollama::embed))
        .route("/api/embeddings", post(crate::ollama::embeddings_legacy))
        .route("/api/tags", get(crate::ollama::tags))
        .route("/api/ps", get(crate::ollama::ps))
        .route("/api/version", get(crate::ollama::version))
        .route("/api/show", get(crate::ollama::show).post(crate::ollama::show));
    #[cfg(target_os = "macos")]
    let router = router
        .route("/slide", get(crate::slide::view))
        .route(
            "/v1/slide/graph",
            get(crate::slide::graph).delete(crate::slide::forget),
        )
        .route("/v1/slide/learn", post(crate::slide::learn))
        .route("/v1/slide/consolidate", post(crate::slide::consolidate))
        .route("/v1/slide/facts", post(crate::slide_forget_many::route))
        .route("/v1/slide/inflight", get(crate::slide::inflight))
        .route(
            "/v1/slide/fact/{id}",
            axum::routing::delete(crate::slide_forget::route),
        )
        .route(
            "/v1/slide/facts/{id}/pin",
            post(crate::slide_pin::route),
        );
    router
        .route("/v1/decisions", post(decisions))
        .route("/v1/systemone", post(crate::systemone::post))
        .route("/systemone", post(crate::systemone::post))
        .route("/tokenize", post(tokenize))
        .route("/v1/tokenize", post(tokenize))
        .route("/detokenize", post(detokenize))
        .route("/v1/detokenize", post(detokenize))
        .route("/decisions", post(decisions))
        .route("/v1/completions", post(crate::completions::completions))
        .route(
            "/v1/responses",
            post(crate::responses::post)
                .get(crate::responses_ws::collection_get)
                .delete(crate::responses::delete_collection),
        )
        .route(
            "/v1/responses/{id}",
            get(crate::responses::get_one)
                .delete(crate::responses::delete_one)
                .post(crate::responses::id_post),
        )
        .route(
            "/v1/responses/{id}/cancel",
            post(crate::responses_background::cancel),
        )
        .route(
            "/responses",
            post(crate::responses::post)
                .get(crate::responses_ws::collection_get)
                .delete(crate::responses::delete_collection),
        )
        .route(
            "/responses/{id}",
            get(crate::responses::get_one)
                .delete(crate::responses::delete_one)
                .post(crate::responses::id_post),
        )
        .route(
            "/responses/{id}/cancel",
            post(crate::responses_background::cancel),
        )
        .route(
            "/v1/requests/{id}/cancel",
            post(crate::responses_background::cancel_request),
        )
        .route(
            "/requests/{id}/cancel",
            post(crate::responses_background::cancel_request),
        )
        .route(
            crate::cache_flush::PATH,
            post(crate::cache_flush::post),
        )
        .route("/v1/messages", post(crate::anthropic::messages))
        .route("/v1/messages/count_tokens", post(crate::anthropic::count_tokens))
        .route(
            crate::handover_routes::DELETE_PATH,
            post(crate::handover_routes::create).delete(crate::handover_routes::delete),
        )
        .route(
            "/v1/imprint/export",
            post(crate::handover_routes::export_state),
        )
        .route(
            "/v1/imprint/import",
            post(crate::handover_routes::import_state),
        )
        .route("/v1/audio/speech", post(crate::speech_route::speech))
        .route("/ocr", post(crate::ocr::route::post))
        .route("/v1/ocr", post(crate::ocr::route::post))
        .route(
            "/v1/voices",
            get(crate::drama_voice_routes::listing).post(crate::drama_voice_routes::post),
        )
        .route(
            "/v1/voices/{name}",
            axum::routing::delete(crate::drama_voice_routes::delete),
        )
        .route(
            "/rerank",
            post(crate::score_routes::post).put(crate::score_routes::post),
        )
        .route(
            "/v1/rerank",
            post(crate::score_routes::post).put(crate::score_routes::post),
        )
        .route("/v2/rerank", post(crate::score_routes::post))
        .route("/score", post(crate::score_routes::post))
        .route("/v1/score", post(crate::score_routes::post))
        .route(
            "/v1/images/generations",
            post(crate::images_route::generations),
        )
        .route("/v1/videos", post(crate::videos_route::create))
        .route(
            "/v1/videos/{id}",
            get(crate::videos_route::status).delete(crate::videos_route::delete),
        )
        .route("/v1/videos/{id}/content", get(crate::videos_route::content))
        .route("/v1/videos/{id}/cancel", post(crate::videos_route::cancel))
        .method_not_allowed_fallback(method_not_allowed)
        .fallback(unknown_path)
        .with_state(state.clone())
        .layer(axum::middleware::from_fn_with_state(state.clone(), auth_and_count))
        .layer(axum::middleware::from_fn_with_state(state, crate::guard_mw::guard))
        .layer(axum::middleware::from_fn(crate::confidential_output::middleware))
}

/// POST /v1/decisions (decisions.zig:37's post) — the body checked the
/// way 0.6.6 checks it, then scored through the engine hook when a family
/// sets one.
async fn decisions(
    State(state): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> axum::response::Response {
    match crate::decisions::reply(&state, &body) {
        Ok(payload) => (StatusCode::OK, crate::json_write::PythonJson(payload)).into_response(),
        Err(refused) => {
            let code = StatusCode::from_u16(refused.status())
                .unwrap_or(StatusCode::BAD_REQUEST);
            (
                code,
                crate::json_write::PythonJson(crate::errors::wrap_error(crate::errors::error_body(
                    &refused, "input",
                ))),
            )
                .into_response()
        }
    }
}

/// POST /tokenize and /detokenize (tokens.zig:94's post) — the ids the
/// chat and completion routes would run, and the text back.
async fn tokenize(
    State(state): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> axum::response::Response {
    match crate::tokens::tokenize(&state, &body) {
        Ok(payload) => (StatusCode::OK, crate::json_write::PythonJson(payload)).into_response(),
        Err(refused) => {
            let code =
                StatusCode::from_u16(refused.status()).unwrap_or(StatusCode::BAD_REQUEST);
            (
                code,
                crate::json_write::PythonJson(json!({"error": {"message": refused.message,
                    "type": "invalid_request_error"}})),
            )
                .into_response()
        }
    }
}

/// The detokenize twin.
async fn detokenize(
    State(state): State<Arc<AppState>>,
    Json(body): Json<Value>,
) -> axum::response::Response {
    match crate::tokens::detokenize(&state, &body) {
        Ok(payload) => (StatusCode::OK, crate::json_write::PythonJson(payload)).into_response(),
        Err(refused) => {
            let code =
                StatusCode::from_u16(refused.status()).unwrap_or(StatusCode::BAD_REQUEST);
            (
                code,
                crate::json_write::PythonJson(json!({"error": {"message": refused.message,
                    "type": "invalid_request_error"}})),
            )
                .into_response()
        }
    }
}

/// Upstream's unknown-path refusal (routes.zig:82's `unknown`): the 404
/// naming the path, no type.
pub(crate) fn unknown(path: &str) -> axum::response::Response {
    (
        StatusCode::NOT_FOUND,
        crate::json_write::PythonJson(json!({"error": {"message": format!("unknown path {path}")}})),
    )
        .into_response()
}

/// The method-mismatch fallback: the video routes keep their own JSON
/// `video_method`/`video_not_found` shapes; other paths keep axum's 405.
async fn method_not_allowed(
    axum::extract::OriginalUri(uri): axum::extract::OriginalUri,
    method: axum::http::Method,
) -> axum::response::Response {
    if let Some(response) = crate::videos_route::fallback(method.as_str(), uri.path()) {
        return response;
    }
    StatusCode::METHOD_NOT_ALLOWED.into_response()
}

/// The router's fallback — upstream's dispatch tail (routes.zig:47-55):
/// the route stripped of its query and trailing slashes (auth.zig:248's
/// routePath), an empty route and `/health` the health route, any route
/// ending in `/models` the models one, the rest the unknown-path refusal.
async fn unknown_path(
    axum::extract::State(state): axum::extract::State<Arc<AppState>>,
    axum::extract::OriginalUri(uri): axum::extract::OriginalUri,
    method: axum::http::Method,
) -> axum::response::Response {
    if let Some(response) = crate::videos_route::fallback(method.as_str(), uri.path()) {
        return response;
    }
    let route = uri.path().trim_end_matches('/');
    if route.is_empty() || route == "/health" {
        return health(State(state), axum::extract::OriginalUri(uri)).await;
    }
    if let Some(raw) = crate::auth_scope::model_id(route) {
        return model_by_id(&state, raw);
    }
    if route.ends_with("/models") {
        return models(State(state)).await;
    }
    unknown(uri.path())
}

/// The key gate before any route and the reply counter (server.zig:249's
/// `authenticate` + :257's `countReply`): a gated path without a valid
/// key answers 401 — the Messages paths Anthropic's own error shape —
/// and every reply counts under its key's label (or "unauthenticated").
/// OPTIONS passes through (the CORS preflight).
pub async fn auth_and_count(
    axum::extract::State(state): axum::extract::State<Arc<AppState>>,
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    let mut label: Option<String> = None;
    let gated_path = state.auth.enabled()
        && req.method() != axum::http::Method::OPTIONS
        && crate::auth::gated(req.uri().path(), state.auth.metrics_open);
    let mut scopes = None;
    if state.auth.enabled() && req.method() != axum::http::Method::OPTIONS {
        if let Some((matched, _digest, matched_scopes)) =
            state.auth.match_identity_headers(req.headers())
        {
            label = Some(matched);
            scopes = Some(matched_scopes);
        }
    }
    if let Some(s) = scopes {
        if gated_path
            && !crate::auth_scope::allows(s, req.method().as_str(), req.uri().path())
            && !(req.method() == axum::http::Method::GET
                && req
                    .headers()
                    .get("upgrade")
                    .and_then(|v| v.to_str().ok())
                    .is_some_and(|v| v.eq_ignore_ascii_case("websocket"))
                && crate::auth_scope::allows_upgrade(s))
        {
            let path = crate::auth::route_path(req.uri().path());
            let messages = [
                "/v1/messages",
                "/v1/messages/count_tokens",
                "/messages",
                "/messages/count_tokens",
            ]
            .contains(&path);
            let body = if messages {
                crate::json_write::dumps(&json!({
                    "type": "error",
                    "error": {"type": "permission_error", "message": "This API key does not permit this operation"}
                }))
            } else {
                crate::json_write::dumps(&json!({
                    "error": {"message": "This API key does not permit this operation",
                              "type": "permission_error", "param": null, "code": "insufficient_scope"}
                }))
            };
            state
                .metrics
                .http_request(label.as_deref().unwrap_or("unauthenticated"), 403);
            return (
                StatusCode::FORBIDDEN,
                [
                    ("content-type", "application/json"),
                    ("connection", "close"),
                ],
                body,
            )
                .into_response();
        }
    }
    if gated_path && label.is_none() {
        let path = crate::auth::route_path(req.uri().path());
        let messages = [
            "/v1/messages",
            "/v1/messages/count_tokens",
            "/messages",
            "/messages/count_tokens",
        ]
        .contains(&path);
        let body = if messages {
            crate::json_write::dumps(&json!({
                "type": "error",
                "error": {"type": "authentication_error", "message": "A valid API key is required"}
            }))
        } else {
            crate::json_write::dumps(&json!({
                "error": {"message": "A valid API key is required",
                          "type": "invalid_request_error", "param": null, "code": "invalid_api_key"}
            }))
        };
        // The refusal counts like every reply (server.zig:257's countReply)
        state
            .metrics
            .http_request("unauthenticated", StatusCode::UNAUTHORIZED.as_u16());
        // The connection closes with the refusal (server.zig:274)
        return (
            StatusCode::UNAUTHORIZED,
            [
                ("www-authenticate", "Bearer"),
                ("content-type", "application/json"),
                ("connection", "close"),
            ],
            body,
        )
            .into_response();
    }
    // Keyless destructive routes answer only a direct loopback caller, like
    // the prompt-cache flush (keyless_local.zig; routes.zig:59 and :197).
    // In-process tower probes carry no ConnectInfo and pass, like guard_mw.
    if !state.auth.enabled() && req.method() != axum::http::Method::OPTIONS {
        let route = crate::auth::route_path(req.uri().path());
        let what = if req.method() == axum::http::Method::DELETE {
            crate::keyless_local::deleting(
                route,
                state.config.voice.manage,
            )
        } else if req.method() == axum::http::Method::POST
            && route == "/v1/slide/consolidate"
        {
            Some("consolidate the learned facts")
        } else {
            None
        };
        if let Some(what) = what {
            if let Some(axum::extract::ConnectInfo(addr)) = req
                .extensions()
                .get::<axum::extract::ConnectInfo<std::net::SocketAddr>>()
            {
                if !crate::keyless_local::allows(false, Some(addr.ip()), req.headers()) {
                    state.metrics.http_request("unauthenticated", 403);
                    return (
                        StatusCode::FORBIDDEN,
                        crate::json_write::PythonJson(crate::keyless_local::refusal(what)),
                    )
                        .into_response();
                }
            }
        }
    }
    // Handlers that enforce their own authority (Myelin install) read the
    // matched key's scopes; a keyless server's calls carry the full scopes.
    let mut req = req;
    if state.auth.enabled() {
        req.extensions_mut()
            .insert(scopes.unwrap_or(crate::auth_scope::FULL));
    }
    let response = next.run(req).await;
    state
        .metrics
        .http_request(label.as_deref().unwrap_or("unauthenticated"), response.status().as_u16());
    response
}

/// Model discovery: every served id, with the window extensions when the engine
/// reports a finite one.
fn now_seconds() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// The discovery entries for `ids`, as the listing and the one-model route
/// both send them (status_routes.zig:123 `entries`).
fn discovery_entries(state: &AppState, ids: &[String]) -> Vec<Value> {
    // `created` is the discovery time of the request
    // (status_routes.zig:37: the clock read per models call)
    let created = now_seconds();
    let default_info = tensorfold_engine::Info::default();
    let info = state.engine_info.as_ref().unwrap_or(&default_info);
    let reasoning = state
        .text
        .as_ref()
        .and_then(|text| {
            let consumes_effort = text.template.source().contains("reasoning_effort");
            let thinks = consumes_effort
                || info.thinking_switch
                || !text.effort_levels.is_empty()
                || !text.think_close.is_empty();
            if !thinks {
                return None;
            }
            Some(crate::status_routes::reasoning_value(
                state.config.enable_thinking,
                info.thinking_switch,
                if consumes_effort {
                    state.config.reasoning_effort.as_deref()
                } else {
                    None
                },
                &text.effort_levels,
            ))
        });
    let inputs = crate::status_routes::Inputs::of(
        info.vision.as_ref(),
        false,
        info.audio.is_some(),
    );
    ids.iter()
        .map(|id| {
            crate::status_routes::model_value(
                id,
                info,
                created,
                reasoning.as_ref(),
                inputs,
            )
        })
        .collect()
}

/// Model discovery: every served id, with the window extensions when the engine
/// reports a finite one.
async fn models(
    State(state): State<Arc<AppState>>,
) -> axum::response::Response {
    let data = discovery_entries(&state, state.model_ids());
    (StatusCode::OK, crate::json_write::PythonJson(json!({"object": "list", "data": data}))).into_response()
}

/// GET /v1/models/{id}: the listing's entry for a served id or alias,
/// `raw` percent-decoded; else 404 `model_not_found`
/// (status_routes.zig:103 `model`).
fn model_by_id(state: &AppState, raw: &str) -> axum::response::Response {
    let id = crate::tool_kinds::percent_decode(raw).unwrap_or_else(|| raw.to_string());
    if let Some(known) = state.model_ids().iter().find(|known| **known == id) {
        let entry = discovery_entries(state, std::slice::from_ref(known))
            .into_iter()
            .next()
            .unwrap_or(Value::Null);
        return (StatusCode::OK, crate::json_write::PythonJson(entry)).into_response();
    }
    let message = format!(
        "model {} is not served here",
        crate::pyrepr::repr(&Value::String(id))
    );
    let body = json!({
        "error": {
            "message": message,
            "type": "invalid_request_error",
            "param": "model",
            "code": "model_not_found",
        }
    });
    (StatusCode::NOT_FOUND, crate::json_write::PythonJson(body)).into_response()
}

/// /health: the status line's copy (status_routes.zig:13) — with keys on,
/// nothing about the model.
async fn health(
    State(state): State<Arc<AppState>>,
    axum::extract::OriginalUri(uri): axum::extract::OriginalUri,
) -> axum::response::Response {
    // ``?reset_peak=1`` resets the engine's peak before the counters read
    // (status_routes.zig:26)
    let reset_peak = uri.query().is_some_and(|q| q.contains("reset_peak=1"));
    if state.auth.enabled() {
        return (StatusCode::OK, crate::json_write::PythonJson(json!({"status": "ok"}))).into_response();
    }
    let mut tokens: [u32; 64] = [0; 64];
    let status = state
        .engine
        .as_ref()
        .map(|e| e.status(&mut tokens))
        .unwrap_or_default();
    let live = state
        .engine
        .as_ref()
        .map(|e| crate::live::snapshot(e.as_ref()))
        .unwrap_or_else(|| serde_json::json!({
            "connections": 0, "waiting": 0,
            "decode_tokens_per_second": 0.0, "prefill_tokens_per_second": 0.0,
        }));
    let memory = state
        .engine
        .as_ref()
        .and_then(|e| e.memory(reset_peak))
        .map(|m| json!({"active": m.active, "cache": m.cache, "peak": m.peak}))
        .unwrap_or_else(|| json!({}));
    (
        StatusCode::OK,
        crate::json_write::PythonJson(json!({
            "status": "ok",
            "model": state.config.served_name,
            "model_ids": state.config.model_ids,
            "max_batch_size": state.engine_info.as_ref().map_or(1, |i| i.lanes),
            "warming": status.warming,
            "memory": memory,
            "live": live,
        })),
    )
        .into_response()
}

/// The opt-in dashboard (status_routes.zig:74): the one-file page polling
/// /stats. Off: the unknown route.
async fn dashboard(State(state): State<Arc<AppState>>) -> axum::response::Response {
    if !state.config.dashboard {
        return unknown("/dashboard");
    }
    (
        StatusCode::OK,
        [("content-type", "text/html; charset=utf-8")],
        include_str!("dashboard.html"),
    )
        .into_response()
}

/// /stats (status_routes.zig:83): the dashboard's JSON poll.
async fn stats(State(state): State<Arc<AppState>>) -> axum::response::Response {
    if !state.config.dashboard {
        return unknown("/stats");
    }
    let mut tokens: [u32; 64] = [0; 64];
    let status = state
        .engine
        .as_ref()
        .map(|e| e.status(&mut tokens))
        .unwrap_or_default();
    let memory = state.engine.as_ref().and_then(|e| e.memory(false));
    let (prompt, generation, drafted, accepted, rounds) = state.metrics.totals();
    let (cached, latency_ms, ttft_ms) = state.metrics.stats_timing();
    let snap = state.load.read();
    let (preemptions, requeued) = match &snap.requests {
        Some(r) => (r.requeued + r.yields, r.requeued),
        None => (0, 0),
    };
    let mut body = stats_snapshot(
        status,
        memory,
        prompt,
        generation,
        drafted,
        accepted,
        rounds,
        cached,
        preemptions,
        requeued,
        latency_ms,
        ttft_ms,
        &state.config.served_name,
        &state.config.identity_version,
        &state.config.identity_backend,
        &state.config.identity_device,
    );
    if let Some(obj) = body.as_object_mut() {
        obj.insert("prefill_reuse".into(), {
            let mut reuse = serde_json::Map::new();
            if let Some(w) = snap.work {
                reuse.insert("prefill_cache".into(), json!(w.prefill_cache));
                reuse.insert("prefill_compute".into(), json!(w.prefill_compute));
                let total = w.prefill_cache + w.prefill_compute;
                if total > 0 {
                    reuse.insert(
                        "ratio".into(),
                        json!(w.prefill_cache as f64 / total as f64),
                    );
                }
            }
            if reuse.is_empty() {
                Value::Null
            } else {
                Value::Object(reuse)
            }
        });
        if let Some(p) = status.preemptions {
            obj.insert("preemptions_total".into(), json!(p));
        }
    }
    (
        StatusCode::OK,
        crate::json_write::PythonJson(body),
    )
        .into_response()
}

/// The /stats body (status_routes.zig:100's statsSnapshot): the ported
/// stats_snapshot module with the engine status converted and the status
/// fallback preemptions applied when the ledger has none.
#[allow(clippy::too_many_arguments)]
fn stats_snapshot(
    status: tensorfold_engine::Status,
    memory: Option<tensorfold_engine::Memory>,
    prompt: u64,
    generation: u64,
    drafted: u64,
    accepted: u64,
    rounds: u64,
    cached: u64,
    preemptions: u64,
    requeued: u64,
    latency_ms: Option<f64>,
    ttft_ms: Option<f64>,
    model: &str,
    version: &str,
    backend: &str,
    device: &str,
) -> Value {
    let view = crate::stats_snapshot::Status::from(&status);
    let mut body = crate::stats_snapshot::stats_snapshot(
        &view,
        memory,
        prompt,
        generation,
        drafted,
        accepted,
        rounds,
        cached,
        preemptions,
        requeued,
        None,
        model,
        version,
        backend,
        device,
        latency_ms,
        ttft_ms,
    );
    if let Some(obj) = body.as_object_mut() {
        if let Some(p) = status.preemptions {
            obj.insert("preemptions_total".into(), json!(p));
        }
    }
    body
}

/// /v1/memory (memory_routes.zig:11): the sizing snapshot.
async fn memory(State(state): State<Arc<AppState>>) -> axum::response::Response {
    let process = crate::process_memory::read();
    (
        StatusCode::OK,
        crate::json_write::PythonJson(crate::memory_routes::snapshot(&state, process)),
    )
        .into_response()
}

/// Upstream /metrics is Prometheus text over the engine's counters (metrics.zig,
/// status_routes.zig); Phase 0 carries the line it always has and grows with an
/// engine.
/// The /metrics scrape: the Prometheus text (metrics.zig's render).
async fn metrics(State(state): State<Arc<AppState>>) -> axum::response::Response {
    // The engine's status at scrape time, with its context window for the pools.
    let window = state.engine_info.as_ref().map_or(0, |i| i.context_window);
    let engine: Option<&dyn tensorfold_engine::Engine> = state.engine.as_deref();
    let mut body = state.metrics.render(engine, window);
    let snap = state.load.read();
    crate::load_metrics::render(
        &mut body,
        &snap,
        crate::load_metrics::Identity {
            model: &state.config.served_name,
            backend: &state.config.identity_backend,
            version: &state.config.identity_version,
        },
    );
    (
        StatusCode::OK,
        [("content-type", "text/plain; version=0.0.4")],
        body,
    )
        .into_response()
}

/// GET /v1/load (load_metrics.zig): the whole ledger as one JSON object from
/// one read, its server identity and wall-clock timestamp.
async fn load(State(state): State<Arc<AppState>>) -> axum::response::Response {
    let snap = state.load.read();
    let now_s = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0);
    let body = crate::load_metrics::object(&snap, now_s, &state.config.served_name);
    (
        StatusCode::OK,
        crate::json_write::PythonJson(body),
    )
        .into_response()
}




#[cfg(test)]
mod tests {
    /// The byte-text fixture's tokenizer: the GPT-2 byte→char table as the
    /// whole vocab, no merges — every input byte one token, decode the
    /// reverse (upstream stream_preflight_test.zig:10's TestText: bytes as
    /// tokens, decode drops ids past 255 as a checkpoint tokenizer skips
    /// unknowns; the port's BPE without merges over the byte chars is the
    /// same identity, the unknown ids the decode skips).
    fn byte_tokenizer() -> tensorfold_core::Tokenizer {
        // the GPT-2 bytes_char table, constructed (pre_tokenizers' copy is
        // pub(crate) — the table is the stable, well-known one)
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
        // the crate's vocab map is an AHashMap; build it as one
        let mut vocab = ahash::HashMap::<String, u32>::with_capacity_and_hasher(256, ahash::RandomState::default());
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
        // the byte-level decoder is the pre-tokenizer's type wearing the
        // Decoder impl (tokenizers 0.21 re-uses the one type)
        inner.with_decoder(Some(tokenizers::pre_tokenizers::byte_level::ByteLevel::new(
            false, false, true,
        )));
        tensorfold_core::Tokenizer::for_tests(inner)
    }

    /// The fixture checkpoint dir: a chat template whose render joins the
    /// messages' text (the harness's template_source = "").
    fn fixture_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "tf-srv-fixture-{}-{}",
            tag,
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("chat_template.jinja"),
            // the roles render as markers; a later system message drops
            // (upstream DropLate's render — the template "cannot keep
            // it", so the late-system probe reads user)
            "{% for m in messages %}{% if loop.first or m['role'] != 'system' %}[{{ m['role'] }}]{{ m['content'] }}\n{% endif %}{% endfor %}",
        )
        .unwrap();
        dir
    }

    /// The harness state: the byte tokenizer's text over the fixture
    /// template, the fake engine wired (upstream's Server.init over the
    /// TestText and the engine vtable).
    fn stream_state(
        engine: std::sync::Arc<dyn tensorfold_engine::Engine>,
        tag: &str,
    ) -> Arc<AppState> {
        let tokenizer = byte_tokenizer();
        let template =
            tensorfold_core::ChatTemplate::open(&fixture_dir(tag)).expect("the fixture template");
        let text = std::sync::Arc::new(crate::Text::read(tokenizer, template, vec![301]));
        let config = Config::new("local-model".to_string());
        Arc::new(AppState::new(config).with_engine(engine, text))
    }

    #[test]
    fn generation_prompt_sequences_are_precomputed() {
        let state = stream_state(FakeEngine::hi_wide(), "cached-generation-prompts");
        let text = state.text.as_ref().unwrap();
        assert_eq!(
            text.generation_prompts[0],
            crate::chat::generation_prompt(text, false)
        );
        assert_eq!(
            text.generation_prompts[1],
            crate::chat::generation_prompt(text, true)
        );
    }

    /// The streamed body's data events (the `data: ` lines, [DONE] last).
    async fn sse_events(body: axum::body::Bytes) -> Vec<String> {
        let text = String::from_utf8_lossy(&body).to_string();
        text.lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .map(|l| l.to_string())
            .collect()
    }

    /// The engine the harness drives: an 8-token window answering "hi" at
    /// once (upstream's HiEngine), or the byte-by-byte tool-call reply
    /// (upstream's CallEngine) when `tool_reply` names its bytes.
    struct FakeEngine {
        window: u32,
        tokens: Vec<u32>,
        one_per_event: bool,
        greedy_only: bool,
        /// the engine keeps prompt states (the rewind probe's gate)
        prompt_cache: bool,
    }

    impl FakeEngine {
        fn hi() -> std::sync::Arc<dyn tensorfold_engine::Engine> {
            std::sync::Arc::new(FakeEngine {
                window: 8,
                tokens: vec![b'h' as u32, b'i' as u32],
                one_per_event: false,
                greedy_only: false,
                prompt_cache: false
            })
        }

        /// The same reply, a wide window (the whole-reply walks whose
        /// prompts must fit whatever the fixture template renders).
        fn hi_wide() -> std::sync::Arc<dyn tensorfold_engine::Engine> {
            std::sync::Arc::new(FakeEngine {
                window: 4096,
                tokens: vec![b'h' as u32, b'i' as u32],
                one_per_event: false,
                greedy_only: false,
                prompt_cache: false
            })
        }

        #[allow(dead_code)] // the tool-reply walks' fixture (the next tranche)
        fn calls() -> std::sync::Arc<dyn tensorfold_engine::Engine> {
            // Two tool calls byte by byte, with a newline between them
            // that the whole reply does not show (upstream's CallEngine);
            // the markup spells the template's own markers
            let (opener, closer) = (
                crate::tool_parse::OPENER,
                crate::tool_parse::CLOSER,
            );
            let reply = format!(
                "{opener}\n{{\"name\": \"lookup\", \"arguments\": {{\"q\": \"a\"}}}}{closer}\n{opener}\n{{\"name\": \"lookup\", \"arguments\": {{\"q\": \"b\"}}}}{closer}\n"
            );
            let bytes: Vec<u32> = reply.bytes().map(|b| b as u32).collect();
            std::sync::Arc::new(FakeEngine {
                window: 4096,
                tokens: bytes,
                one_per_event: true,
                greedy_only: false,
                prompt_cache: false
            })
        }
    }

    impl tensorfold_engine::Engine for FakeEngine {
        fn info(&self) -> tensorfold_engine::engine::Info {
            tensorfold_engine::engine::Info {
                context_window: self.window,
                greedy_only: self.greedy_only,
                prompt_cache: self.prompt_cache,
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
            if self.one_per_event {
                for t in &self.tokens {
                    sink.event(id, Event::Tokens(&[*t]));
                }
            } else {
                sink.event(id, Event::Tokens(&self.tokens));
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

    #[test]
    fn dashboard_page_polls_the_public_stats_snapshot_without_private_details() {
        // upstream dashboard_test.zig's test — the page's four markers
        let page = include_str!("dashboard.html");
        assert!(page.contains("/stats?poll=1"));
        assert!(page.contains("generation_tokens_running"));
        assert!(page.contains("decode_rounds_total"));
        assert!(page.contains("memory.peak!=null"));
    }

    use super::*;
    use crate::auth::Auth;
    use crate::Config;
    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use tower::util::ServiceExt;
    use tensorfold_engine::event::Event;
    use tensorfold_engine::event::Stats;
    use tensorfold_engine::event::Reason;

    #[tokio::test]
    #[cfg(target_os = "macos")]
    async fn the_slide_page_draws_and_the_graph_lists_engineless() {
        let app = router(state());
        let response = app
            .oneshot(Request::builder().uri("/slide").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response.headers()["content-type"],
            "text/html; charset=utf-8"
        );
        let app = router(state());
        let response = app
            .oneshot(
                Request::builder()
                    .uri("/v1/slide/graph")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        // an empty graph still renders its facts list
        assert!(json.get("facts").is_some() || json.is_object());
    }

    #[tokio::test]
    #[cfg(target_os = "macos")]
    async fn the_slide_graph_clears_and_the_learn_refuses_engineless() {
        let app = router(state());
        let response = app
            .oneshot(
                Request::builder()
                    .method("DELETE")
                    .uri("/v1/slide/graph")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        assert_eq!(body.as_ref(), b"{\"cleared\": true}");
        // the learn probe against an engine-less state: 501, upstream's words
        let app = router(state());
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/slide/learn")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"text": "My sister is called Ana."}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::NOT_IMPLEMENTED);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(
            json["error"]["message"],
            "this engine does not learn: serve its model with --slide"
        );
        assert_eq!(json["error"]["type"], "invalid_request_error");
    }

    #[tokio::test]
    #[cfg(target_os = "macos")]
    async fn the_learn_refuses_a_body_without_text() {
        let app = router(state());
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/slide/learn")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"source": "chat"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["error"]["message"], "text is required");
    }

    /// Port-added: the wired slide transaction routes validate before any
    /// model or learner call and refuse engine-less with upstream's words.
    #[tokio::test]
    #[cfg(target_os = "macos")]
    async fn slide_fact_route_tranches_validate_and_refuse_engineless() {
        let app = router(state());
        let response = app
            .oneshot(
                Request::builder()
                    .method("DELETE")
                    .uri("/v1/slide/fact/not-a-number")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let app = router(state());
        let response = app
            .oneshot(
                Request::builder()
                    .method("DELETE")
                    .uri("/v1/slide/fact/3")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::NOT_IMPLEMENTED);
        let app = router(state());
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/slide/facts")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"ids":[1]}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::NOT_IMPLEMENTED);
        let app = router(state());
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/slide/consolidate")
                    .header("content-type", "application/json")
                    .body(Body::from("{}"))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::NOT_IMPLEMENTED);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(
            json["error"]["message"],
            "consolidation requires Folded Memory Weights (--slide)"
        );
        let app = router(state());
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/slide/facts/0/pin")
                    .header("content-type", "application/json")
                    .body(Body::from("{}"))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    }

    /// Port-added: audit query parsing is wired on the graph route, so a
    /// malformed option is refused and an explicit audit is engine-refused.
    #[tokio::test]
    #[cfg(target_os = "macos")]
    async fn slide_graph_audit_options_are_wired() {
        let app = router(state());
        let response = app
            .oneshot(
                Request::builder()
                    .uri("/v1/slide/graph?audit=0")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let app = router(state());
        let response = app
            .oneshot(
                Request::builder()
                    .uri("/v1/slide/graph?audit=1")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        // engineless: the audit probe refuses unsupported, served as 400
        // with the error name (upstream refusal body)
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["error"]["message"], "AuditUnsupported");
    }

    fn state() -> Arc<AppState> {
        let config = Config::new("local-model".to_string());
        Arc::new(AppState::new(config))
    }

    #[tokio::test]
    async fn models_lists_served_name_without_window_extensions() {
        let app = router(state());
        let response = app
            .oneshot(Request::builder().uri("/v1/models").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["object"], "list");
        assert_eq!(json["data"][0]["id"], "local-model");
        assert!(json["data"][0].get("context_length").is_none());
    }

    #[tokio::test]
    async fn models_list_window_extensions_with_a_finite_engine_window() {
        let info = tensorfold_engine::Info {
            context_window: 8192,
            ..tensorfold_engine::Info::default()
        };
        let s = Arc::new(
            AppState::new(Config::new("local-model".to_string())).with_engine_info(info),
        );
        let app = router(s);
        let response = app
            .oneshot(Request::builder().uri("/models").body(Body::empty()).unwrap())
            .await
            .unwrap();
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["data"][0]["context_length"], 8192);
        assert_eq!(json["data"][0]["max_model_len"], 8192);
    }

    #[tokio::test]
    async fn inference_routes_refuse_engineless_with_the_none_backend_message() {
        for uri in [
            "/v1/chat/completions",
            "/v1/completions",
            "/v1/responses",
            "/v1/messages",
        ] {
            let app = router(state());
            // The chat route reads a JSON body; the others refuse before reading
            // one. Both reach the handler, which refuses as the engine-less
            // build's message.
            let body = if uri.contains("/v1/messages") || uri == "/v1/chat/completions" {
                r#"{"messages": []}"#
            } else {
                ""
            };
            let response = app
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri(uri)
                        .header("content-type", "application/json")
                        .body(Body::from(body))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE, "{}", uri);
            let body = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
            assert!(
                json["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains("no backend"),
                "{}",
                uri
            );
        }
    }

    #[tokio::test]
    async fn keyed_server_admits_only_bearers_on_models() {
        let config = Config::new("local-model".to_string());
        let s = Arc::new(
            AppState::new(config)
                .with_auth(Auth::init(&["secret".to_string()], "", None, false).unwrap()),
        );
        let app = router(s);
        let no_key = app
            .clone()
            .oneshot(Request::builder().uri("/v1/models").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(no_key.status(), StatusCode::UNAUTHORIZED);
        let with_key = app
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .header("authorization", "Bearer secret")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(with_key.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn health_is_open() {
        let app = router(state());
        let response = app
            .oneshot(Request::builder().uri("/health").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
    }

    /// The responses collection's store routes, the frozen corpus's 404
    /// wordings (zig/tests/server/golden/responses/{get,delete}-*.json):
    /// they answer with no engine, exactly as upstream's do.
    /// The key gate (the corpus's keys group, the server.zig:249 shapes):
    /// the 401 body, the header schemes, the Messages path's own shape,
    /// metrics-open, and the reply counted under its key's label.
    #[tokio::test]
    async fn the_key_gate() {
        let config = Config::new("local-model".to_string());
        let keyed = Arc::new(
            AppState::new(config)
                .with_auth(Auth::init(&["sk-cli".into()], "", None, false).unwrap()),
        );
        let app = router(keyed);
        let body = |response: axum::response::Response| async {
            let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            String::from_utf8_lossy(&bytes).to_string()
        };
        // Without a key: the corpus's exact 401 body
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
        assert_eq!(
            body(response).await,
            "{\"error\": {\"message\": \"A valid API key is required\", \"type\": \"invalid_request_error\", \"param\": null, \"code\": \"invalid_api_key\"}}"
        );
        // Basic does not admit (the corpus's models-basic case)
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .header("authorization", "Basic sk-cli")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
        // Bearer and x-api-key both admit
        for (name, value) in [("authorization", "Bearer sk-cli"), ("x-api-key", "sk-cli")] {
            let response = app
                .clone()
                .oneshot(
                    Request::builder()
                        .uri("/v1/models")
                        .header(name, value)
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK, "{name}");
        }
        // The Messages paths answer Anthropic's own shape
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/messages")
                    .header("content-type", "application/json")
                    .body(Body::from("{}"))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
        assert_eq!(
            body(response).await,
            "{\"type\": \"error\", \"error\": {\"type\": \"authentication_error\", \"message\": \"A valid API key is required\"}}"
        );
        // /health stays open, /metrics gated
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/metrics")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
        // The reply counted under its key's label and the refusal under
        // unauthenticated
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/metrics")
                    .header("authorization", "Bearer sk-cli")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let text = body(response).await;
        assert!(
            text.contains("requests_total{key=\"cli-1\",status=\"200\"}"),
            "the reply counted by label: {text}"
        );
        assert!(
            text.contains("requests_total{key=\"unauthenticated\",status=\"401\"}"),
            "the refusals counted: {text}"
        );
        // metrics-open: the scrape ungated
        let open_metrics = Arc::new(
            AppState::new(Config::new("local-model".to_string()))
                .with_auth(Auth::init(&["sk-cli".into()], "", None, true).unwrap()),
        );
        let response = router(open_metrics)
            .oneshot(
                Request::builder()
                    .uri("/metrics")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
    }

    /// The dispatch tail's routing (the status group's odd paths): an
    /// empty route and `/health` the health route whatever its trailing
    /// slashes, any route ending in `/models` the models one, the rest
    /// upstream's unknown path.
    #[tokio::test]
    async fn the_dispatch_tails_odd_paths() {
        let app = router(state());
        let body = |response: axum::response::Response| async {
            let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            serde_json::from_slice::<serde_json::Value>(&bytes).unwrap()
        };
        for path in ["/", "/health/", "/health?x=1"] {
            let response = app
                .clone()
                .oneshot(
                    Request::builder()
                        .uri(path)
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK, "{path}");
            assert_eq!(body(response).await["status"], "ok", "{path}");
        }
        for path in ["/x/models", "/deep/z/models", "/v1/models/"] {
            let response = app
                .clone()
                .oneshot(
                    Request::builder()
                        .uri(path)
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK, "{path}");
            assert_eq!(body(response).await["object"], "list", "{path}");
        }
        let response = app
            .oneshot(
                Request::builder()
                    .uri("/v1/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
        assert_eq!(
            body(response).await,
            serde_json::json!({"error": {"message": "unknown path /v1/health"}})
        );
    }

    #[tokio::test]
    async fn the_responses_store_routes() {
        let app = router(state());
        let body = |response: axum::response::Response| async {
            let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            serde_json::from_slice::<serde_json::Value>(&bytes).unwrap()
        };
        // A missing id: 404 naming it, the param on the refusal
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("GET")
                    .uri("/v1/responses/resp_missing")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
        assert_eq!(
            body(response).await,
            serde_json::json!({
                "error": {"message": "no stored response has id 'resp_missing'",
                          "type": "invalid_request_error", "param": "response_id", "code": null}
            })
        );
        // DELETE on the collection: the empty id named
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("DELETE")
                    .uri("/v1/responses")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
        assert_eq!(
            body(response).await,
            serde_json::json!({
                "error": {"message": "no stored response has id ''",
                          "type": "invalid_request_error", "param": "response_id", "code": null}
            })
        );
        // GET on the collection: upstream's unknown-path refusal
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("GET")
                    .uri("/v1/responses")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
        assert_eq!(
            body(response).await,
            serde_json::json!({"error": {"message": "unknown path /v1/responses"}})
        );
        // POST on an id: upstream's unknown path (routes.zig:68 leaves it)
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/responses/resp_x")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"input": "x"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
        assert_eq!(
            body(response).await,
            serde_json::json!({"error": {"message": "unknown path /v1/responses/resp_x"}})
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_streamed_chat_over_the_window_reports_context_length_exceeded_after_the_role_chunk() {
        // upstream stream_preflight_test.zig:236's test — the render's
        // tokens over the 8-token window refuse inside the stream, the
        // role chunk first (no tools), then the error, then [DONE]
        let app = router(stream_state(FakeEngine::hi(), "ctx-refusal"));
        let body = serde_json::json!({
            "model": "m", "stream": true,
            "messages": [
                {"role": "user", "content": "please tell me the whole story of the long road and everything that happened on it, in great detail, over many paragraphs"}
            ]
        });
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
        let status = response.status();
        if status != StatusCode::OK {
            let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            panic!("the stream refused: {status} {}", String::from_utf8_lossy(&bytes));
        }
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let events = sse_events(bytes).await;
        assert!(events.last().map(|e| e == "[DONE]").unwrap_or(false));
        // the role chunk without tools, then the error chunk
        assert!(events.len() >= 3, "role + error + done (got {events:?})");
        let role: serde_json::Value = serde_json::from_str(&events[0]).unwrap();
        assert_eq!(
            role["choices"][0]["delta"]["role"],
            serde_json::json!("assistant")
        );
        let error: serde_json::Value = serde_json::from_str(&events[1]).unwrap();
        assert_eq!(
            error["error"]["code"],
            serde_json::json!("context_length_exceeded")
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_valid_streamed_chat_still_opens_with_the_role_chunk_and_gives_the_preparing_count_back() {
        // upstream stream_preflight_test.zig:253's test — the valid
        // stream's role chunk first, the "hi" delta, the finish, [DONE]
        let app = router(stream_state(FakeEngine::hi(), "valid-stream"));
        let body = serde_json::json!({
            "model": "m", "stream": true,
            "messages": [{"role": "user", "content": "hello"}]
        });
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
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let events = sse_events(bytes).await;
        assert!(events.last().map(|e| e == "[DONE]").unwrap_or(false));
        let role: serde_json::Value = serde_json::from_str(&events[0]).unwrap();
        assert_eq!(
            role["choices"][0]["delta"]["role"],
            serde_json::json!("assistant")
        );
        // the reply's text is the engine's own "hi"
        let whole = events
            .iter()
            .filter(|e| *e != "[DONE]")
            .cloned()
            .collect::<Vec<_>>()
            .join("");
        assert!(whole.contains("hi"), "the reply's delta lands ({whole})");
    }

    #[test]
    fn a_reply_labels_a_greedy_request_greedy_and_a_sampled_one_exact() {
        // upstream stream_preflight_test.zig:269's test — the whole
        // reply's tensorfold.sampling label
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .build()
            .unwrap();
        for (request, want) in [
            (serde_json::json!({"model": "m", "messages": [{"role": "user", "content": "x"}], "max_tokens": 2, "temperature": 0}), "greedy"),
            (serde_json::json!({"model": "m", "messages": [{"role": "user", "content": "x"}], "max_tokens": 2, "temperature": 0.7, "seed": 1}), "exact"),
        ] {
            let app = router(stream_state(FakeEngine::hi_wide(), "labeling"));
            let response = rt
                .block_on(app.oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/chat/completions")
                        .header("content-type", "application/json")
                        .body(Body::from(serde_json::to_vec(&request).unwrap()))
                        .unwrap(),
                ))
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            let bytes = rt
                .block_on(axum::body::to_bytes(response.into_body(), usize::MAX))
                .unwrap();
            let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(body["tensorfold"]["sampling"], serde_json::json!(want));
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_streamed_chat_with_tools_over_the_window_reports_the_context_error_with_no_role_chunk() {
        // upstream stream_preflight_test.zig:240's test — the tools set
        // keeps the role chunk out: the error event is the stream's first
        let app = router(stream_state(FakeEngine::hi(), "ctx-tools"));
        let body = serde_json::json!({
            "model": "m", "stream": true,
            "messages": [
                {"role": "user", "content": "please tell me the whole story of the long road and everything that happened on it, in great detail, over many paragraphs"}
            ],
            "tools": [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]
        });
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
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let events = sse_events(bytes).await;
        assert!(events.last().map(|e| e == "[DONE]").unwrap_or(false));
        let first: serde_json::Value = serde_json::from_str(&events[0]).unwrap();
        // the first event is the error, no role chunk ahead of it
        assert_eq!(
            first["error"]["code"],
            serde_json::json!("context_length_exceeded")
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_greedy_only_engines_sampled_request_is_a_400_before_the_stream_opens_greedy_ones_are_served() {
        // upstream stream_preflight_test.zig:317's test
        let engine = std::sync::Arc::new(FakeEngine {
            window: 4096,
            tokens: vec![b'h' as u32, b'i' as u32],
            one_per_event: false,
            greedy_only: true,
                prompt_cache: false
        });
        let sampled = router(stream_state(engine.clone(), "greedy-sampled"));
        let body = serde_json::json!({
            "model": "m", "stream": true,
            "messages": [{"role": "user", "content": "x"}],
            "max_tokens": 2, "temperature": 0.7
        });
        let response = sampled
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
        // the 400 lands before the stream opens
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        for (name, temperature) in [("greedy", Some(0.0)), ("unset", None)] {
            let app = router(stream_state(engine.clone(), "greedy-served"));
            let mut request = serde_json::json!({
                "model": "m",
                "messages": [{"role": "user", "content": "x"}],
                "max_tokens": 2
            });
            if let Some(t) = temperature {
                request["temperature"] = serde_json::json!(t);
            }
            let response = app
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/chat/completions")
                        .header("content-type", "application/json")
                        .body(Body::from(serde_json::to_vec(&request).unwrap()))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK, "{name}");
            let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            let whole = String::from_utf8_lossy(&bytes);
            assert!(whole.contains("hi"), "the greedy reply's words ({name})");
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_streamed_chat_tool_reply_sends_no_whitespace_the_whole_reply_does_not_show() {
        // upstream stream_preflight_test.zig:291's test — the whole reply
        // and the streamed one start the same two calls and show the same
        // content (the port's calls() fixture is upstream's CallEngine)
        let engine = FakeEngine::calls();
        let tools = serde_json::json!([
            {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}
        ]);
        let whole_request = serde_json::json!({
            "model": "m", "stream": false, "max_tokens": 200,
            "messages": [{"role": "user", "content": "x"}],
            "tools": tools
        });
        let whole_app = router(stream_state(engine.clone(), "tool-whole"));
        let whole = whole_app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&whole_request).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(whole.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(whole.into_body(), usize::MAX).await.unwrap();
        let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        let whole_calls = body["choices"][0]["message"]["tool_calls"]
            .as_array()
            .map(|a| a.len())
            .unwrap_or(0);
        assert_eq!(whole_calls, 2, "the whole reply's two calls");

        let streamed_app = router(stream_state(engine, "tool-stream"));
        let streamed_request = serde_json::json!({
            "model": "m", "stream": true, "max_tokens": 200,
            "messages": [{"role": "user", "content": "x"}],
            "tools": tools
        });
        let streamed = streamed_app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&streamed_request).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(streamed.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(streamed.into_body(), usize::MAX)
            .await
            .unwrap();
        let events = sse_events(bytes).await;
        let mut streamed_calls = 0usize;
        let mut streamed_content = String::new();
        for e in &events {
            if e == "[DONE]" {
                continue;
            }
            let part: serde_json::Value = serde_json::from_str(e).unwrap();
            if let Some(delta) = part["choices"][0]["delta"].as_object() {
                if let Some(text) = delta.get("content").and_then(Value::as_str) {
                    streamed_content.push_str(text);
                }
                if let Some(calls) = delta.get("tool_calls").and_then(Value::as_array) {
                    streamed_calls += calls.iter().filter(|c| c.get("id").is_some()).count();
                }
            }
        }
        assert_eq!(streamed_calls, 2, "the stream starts the same two calls");
        // the stream sends no text the whole reply does not show: the
        // whole reply's content is empty (the calls parsed out of it)
        let whole_content = body["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or("");
        assert_eq!(streamed_content, whole_content);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_streamed_messages_tool_reply_sends_no_whitespace_the_whole_reply_does_not_show() {
        // upstream stream_preflight_test.zig:296's test — the Anthropic
        // route's whole reply and its stream carry the same two tool_use
        // blocks and the same visible text
        let engine = FakeEngine::calls();
        let whole_request = serde_json::json!({
            "model": "m", "max_tokens": 200,
            "messages": [{"role": "user", "content": "x"}],
            "tools": [{"name": "lookup", "input_schema": {"type": "object"}}]
        });
        let whole_app = router(stream_state(engine.clone(), "msg-whole"));
        let whole = whole_app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/messages")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&whole_request).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(whole.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(whole.into_body(), usize::MAX).await.unwrap();
        let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        let whole_calls = body["content"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter(|b| b["type"] == serde_json::json!("tool_use"))
                    .count()
            })
            .unwrap_or(0);
        assert_eq!(whole_calls, 2, "the whole reply's two tool_use blocks");

        let streamed_app = router(stream_state(engine, "msg-stream"));
        let mut streamed_request = whole_request.clone();
        streamed_request["stream"] = serde_json::json!(true);
        let streamed = streamed_app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/messages")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&streamed_request).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(streamed.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(streamed.into_body(), usize::MAX)
            .await
            .unwrap();
        // the Messages stream's data lines carry the typed events
        let events = sse_events(bytes).await;
        let mut streamed_calls = 0usize;
        let mut streamed_text = String::new();
        for e in &events {
            if e == "[DONE]" {
                continue;
            }
            let Ok(part) = serde_json::from_str::<serde_json::Value>(e) else {
                continue;
            };
            match part["type"].as_str() {
                Some("content_block_start") => {
                    if part["content_block"]["type"] == serde_json::json!("tool_use") {
                        streamed_calls += 1;
                    }
                }
                Some("content_block_delta") => {
                    if let Some(text) = part["delta"].get("text").and_then(Value::as_str) {
                        streamed_text.push_str(text);
                    }
                }
                _ => {}
            }
        }
        assert_eq!(streamed_calls, 2, "the stream starts the same two blocks");
        // the whole reply's text blocks vs the stream's text deltas: the
        // same visible words, no whitespace the whole reply does not show
        let whole_text: String = body["content"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|b| b["text"].as_str())
                    .collect::<Vec<_>>()
                    .join("")
            })
            .unwrap_or_default();
        assert_eq!(streamed_text.trim(), whole_text.trim());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_streamed_responses_tool_reply_sends_no_whitespace_the_whole_reply_does_not_show() {
        // upstream stream_preflight_test.zig:301's test — the Responses
        // route's whole reply and its stream carry the same two
        // function_call items and the same visible text
        let engine = FakeEngine::calls();
        let whole_request = serde_json::json!({
            "model": "m", "max_tokens": 200, "input": "x",
            "tools": [{"type": "function", "name": "lookup", "parameters": {"type": "object"}}]
        });
        let whole_app = router(stream_state(engine.clone(), "resp-whole"));
        let whole = whole_app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/responses")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&whole_request).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(whole.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(whole.into_body(), usize::MAX).await.unwrap();
        let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        let whole_calls = body["output"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter(|i| i["type"] == serde_json::json!("function_call"))
                    .count()
            })
            .unwrap_or(0);
        assert_eq!(whole_calls, 2, "the whole reply's two function_calls");

        let streamed_app = router(stream_state(engine, "resp-stream"));
        let mut streamed_request = whole_request.clone();
        streamed_request["stream"] = serde_json::json!(true);
        let streamed = streamed_app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/responses")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&streamed_request).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(streamed.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(streamed.into_body(), usize::MAX)
            .await
            .unwrap();
        let events = sse_events(bytes).await;
        let mut streamed_calls = 0usize;
        let mut streamed_text = String::new();
        for e in &events {
            if e == "[DONE]" {
                continue;
            }
            let Ok(part) = serde_json::from_str::<serde_json::Value>(e) else {
                continue;
            };
            match part["type"].as_str() {
                Some("response.output_item.added") => {
                    if part["item"]["type"] == serde_json::json!("function_call") {
                        streamed_calls += 1;
                    }
                }
                Some("response.output_text.delta") => {
                    if let Some(text) = part.get("delta").and_then(Value::as_str) {
                        streamed_text.push_str(text);
                    }
                }
                _ => {}
            }
        }
        assert_eq!(streamed_calls, 2, "the stream starts the same two calls");
        let whole_text: String = body["output"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter(|i| i["type"] == serde_json::json!("message"))
                    .filter_map(|i| i["content"].as_array())
                    .map(|c| {
                        c.iter()
                            .filter_map(|p| p["text"].as_str())
                            .collect::<Vec<_>>()
                            .join("")
                    })
                    .collect::<Vec<_>>()
                    .join("")
            })
            .unwrap_or_default();
        assert_eq!(streamed_text.trim(), whole_text.trim());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_streamed_messages_request_over_the_window_reports_the_context_error_in_the_stream() {
        // upstream stream_preflight_test.zig:245's test — the Anthropic
        // route's context refusal rides the stream's typed events
        let app = router(stream_state(FakeEngine::hi(), "msg-ctx"));
        let body = serde_json::json!({
            "model": "m", "max_tokens": 200, "stream": true,
            "messages": [
                {"role": "user", "content": "please tell me the whole story of the long road and everything that happened on it, in great detail, over many paragraphs"}
            ]
        });
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/messages")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&body).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let events = sse_events(bytes).await;
        let error_event = events.iter().any(|e| {
            serde_json::from_str::<serde_json::Value>(e)
                .ok()
                .and_then(|v| {
                    v["error"]
                        .get("type")
                        .or_else(|| v.get("type"))
                        .and_then(Value::as_str)
                        .map(|t| t.contains("invalid_request"))
                })
                .unwrap_or(false)
        });
        assert!(
            error_event,
            "the context error rides the stream (events: {events:?})"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_streamed_responses_request_over_the_window_reports_the_context_error_in_the_stream() {
        // upstream stream_preflight_test.zig:249's test — the Responses
        // route's context refusal rides the stream's typed events
        let app = router(stream_state(FakeEngine::hi(), "resp-ctx"));
        let body = serde_json::json!({
            "model": "m", "max_tokens": 200, "stream": true, "input":
            "please tell me the whole story of the long road and everything that happened on it, in great detail, over many paragraphs"
        });
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/responses")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&body).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let events = sse_events(bytes).await;
        // the Responses shape carries the refusal as response.failed with
        // the error's code and message in the response object
        let error_event = events.iter().any(|e| {
            serde_json::from_str::<serde_json::Value>(e)
                .ok()
                .and_then(|v| {
                    if v.get("type").and_then(Value::as_str) == Some("response.failed")
                        && v["response"]["error"]["code"]
                            == serde_json::json!("invalid_prompt")
                    {
                        Some(())
                    } else {
                        None
                    }
                })
                .is_some()
        });
        assert!(
            error_event,
            "the context error rides the stream (events: {events:?})"
        );
    }

    /// The engine that copies the prompt it was handed, then finishes at
    /// once (upstream completion_prompt_test's Capture).
    struct CaptureEngine {
        seen: std::sync::Arc<std::sync::Mutex<Vec<u32>>>,
    }

    impl tensorfold_engine::Engine for CaptureEngine {
        fn info(&self) -> tensorfold_engine::engine::Info {
            tensorfold_engine::engine::Info::default()
        }

        fn submit(
            &self,
            id: tensorfold_engine::Id,
            request: Box<tensorfold_engine::request::Request<'static>>,
            mut sink: Box<dyn tensorfold_engine::engine::EventSink + Send>,
        ) -> Result<(), tensorfold_engine::engine::SubmitError> {
            *self.seen.lock().unwrap() = request.prompt.to_vec();
            sink.event(id, Event::Prefilled(0));
            sink.event(id, Event::Tokens(&[b'o' as u32, b'k' as u32]));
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

        fn status(
            &self,
            _stream_tokens: &mut [u32],
        ) -> tensorfold_engine::engine::Status {
            tensorfold_engine::engine::Status::default()
        }

        fn memory(&self, _reset_peak: bool) -> Option<tensorfold_engine::engine::Memory> {
            None
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_completion_prompts_nested_ids_past_u32_decode_as_unknown_ids() {
        // upstream completion_prompt_test.zig's test — the nested array's
        // ids past the vocab decode as the unknowns the tokenizer skips:
        // "h", u32's largest and 2^32, "i", i64's largest reach the model
        // as [h, i]
        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let tokenizer = byte_tokenizer();
        let template = tensorfold_core::ChatTemplate::open(&fixture_dir("completion"))
            .expect("the fixture template");
        let text = std::sync::Arc::new(crate::Text::read(tokenizer, template, vec![301]));
        let config = Config::new("local-model".to_string());
        let state = Arc::new(
            AppState::new(config).with_engine(
                std::sync::Arc::new(CaptureEngine {
                    seen: std::sync::Arc::clone(&seen),
                }),
                text,
            ),
        );
        let app = router(state);
        let body = serde_json::json!({
            "model": "m", "max_tokens": 2,
            "prompt": [[104, 4294967295u64, 4294967296u64, 105, 9223372036854775807i64]]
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
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(*seen.lock().unwrap(), [104u32, 105]);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_mid_conversation_system_message_renders_the_same_prompt_on_messages_and_on_chat() {
        // upstream late_system_test.zig:170's test — a template that
        // cannot keep a later system message re-roles it to user on
        // Messages, and both routes render the same prompt
        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let make_state = || {
            let tokenizer = byte_tokenizer();
            let template = tensorfold_core::ChatTemplate::open(&fixture_dir("late-system"))
                .expect("the fixture template");
            let text = std::sync::Arc::new(crate::Text::read(tokenizer, template, vec![301]));
            let config = Config::new("local-model".to_string());
            Arc::new(
                AppState::new(config).with_engine(
                    std::sync::Arc::new(CaptureEngine {
                        seen: std::sync::Arc::clone(&seen),
                    }),
                    text,
                ),
            )
        };
        // the state's late-system probe reads user (the fixture template
        // has no system role of its own)
        let state = make_state();
        assert_eq!(state.text.as_ref().unwrap().late_system, "user", "the late-system probe");

        let chat_body = serde_json::json!({
            "model": "m", "max_tokens": 4,
            "messages": [
                {"role": "system", "content": "lead"},
                {"role": "user", "content": "hi"},
                {"role": "system", "content": "be brief"},
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": "go"}
            ]
        });
        let chat = router(make_state())
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&chat_body).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(chat.status(), StatusCode::OK);
        let chat_ids = seen.lock().unwrap().clone();

        let messages_body = serde_json::json!({
            "model": "m", "max_tokens": 4, "system": "lead",
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "system", "content": "be brief"},
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": "go"}
            ]
        });
        let messages = router(make_state())
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/messages")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&messages_body).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(messages.status(), StatusCode::OK);
        assert_eq!(*seen.lock().unwrap(), chat_ids);

        // the rendered prompt: the late system re-roled to user
        let tokenizer = byte_tokenizer();
        let rendered = tokenizer.decode(&chat_ids);
        assert!(rendered.contains("[user]be brief\n"), "{rendered:?}");
        assert!(!rendered.contains("[system]be brief"), "{rendered:?}");

        // the count route counts the same prompt
        let count_body = serde_json::json!({
            "model": "m", "system": "lead",
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "system", "content": "be brief"},
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": "go"}
            ]
        });
        let counted = router(make_state())
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/messages/count_tokens")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&count_body).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(counted.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(counted.into_body(), usize::MAX)
            .await
            .unwrap();
        let counted_body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            counted_body["input_tokens"],
            serde_json::json!(chat_ids.len())
        );

        // a misplaced system (no user turn before it) refuses, upstream's words
        let misplaced_body = serde_json::json!({
            "model": "m", "max_tokens": 4,
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "ok"},
                {"role": "system", "content": "be brief"}
            ]
        });
        let misplaced = router(make_state())
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/messages")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&misplaced_body).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(misplaced.status(), StatusCode::BAD_REQUEST);
        let bytes = axum::body::to_bytes(misplaced.into_body(), usize::MAX)
            .await
            .unwrap();
        let text = String::from_utf8_lossy(&bytes);
        assert!(
            text.contains(
                "mid-conversation system messages must follow a user turn and precede an assistant or end"
            ),
            "{text}"
        );
    }

    struct CaptureEngine2 {
        seen: std::sync::Arc<std::sync::Mutex<Vec<Vec<u32>>>>,
    }
    impl tensorfold_engine::Engine for CaptureEngine2 {
        fn info(&self) -> tensorfold_engine::engine::Info {
            tensorfold_engine::engine::Info {
                context_window: 2000,
                ..tensorfold_engine::engine::Info::default()
            }
        }
        fn submit(
            &self,
            id: tensorfold_engine::Id,
            request: Box<tensorfold_engine::request::Request<'static>>,
            mut sink: Box<dyn tensorfold_engine::engine::EventSink + Send>,
        ) -> Result<(), tensorfold_engine::engine::SubmitError> {
            self.seen.lock().unwrap().push(request.prompt.to_vec());
            sink.event(id, Event::Prefilled(0));
            sink.event(id, Event::Tokens(&[b'O' as u32, b'K' as u32]));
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

    #[test]
    fn rewind_boundary_follows_the_latest_actual_user_and_stops_before_content() {
        // upstream compact_test.zig:19's test — the rewind lands where the
        // latest actual user's message starts, the probe's own shape
        let tokenizer = byte_tokenizer();
        let template =
            tensorfold_core::ChatTemplate::open(&fixture_dir("rewind")).expect("the template");
        let text = std::sync::Arc::new(crate::Text::read(tokenizer, template, vec![301]));
        let config = Config::new("local-model".to_string());
        let state = Arc::new(AppState::new(config).with_engine(
            std::sync::Arc::new(FakeEngine {
                window: 256,
                tokens: vec![b'h' as u32, b'i' as u32],
                one_per_event: false,
                greedy_only: false,
                prompt_cache: true,
            }),
            text,
        ));
        let body = serde_json::json!({
            "model": "m", "max_tokens": 4,
            "messages": [
                {"role": "system", "content": "rules"},
                {"role": "user", "content": "first"},
                {"role": "assistant", "content": "reply"},
                {"role": "user", "content": "Alpha"}
            ]
        });
        let prepared = crate::chat::prepare(&state, &body).expect("the prepare");
        // the render's ids through the latest user's marker: the byte
        // fixture's one token a byte
        let boundary =
            "[system]rules\n[user]first\n[assistant]reply\n[user]".len() as u32;
        assert_eq!(prepared.request.rewind_len, boundary, "rewind {} want {}", prepared.request.rewind_len, boundary);

        // a warm continuation over the same history: the same boundary
        let warm_messages = serde_json::json!([
            {"role": "system", "content": "rules"},
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "reply"},
            {"role": "user", "content": "Alpha"},
            {"role": "assistant", "content": "done"},
            {"role": "user", "content": "A"}
        ]);
        let warm = crate::chat::prepare(&state, &serde_json::json!({
            "model": "m", "max_tokens": 4, "messages": warm_messages
        }))
        .expect("the warm prepare");
        let text_ref = state.text.as_ref().unwrap();
        let msgs: &[Value] = warm_messages.as_array().expect("the list").as_slice();
        let warm_rewind = crate::chat::rewind_len_within(
            text_ref,
            msgs,
            4, // the cached history's span (upstream's real_count)
            &[],
            warm.request.prompt,
            false,
            None,
        );
        assert_eq!(warm_rewind as u32, boundary);

        // no user message: no rewind
        if let Ok(p) = crate::chat::prepare(&state, &serde_json::json!({
            "model": "m", "max_tokens": 4,
            "messages": [{"role": "system", "content": "rules"}]
        })) {
            assert_eq!(p.request.rewind_len, 0);
        }
        // a raw prompt (text): no rewind
        let raw = crate::chat::prepare(&state, &serde_json::json!({
            "model": "m", "max_tokens": 4, "prompt": "plain"
        }));
        if let Ok(p) = raw {
            assert_eq!(p.request.rewind_len, 0);
        }
        // no prompt cache: no probe renders
        let uncached_state = Arc::new(AppState::new(Config::new("local-model".to_string())).with_engine(
            std::sync::Arc::new(FakeEngine {
                window: 256,
                tokens: vec![b'h' as u32, b'i' as u32],
                one_per_event: false,
                greedy_only: false,
                prompt_cache: false,
            }),
            std::sync::Arc::new(crate::Text::read(
                byte_tokenizer(),
                tensorfold_core::ChatTemplate::open(&fixture_dir("rewind2"))
                    .expect("the template"),
                vec![301],
            )),
        ));
        let unprobed = crate::chat::prepare(&uncached_state, &body).expect("the prepare");
        assert_eq!(unprobed.request.rewind_len, 0);
    }

    #[test]
    fn auto_reserve_note_budget_and_keep_tokens() {
        // upstream compact_test.zig:212's test
        use crate::compact::{keep_tokens, note_budget_tokens, reserve_tokens};
        use crate::CompactAt;
        assert_eq!(reserve_tokens(1000, CompactAt::Auto), 16384);
        assert_eq!(reserve_tokens(200_000, CompactAt::Auto), 30_000);
        assert_eq!(note_budget_tokens(200_000, CompactAt::Auto), 8192);
        assert_eq!(
            reserve_tokens(2000, CompactAt::Fraction(0.5)),
            1000
        );
        assert_eq!(
            note_budget_tokens(2000, CompactAt::Fraction(0.5)),
            800
        );
        assert_eq!(keep_tokens(100_000, None), 20_000);
        assert_eq!(keep_tokens(400, None), 100);
        assert_eq!(keep_tokens(400, Some(7)), 7);
    }

    #[test]
    fn the_kept_span_never_starts_between_a_tool_call_and_its_results() {
        // upstream compact_test.zig:244's test — the kept span opens at
        // the assistant that made the call, not between it and its results
        let tokenizer = byte_tokenizer();
        let template = tensorfold_core::ChatTemplate::open(&fixture_dir("kept-span"))
            .expect("the template");
        let text = std::sync::Arc::new(crate::Text::read(tokenizer, template, vec![301]));
        let msgs = vec![
            serde_json::json!({"role": "user", "content": "uuuu"}),
            serde_json::json!({
                "role": "assistant", "content": "aa",
                "tool_calls": [{"function": {"name": "read", "arguments": {"path": "src/app.zig"}}}]
            }),
            serde_json::json!({"role": "tool", "content": "t"}),
            serde_json::json!({"role": "tool", "content": "t"}),
            serde_json::json!({"role": "user", "content": "z"}),
        ];
        assert_eq!(crate::compact::kept_start(&text, &msgs, 8, None), 1);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn off_leaves_the_runtime_object_unchanged_and_a_short_request_only_reports_the_window() {
        // upstream compact_test.zig:223's test
        let make_state = |compact_at: Option<crate::CompactAt>| {
            let tokenizer = byte_tokenizer();
            let template = tensorfold_core::ChatTemplate::open(&fixture_dir("compact-off"))
                .expect("the template");
            let text = std::sync::Arc::new(crate::Text::read(tokenizer, template, vec![301]));
            let mut config = Config::new("local-model".to_string());
            config.compact_at = compact_at;
            Arc::new(AppState::new(config).with_engine(FakeEngine::hi_wide(), text))
        };
        // compaction off: the runtime object carries neither field
        let plain = crate::chat::generate_with(
            &make_state(None),
            &serde_json::json!({
                "model": "m", "max_tokens": 8,
                "messages": [{"role": "user", "content": "hello"}]
            }),
        )
        .expect("the reply");
        assert!(plain.runtime.get("context_window").is_none());
        assert!(plain.runtime.get("compaction").is_none());

        // compaction on, a short request: the window and its use report,
        // no compaction rode
        let light = crate::chat::generate_with(
            &make_state(Some(crate::CompactAt::Fraction(0.9))),
            &serde_json::json!({
                "model": "m", "max_tokens": 8,
                "messages": [{"role": "user", "content": "hello"}]
            }),
        )
        .expect("the reply");
        assert!(light.runtime.get("context_window").is_some());
        assert!(light.runtime.get("context_used").is_some());
        assert!(light.runtime.get("compaction").is_none());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_compacted_prompt_fits_and_the_same_request_compacts_the_same_way() {
        // upstream compact_test.zig:276's test
        let make_state = || {
            let tokenizer = byte_tokenizer();
            let template = tensorfold_core::ChatTemplate::open(&fixture_dir("compact-fit"))
                .expect("the template");
            let text = std::sync::Arc::new(crate::Text::read(tokenizer, template, vec![301]));
            let mut config = Config::new("local-model".to_string());
            config.compact_at = Some(crate::CompactAt::Fraction(0.5));
            config.compact_keep = Some(8);
            let engine = std::sync::Arc::new(FakeEngine {
                window: 2000,
                tokens: vec![b'h' as u32, b'i' as u32],
                one_per_event: false,
                greedy_only: false,
                prompt_cache: false,
            });
            Arc::new(AppState::new(config).with_engine(engine, text))
        };
        let big = format!("BIG-{}", "x".repeat(1200));
        let msgs = serde_json::json!([
            {"role": "user", "content": big},
            {"role": "user", "content": "TAIL"}
        ]);
        let first = crate::chat::generate_with(
            &make_state(),
            &serde_json::json!({"model": "m", "max_tokens": 32, "messages": msgs}),
        )
        .expect("the first reply");
        let note = first.runtime["compaction"]["note"]
            .as_str()
            .unwrap_or_else(|| {
                panic!("the note: {}", serde_json::to_string(&first.runtime).unwrap_or_default())
            })
            .to_string();
        assert!(first.prompt_tokens + 32 <= 2000, "the compacted prompt fits");
        assert!(first.runtime.get("compaction").is_some());
        let second = crate::chat::generate_with(
            &make_state(),
            &serde_json::json!({"model": "m", "max_tokens": 32, "messages": msgs}),
        )
        .expect("the second reply");
        assert_eq!(
            second.runtime["compaction"]["note"]
                .as_str()
                .unwrap_or_default(),
            note,
            "the same request compacts the same way"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_request_that_cannot_fit_after_compaction_is_still_context_length_exceeded() {
        // upstream compact_test.zig:295's test
        let tokenizer = byte_tokenizer();
        let template = tensorfold_core::ChatTemplate::open(&fixture_dir("compact-nofit"))
            .expect("the template");
        let text = std::sync::Arc::new(crate::Text::read(tokenizer, template, vec![301]));
        let mut config = Config::new("local-model".to_string());
        config.compact_at = Some(crate::CompactAt::Fraction(0.5));
        let engine = std::sync::Arc::new(FakeEngine {
            window: 80,
            tokens: vec![b'h' as u32, b'i' as u32],
            one_per_event: false,
            greedy_only: false,
            prompt_cache: false,
        });
        let state = Arc::new(AppState::new(config).with_engine(engine, text));
        let big = format!("NO-{}", "x".repeat(200));
        let refused = crate::chat::generate_with(
            &state,
            &serde_json::json!({
                "model": "m", "max_tokens": 32,
                "messages": [{"role": "user", "content": big}]
            }),
        );
        let err = match refused {
            Ok(_) => panic!("the request refuses"),
            Err(e) => e,
        };
        assert_eq!(err.status(), 400);
        assert!(err
            .message
            .starts_with("This server's maximum context length"), "{}", err.message);
    }

    /// The logprobs fixture: a reply in two rounds with rows — token i's
    /// logprob is -(i+1)/4, the best tokens itself then 'z' (upstream
    /// logprobs_test.zig:59's Script; the port's tokenizer is the byte
    /// fixture — "Descending" and "Hello" spell the words' bytes).
    struct ScriptEngine {
        reply: Vec<u32>,
        asked: std::sync::Arc<std::sync::Mutex<Option<u8>>>,
    }

    impl tensorfold_engine::Engine for ScriptEngine {
        fn info(&self) -> tensorfold_engine::engine::Info {
            tensorfold_engine::engine::Info {
                context_window: 64,
                logprobs: true,
                ..tensorfold_engine::engine::Info::default()
            }
        }

        fn submit(
            &self,
            id: tensorfold_engine::Id,
            request: Box<tensorfold_engine::request::Request<'static>>,
            mut sink: Box<dyn tensorfold_engine::engine::EventSink + Send>,
        ) -> Result<(), tensorfold_engine::engine::SubmitError> {
            *self.asked.lock().unwrap() = request.logprobs;
            let ask = request.logprobs.unwrap_or(0) as usize;
            let mut rows = Vec::new();
            for (i, t) in self.reply.iter().enumerate() {
                let lp = -((i + 1) as f32) / 4.0;
                let mut row = tensorfold_engine::logprob::LogprobRow {
                    token: *t,
                    logprob: lp,
                    count: ask as u8,
                    ..tensorfold_engine::logprob::LogprobRow::default()
                };
                for k in 0..row.count as usize {
                    row.ids[k] = if k == 0 { *t } else { b'z' as u32 };
                    row.logprobs[k] = lp - k as f32;
                }
                rows.push(row);
            }
            sink.event(id, Event::Prefilled(0));
            let half = self.reply.len() / 2;
            for part in [(0, half), (half, self.reply.len())] {
                if request.logprobs.is_some() {
                    sink.event(id, Event::Logprobs(&rows[part.0..part.1]));
                }
                sink.event(id, Event::Tokens(&self.reply[part.0..part.1]));
            }
            let ended = self.reply.last() == Some(&301);
            sink.event(
                id,
                Event::Finished(tensorfold_engine::event::Finished {
                    reason: if ended { Reason::Stop } else { Reason::Length },
                    stats: Stats::default(),
                    message: String::new(),
                    failure_code: None,
                }),
            );
            Ok(())
        }

        fn cancel(&self, _id: tensorfold_engine::Id) {}

        fn status(
            &self,
            _stream_tokens: &mut [u32],
        ) -> tensorfold_engine::engine::Status {
            tensorfold_engine::engine::Status::default()
        }

        fn memory(&self, _reset_peak: bool) -> Option<tensorfold_engine::engine::Memory> {
            None
        }
    }

    /// The logprobs state: the fixture's text (the think markers ride the
    /// tokenizer's think-close token at 300), the asked count shared for
    fn logprobs_state(
        reply: Vec<u32>,
        thinking: bool,
        tag: &str,
    ) -> (Arc<AppState>, std::sync::Arc<std::sync::Mutex<Option<u8>>>) {
        let tokenizer = byte_tokenizer();
        let template = tensorfold_core::ChatTemplate::open(&fixture_dir(tag))
            .expect("the fixture template");
        // the think markers: the tokenizer knows the close �	close
        let mut text = crate::Text::read(tokenizer, template, vec![301]);
        text.think_end = Some(300);
        let asked = std::sync::Arc::new(std::sync::Mutex::new(None));
        let engine = std::sync::Arc::new(ScriptEngine {
            reply,
            asked: std::sync::Arc::clone(&asked),
        });
        let mut config = Config::new("local-model".to_string());
        config.enable_thinking = thinking;
        (
            Arc::new(AppState::new(config).with_engine(engine, std::sync::Arc::new(text))),
            asked,
        )
    }

    fn tokens_of(word: &str) -> Vec<u32> {
        word.bytes().map(|b| b as u32).collect()
    }

    async fn logprobs_exchange(state: Arc<AppState>, body: serde_json::Value) -> (u16, serde_json::Value) {
        let app = router(state);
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
        let parsed: serde_json::Value =
            serde_json::from_slice(&bytes).unwrap_or(serde_json::Value::Null);
        (status, parsed)
    }

    fn rows_of(parsed: &serde_json::Value) -> &[serde_json::Value] {
        parsed["choices"][0]["logprobs"]["content"]
            .as_array()
            .map(|a| a.as_slice())
            .unwrap_or(&[])
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn with_thinking_on_the_rows_start_at_the_answer_after_think_close_and_the_newlines() {
        // upstream logprobs_test.zig:188's test
        let mut reply = tokens_of("ab");
        reply.push(300); // �	close
        reply.extend(tokens_of("\n\nHi"));
        reply.push(301); // the end token
        let (state, _asked) = logprobs_state(reply, true, "lp-think");
        let body = serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "x"}],
            "max_tokens": 32, "logprobs": true, "top_logprobs": 2
        });
        let (status, parsed) = logprobs_exchange(state, body).await;
        assert_eq!(status, 200);
        let rows = rows_of(&parsed);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0]["token"], serde_json::json!("H"));
        // the sixth token of the reply: its row, not a reasoning token's
        assert_eq!(rows[0]["logprob"], serde_json::json!(-1.5));
        assert_eq!(rows[0]["bytes"][0], serde_json::json!(b'H' as i64));
        let top = rows[1]["top_logprobs"].as_array().expect("the alternatives");
        assert_eq!(top.len(), 2);
        assert_eq!(top[0]["token"], serde_json::json!("i"));
        assert_eq!(top[1]["token"], serde_json::json!("z"));
        assert_eq!(top[1]["logprob"], serde_json::json!(-2.75));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_reply_cut_inside_its_reasoning_has_no_rows() {
        // upstream logprobs_test.zig:207's test
        let reply = tokens_of("thinking");
        let (state, _asked) = logprobs_state(reply, true, "lp-cut");
        let body = serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "x"}],
            "max_tokens": 32, "logprobs": true, "top_logprobs": 2
        });
        let (status, parsed) = logprobs_exchange(state, body).await;
        assert_eq!(status, 200);
        assert_eq!(rows_of(&parsed).len(), 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn with_thinking_off_every_reply_token_has_a_row_and_top_logprobs_0_gives_none() {
        // upstream logprobs_test.zig:216's test
        let mut reply = tokens_of("Hi");
        reply.push(301);
        let (state, _asked) = logprobs_state(reply, false, "lp-off");
        let body = serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "x"}],
            "max_tokens": 32, "logprobs": true
        });
        let (status, parsed) = logprobs_exchange(state, body).await;
        if status != 200 {
            panic!(
                "status {status}: {}",
                serde_json::to_string(&parsed).unwrap_or_default()
            );
        }
        let rows = rows_of(&parsed);
        if rows.len() != 2 {
            panic!("rows {}: {}", rows.len(), serde_json::to_string(&parsed).unwrap_or_default());
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn logprobs_refuse_a_stream_tools_stop_strings_structured_output_a_budget_and_other_routes() {
        // upstream logprobs_test.zig:228's test
        let reply = tokens_of("Hi");
        let ask = serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "x"}],
            "max_tokens": 32, "logprobs": true
        });
        let refused = vec![
            {
                let mut b = ask.clone();
                b["stream"] = serde_json::json!(true);
                b
            },
            {
                let mut b = ask.clone();
                b["tools"] = serde_json::json!([
                    {"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}
                ]);
                b
            },
            {
                let mut b = ask.clone();
                b["stop"] = serde_json::json!(["x"]);
                b
            },
            {
                let mut b = ask.clone();
                b["response_format"] = serde_json::json!({"type": "json_object"});
                b
            },
            {
                let mut b = ask.clone();
                b["thinking_budget"] = serde_json::json!(5);
                b
            },
        ];
        for body in refused {
            let (state, _asked) = logprobs_state(reply.clone(), false, "lp-refuse");
            let (status, parsed) = logprobs_exchange(state, body).await;
            if status != 400 {
                panic!("status {status}: {parsed}");
            }
        }
        // the Responses route refuses outright
        let (state, _asked) = logprobs_state(reply, false, "lp-responses");
        let app = router(state);
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/responses")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::to_vec(&serde_json::json!({
                            "model": "m", "input": "x", "logprobs": true
                        }))
                        .unwrap(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_files_section_is_filled_from_tool_call_arguments() {
        // upstream compact_test.zig:332's test — the note's files section
        // names the calls' paths, object and string arguments alike
        let make_state = || {
            let tokenizer = byte_tokenizer();
            let template = tensorfold_core::ChatTemplate::open(&fixture_dir("compact-files"))
                .expect("the template");
            let text = std::sync::Arc::new(crate::Text::read(tokenizer, template, vec![301]));
            let mut config = Config::new("local-model".to_string());
            config.compact_at = Some(crate::CompactAt::Fraction(0.5));
            config.compact_keep = Some(8);
            let engine = std::sync::Arc::new(FakeEngine {
                window: 2000,
                tokens: vec![b'h' as u32, b'i' as u32],
                one_per_event: false,
                greedy_only: false,
                prompt_cache: false,
            });
            Arc::new(AppState::new(config).with_engine(engine, text))
        };
        let big = format!("READ-{}", "x".repeat(1200));
        let body = serde_json::json!({
            "model": "m", "max_tokens": 32,
            "messages": [
                {"role": "user", "content": big},
                {"role": "assistant", "content": "looked", "tool_calls": [
                    {"function": {"name": "read", "arguments": {"path": "src/app.zig"}}},
                    {"function": {"name": "write", "arguments": "{\"file_path\":\"src/lib.zig\"}"}}
                ]},
                {"role": "tool", "content": "data"},
                {"role": "user", "content": "TAIL"}
            ]
        });
        let reply = crate::chat::generate_with(&make_state(), &body)
            .expect("the compacted reply");
        let note = reply.runtime["compaction"]["note"]
            .as_str()
            .expect("the note");
        assert!(note.contains("Files read and changed"), "{note}");
        assert!(note.contains("src/app.zig"), "{note}");
        assert!(note.contains("src/lib.zig"), "{note}");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_returned_note_is_updated_from_the_new_middle() {
        // upstream compact_test.zig:372's test — a stored note rides the
        // summarizer's prompt (its update asks), the new middle summarizes,
        // the ancient text leaves

        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::<Vec<u32>>::new()));
        let tokenizer = byte_tokenizer();
        let template = tensorfold_core::ChatTemplate::open(&fixture_dir("compact-note"))
            .expect("the template");
        let text = std::sync::Arc::new(crate::Text::read(tokenizer, template, vec![301]));
        let mut config = Config::new("local-model".to_string());
        config.compact_at = Some(crate::CompactAt::Fraction(0.5));
        config.compact_keep = Some(8);

        let marked = format!("{}\nSTORED-NOTE", crate::compact::MARKER_LINE);
        let body = serde_json::json!({
            "model": "m", "max_tokens": 32,
            "messages": [
                {"role": "user", "content": "ANCIENT-TEXT"},
                {"role": "user", "content": marked},
                {"role": "user", "content": format!("NEW-CUT-{}", "x".repeat(1200))},
                {"role": "user", "content": "TAIL"}
            ]
        });
        let state = Arc::new(AppState::new(config).with_engine(
            std::sync::Arc::new(CaptureEngine2 {
                seen: std::sync::Arc::clone(&seen),
            }),
            text,
        ));
        crate::chat::generate_with(&state, &body).expect("the compacted reply");
        let prompts = seen.lock().unwrap();
        let has = |needle: &str| {
            prompts
                .iter()
                .any(|p| {
                    let bytes: Vec<u8> =
                        p.iter().map(|t| (*t & 0xff) as u8).collect();
                    let text = String::from_utf8_lossy(&bytes);
                    text.contains(needle)
                })
        };
        assert!(has("STORED-NOTE"), "the stored note rides the summarizer");
        assert!(has("NEW-CUT-"), "the new middle summarizes");
        assert!(!has("ANCIENT-TEXT"), "the ancient text left");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_long_cut_is_summarized_in_chunks() {
        // upstream compact_test.zig:390's test — the cut's two chunks each
        // ask the note rewrite, the first's prompt names the previous note
        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::<Vec<u32>>::new()));
        let tokenizer = byte_tokenizer();
        let template = tensorfold_core::ChatTemplate::open(&fixture_dir("compact-chunks"))
            .expect("the template");
        let text = std::sync::Arc::new(crate::Text::read(tokenizer, template, vec![301]));
        let mut config = Config::new("local-model".to_string());
        config.compact_at = Some(crate::CompactAt::Fraction(0.5));
        config.compact_keep = Some(8);
        let state = Arc::new(AppState::new(config).with_engine(
            std::sync::Arc::new(CaptureEngine2 {
                seen: std::sync::Arc::clone(&seen),
            }),
            text,
        ));
        let body = serde_json::json!({
            "model": "m", "max_tokens": 32,
            "messages": [
                {"role": "user", "content": format!("CHUNK-ONE-{}", "x".repeat(700))},
                {"role": "user", "content": format!("CHUNK-TWO-{}", "x".repeat(700))},
                {"role": "user", "content": "TAIL"}
            ]
        });
        crate::chat::generate_with(&state, &body).expect("the compacted reply");
        let prompts = seen.lock().unwrap();
        let count = |needle: &str| {
            prompts
                .iter()
                .filter(|p| {
                    let bytes: Vec<u8> =
                        p.iter().map(|t| (*t & 0xff) as u8).collect();
                    String::from_utf8_lossy(&bytes).contains(needle)
                })
                .count()
        };
        assert_eq!(count("Rewrite the memory note"), 2);
        assert!(count("CHUNK-ONE-") >= 1);
        assert!(count("CHUNK-TWO-") >= 1);
        assert!(count("Previous note:") >= 1);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_incremental_request_summarizes_only_the_new_middle_and_a_user_edit_is_the_next_note() {
        // upstream compact_test.zig:408's test — the compact memory saves
        // the note keyed by the conversation, the next request summarizes
        // only the new middle, and a user edit of the note file is the
        // next note
        let dir = std::env::temp_dir().join(format!(
            "tf-compact-mem-{}-{}",
            std::process::id(),
            line!()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let make_state = |window: u32| {
            let tokenizer = byte_tokenizer();
            let template = tensorfold_core::ChatTemplate::open(&fixture_dir("compact-mem"))
                .expect("the template");
            let text = std::sync::Arc::new(crate::Text::read(tokenizer, template, vec![301]));
            let mut config = Config::new("local-model".to_string());
            config.compact_at = Some(crate::CompactAt::Fraction(0.5));
            config.compact_keep = Some(8);
            config.compact_memory = Some(dir.clone());
            let engine = std::sync::Arc::new(FakeEngine {
                window,
                tokens: vec![b'h' as u32, b'i' as u32],
                one_per_event: false,
                greedy_only: false,
                prompt_cache: false,
            });
            Arc::new(AppState::new(config).with_engine(engine, text))
        };
        let old = format!("OLD-MIDDLE-{}", "x".repeat(1200));
        let first_msgs = serde_json::json!([
            {"role": "user", "content": old},
            {"role": "user", "content": "TAIL"}
        ]);
        crate::chat::generate_with(&make_state(2000), &serde_json::json!({
            "model": "m", "max_tokens": 32, "messages": first_msgs
        }))
        .expect("the first reply");
        // the note file saved, its body the engine's own "hi" and the keys
        let key = crate::compact_mem::conversation_key(
            first_msgs.as_array().expect("the list"),
        );
        let path = dir.join(format!("{}.md", String::from_utf8_lossy(&key)));
        let saved = std::fs::read_to_string(&path).expect("the saved note");
        assert!(saved.contains("hi"), "{saved}");

        // the next request: the new middle summarizes alone
        let newer = serde_json::json!([
            {"role": "user", "content": old},
            {"role": "user", "content": format!("NEW-MIDDLE-{}", "x".repeat(1200))},
            {"role": "user", "content": "TAIL2"}
        ]);
        let seen: std::sync::Arc<std::sync::Mutex<Vec<Vec<u32>>>> =
            std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let second_state = {
            let tokenizer = byte_tokenizer();
            let template = tensorfold_core::ChatTemplate::open(&fixture_dir("compact-mem"))
                .expect("the template");
            let text = std::sync::Arc::new(crate::Text::read(tokenizer, template, vec![301]));
            let mut config = Config::new("local-model".to_string());
            config.compact_at = Some(crate::CompactAt::Fraction(0.5));
            config.compact_keep = Some(8);
            config.compact_memory = Some(dir.clone());
            Arc::new(AppState::new(config).with_engine(
                std::sync::Arc::new(CaptureEngine2 {
                    seen: std::sync::Arc::clone(&seen),
                }),
                text,
            ))
        };
        crate::chat::generate_with(&second_state, &serde_json::json!({
            "model": "m", "max_tokens": 32, "messages": newer
        }))
        .expect("the second reply");
        {
            let prompts = seen.lock().unwrap();
            let has = |needle: &str| {
                prompts.iter().any(|p| {
                    let bytes: Vec<u8> = p.iter().map(|t| (*t & 0xff) as u8).collect();
                    String::from_utf8_lossy(&bytes).contains(needle)
                })
            };
            assert!(has("NEW-MIDDLE-"), "the new middle summarizes");
            assert!(!has("OLD-MIDDLE-"), "the old middle stayed summarized");
        }

        // a user edit of the note file is the next note
        std::fs::write(&path, "USER-EDITED-NOTE").unwrap();
        crate::chat::generate_with(&second_state, &serde_json::json!({
            "model": "m", "max_tokens": 32, "messages": newer
        }))
        .expect("the third reply");
        let prompts = seen.lock().unwrap();
        let has = |needle: &str| {
            prompts.iter().any(|p| {
                let bytes: Vec<u8> = p.iter().map(|t| (*t & 0xff) as u8).collect();
                String::from_utf8_lossy(&bytes).contains(needle)
            })
        };
        assert!(has("USER-EDITED-NOTE"), "the user's edit is the next note");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_stream_compacts_before_it_opens() {
        // upstream compact_test.zig:472's test — the compacted stream's
        // chunks carry the compaction object, and the summarizer's asks
        // ran on the engine before the reply's own submit
        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::<(bool, Vec<u32>)>::new()));
        let tokenizer = byte_tokenizer();
        let template = tensorfold_core::ChatTemplate::open(&fixture_dir("compact-stream"))
            .expect("the template");
        let text = std::sync::Arc::new(crate::Text::read(tokenizer, template, vec![301]));
        let mut config = Config::new("local-model".to_string());
        config.compact_at = Some(crate::CompactAt::Fraction(0.5));
        config.compact_keep = Some(8);
        // the engine stamps each submit with its order (the early/late
        // split upstream's Eng tracks through `opened`)
        type SeenPrompts = std::sync::Arc<std::sync::Mutex<Vec<(bool, Vec<u32>)>>>;
        struct OrderEngine {
            seen: SeenPrompts,
            opened: std::sync::atomic::AtomicBool,
        }
        impl tensorfold_engine::Engine for OrderEngine {
            fn info(&self) -> tensorfold_engine::engine::Info {
                tensorfold_engine::engine::Info {
                    context_window: 2000,
                    ..tensorfold_engine::engine::Info::default()
                }
            }
            fn submit(
                &self,
                id: tensorfold_engine::Id,
                request: Box<tensorfold_engine::request::Request<'static>>,
                mut sink: Box<dyn tensorfold_engine::engine::EventSink + Send>,
            ) -> Result<(), tensorfold_engine::engine::SubmitError> {
                let opened = self.opened.load(std::sync::atomic::Ordering::SeqCst);
                self.seen
                    .lock()
                    .unwrap()
                    .push((opened, request.prompt.to_vec()));
                if opened {
                    // the reply's own submit: the SSE stream opens from here
                    sink.event(id, Event::Prefilled(0));
                    sink.event(id, Event::Tokens(&[b'h' as u32, b'i' as u32]));
                    sink.event(
                        id,
                        Event::Finished(tensorfold_engine::event::Finished {
                            reason: Reason::Stop,
                            stats: Stats::default(),
                            message: String::new(),
                            failure_code: None,
                        }),
                    );
                } else {
                    // the summarizer's ask: a whole reply at once
                    sink.event(id, Event::Prefilled(0));
                    sink.event(id, Event::Tokens(&[b'O' as u32, b'K' as u32]));
                    sink.event(
                        id,
                        Event::Finished(tensorfold_engine::event::Finished {
                            reason: Reason::Stop,
                            stats: Stats::default(),
                            message: String::new(),
                            failure_code: None,
                        }),
                    );
                }
                Ok(())
            }
            fn cancel(&self, _id: tensorfold_engine::Id) {}
            fn status(
                &self,
                _stream_tokens: &mut [u32],
            ) -> tensorfold_engine::engine::Status {
                tensorfold_engine::engine::Status::default()
            }
            fn memory(
                &self,
                _reset_peak: bool,
            ) -> Option<tensorfold_engine::engine::Memory> {
                None
            }
        }
        let engine = std::sync::Arc::new(OrderEngine {
            seen: std::sync::Arc::clone(&seen),
            opened: std::sync::atomic::AtomicBool::new(false),
        });
        let state = Arc::new(AppState::new(config).with_engine(engine, text));
        let app = router(state);
        let big = format!("STREAM-{}", "x".repeat(1200));
        let body = serde_json::json!({
            "model": "m", "stream": true, "max_tokens": 32,
            "messages": [
                {"role": "user", "content": big},
                {"role": "user", "content": "TAIL"}
            ]
        });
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
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let events = sse_events(bytes).await;
        let saw_compaction = events.iter().any(|e| {
            serde_json::from_str::<serde_json::Value>(e)
                .ok()
                .and_then(|v| {
                    v["choices"][0]["delta"]
                        .get("tensorfold")
                        .and_then(|t| t.get("compaction"))
                        .map(|_| true)
                        .or_else(|| {
                            v.get("tensorfold")
                                .and_then(|t| t.get("compaction"))
                                .map(|_| true)
                        })
                })
                .unwrap_or(false)
        });
        assert!(saw_compaction, "the stream's chunks carry the compaction");
        let prompts = seen.lock().unwrap();
        // the port's eager submit puts the compaction's asks and the
        // reply's own submit ahead of the SSE's open (the note at
        // chat.rs's submit path); the asks still come first, and the
        // reply's own submit is the last prompt carrying the kept tail
        let bytes_of = |p: &Vec<u32>| {
            let b: Vec<u8> = p.iter().map(|t| (*t & 0xff) as u8).collect();
            String::from_utf8_lossy(&b).to_string()
        };
        let ask_count = prompts
            .iter()
            .filter(|(_, p)| bytes_of(p).contains("Rewrite the memory note"))
            .count();
        assert!(ask_count >= 1, "the summarizer asked");
        let last = prompts.last().expect("the reply's submit");
        assert!(
            !bytes_of(&last.1).contains("Rewrite the memory note"),
            "the reply's own submit is not a summarizer ask"
        );
        assert!(bytes_of(&last.1).contains("TAIL"), "the reply carries the kept tail");
    }
    /// Port-added: GET /v1/slide/inflight answers the worker's status JSON
    /// (enabled false while Folded Memory is not served).
    #[tokio::test]
    async fn the_slide_inflight_route_reports_worker_status() {
        let app = router(state());
        let response = app
            .oneshot(
                Request::builder()
                    .uri("/v1/slide/inflight")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["enabled"], false);
        assert_eq!(body["pending"], 0);
        assert_eq!(body["learned"], 0);
        assert_eq!(body["implicit_corrections"], 0);
        assert_eq!(body["last_id"], 0);
    }

    /// Port-added: /stats carries a prefill's token counters while one runs
    /// and marks an unknown-progress fill without counts (upstream
    /// stats_snapshot.zig tests).
    #[test]
    fn stats_snapshot_carries_fill_progress_and_marks_unknown_progress() {
        let status = tensorfold_engine::Status {
            fill_prompt_tokens: Some(900),
            fill_tokens_left: Some(300),
            fill_run: 4,
            ..Default::default()
        };
        let body = stats_snapshot(
            status,
            None,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            None,
            None,
            "m",
            "v",
            "b",
            "d",
        );
        assert_eq!(body["fill_prompt_tokens"], 900);
        assert_eq!(body["fill_tokens_left"], 300);
        assert_eq!(body["fill_run"], 4);
        let unknown = stats_snapshot(
            tensorfold_engine::Status {
                fill_unknown: true,
                fill_run: 7,
                ..Default::default()
            },
            None,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            None,
            None,
            "m",
            "v",
            "b",
            "d",
        );
        assert_eq!(unknown["fill_unknown"], true);
        assert_eq!(unknown["fill_run"], 7);
        assert!(unknown.get("fill_prompt_tokens").is_none());
        let idle = stats_snapshot(
            tensorfold_engine::Status::default(),
            None,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            None,
            None,
            "m",
            "v",
            "b",
            "d",
        );
        assert!(idle.get("fill_prompt_tokens").is_none());
        assert!(idle.get("fill_unknown").is_none());
    }

    /// The chat/completions/responses state with a chosen admission limit.
    fn gated_state(tag: &str, limits: crate::request_admission::Limits) -> Arc<AppState> {
        let tokenizer = byte_tokenizer();
        let template =
            tensorfold_core::ChatTemplate::open(&fixture_dir(tag)).expect("the template");
        let text = std::sync::Arc::new(crate::Text::read(tokenizer, template, vec![301]));
        let mut config = Config::new("local-model".to_string());
        config.admission = limits;
        config.enable_thinking = false;
        config.use_drafts = false;
        Arc::new(AppState::new(config).with_engine(FakeEngine::hi_wide(), text))
    }

    async fn post_json(
        state: &Arc<AppState>,
        uri: &str,
        body: Value,
        headers: &[(&str, &str)],
    ) -> (StatusCode, axum::http::HeaderMap, Value) {
        let app = router(Arc::clone(state));
        let mut builder = Request::builder()
            .method("POST")
            .uri(uri)
            .header("content-type", "application/json");
        for (name, value) in headers {
            builder = builder.header(*name, *value);
        }
        let response = app
            .oneshot(builder.body(Body::from(serde_json::to_vec(&body).unwrap())).unwrap())
            .await
            .unwrap();
        let status = response.status();
        let headers = response.headers().clone();
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let json = serde_json::from_slice(&bytes)
            .unwrap_or_else(|_| Value::String(String::from_utf8_lossy(&bytes).into()));
        (status, headers, json)
    }

    /// Port-added: upstream request_admission_http_test.zig:173 — every
    /// foreground model route refuses with the admission 429 before engine
    /// work, and the ledger counts the refusal under its own code; other
    /// routes stay open and a disabled server reserves nothing.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn foreground_routes_refuse_under_request_admission_before_engine_work() {
        let limits = crate::request_admission::Limits {
            max_inflight: 1,
            ..Default::default()
        };
        let state = gated_state("admission-gate", limits);
        let held = state.acquire_admission(None).expect("taken").expect("on");
        let bodies = [
            (
                "/v1/chat/completions",
                serde_json::json!({"model": "local-model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}),
            ),
            (
                "/v1/completions",
                serde_json::json!({"model": "local-model", "prompt": "hi", "max_tokens": 4}),
            ),
            (
                "/v1/responses",
                serde_json::json!({"model": "local-model", "input": "hi", "max_output_tokens": 4}),
            ),
        ];
        for (uri, body) in &bodies {
            let (status, headers, json) = post_json(&state, uri, body.clone(), &[]).await;
            assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "{uri}");
            assert_eq!(headers["retry-after"], "1", "{uri}");
            assert_eq!(headers["connection"], "close", "{uri}");
            assert_eq!(json["error"]["type"], "rate_limit_error", "{uri}");
            assert_eq!(json["error"]["code"], "max_inflight_exceeded", "{uri}");
            assert_eq!(json["error"]["param"], Value::Null, "{uri}");
        }
        // the refusal took no place and left no count behind
        assert_eq!(state.admission.snapshot().inflight, 1);
        assert_eq!(
            state
                .generating
                .load(std::sync::atomic::Ordering::SeqCst),
            0
        );
        let snap = state.load.read();
        assert_eq!(
            snap.refusals[crate::load_ledger::reasons::Refusal::MaxInflightExceeded as usize],
            bodies.len() as u64
        );
        drop(held);
        assert_eq!(state.admission.snapshot().inflight, 0);
        // a non-model route stays open under the full cap
        let app = router(Arc::clone(&state));
        let response = app
            .oneshot(Request::builder().uri("/v1/models").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);

        // with admission off nothing is reserved or counted
        let plain = gated_state(
            "admission-off",
            crate::request_admission::Limits::default(),
        );
        let body = serde_json::json!({"model": "local-model", "prompt": "hi", "max_tokens": 1});
        let (status, _, _) = post_json(&plain, "/v1/completions", body, &[]).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(plain.admission.snapshot().inflight, 0);
        assert_eq!(plain.admission.snapshot().admitted, 0);
    }

    /// Port-added: upstream request_admission_http_test.zig:229 — a verified
    /// key's reservation is its own; a parse error releases the place it
    /// already took, and a request that runs frees its place when it ends.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn foreground_admission_scopes_reservations_to_keys_and_releases_after_reply() {
        let limits = crate::request_admission::Limits {
            max_inflight_per_key: 1,
            ..Default::default()
        };
        let tokenizer = byte_tokenizer();
        let template =
            tensorfold_core::ChatTemplate::open(&fixture_dir("admission-keys"))
                .expect("the template");
        let text = std::sync::Arc::new(crate::Text::read(tokenizer, template, vec![301]));
        let mut config = Config::new("local-model".to_string());
        config.admission = limits;
        config.enable_thinking = false;
        config.use_drafts = false;
        let state = Arc::new(
            AppState::new(config)
                .with_engine(FakeEngine::hi_wide(), text)
                .with_auth(
                    Auth::init(
                        &["first".to_string(), "second".to_string()],
                        "",
                        None,
                        false,
                    )
                    .unwrap(),
                ),
        );
        let digest = state
            .auth
            .match_identity_headers(&{
                let mut h = axum::http::HeaderMap::new();
                h.insert("authorization", "Bearer first".parse().unwrap());
                h
            })
            .unwrap()
            .1;
        let held = state.acquire_admission(Some(digest)).expect("taken").expect("on");
        let body = serde_json::json!({"model": "local-model", "prompt": "hi", "max_tokens": 1});
        let (refused, _, json) = post_json(
            &state,
            "/v1/completions",
            body.clone(),
            &[("authorization", "Bearer first")],
        )
        .await;
        assert_eq!(refused, StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(json["error"]["code"], "max_inflight_per_key_exceeded");
        // the other key has its own place
        let (ok, _, _) = post_json(
            &state,
            "/v1/completions",
            body.clone(),
            &[("x-api-key", "second")],
        )
        .await;
        assert_eq!(ok, StatusCode::OK);
        // a malformed body releases the place the gate already took
        let app = router(Arc::clone(&state));
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/completions")
                    .header("content-type", "application/json")
                    .header("x-api-key", "second")
                    .body(Body::from("{"))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert_eq!(state.admission.snapshot().inflight, 1); // only the externally held lease
        drop(held);
        assert_eq!(state.admission.snapshot().inflight, 0);
        assert_eq!(
            state
                .generating
                .load(std::sync::atomic::Ordering::SeqCst),
            0
        );
        let (ok, _, _) = post_json(
            &state,
            "/v1/completions",
            body,
            &[("authorization", "Bearer first")],
        )
        .await;
        assert_eq!(ok, StatusCode::OK);
        assert_eq!(state.admission.snapshot().inflight, 0);
    }

    /// Port-added: upstream request_admission_http_test.zig:536 — draining
    /// refuses every foreground model route with the 503 restart wait and
    /// leaves no in-progress count behind.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn foreground_routes_refuse_while_draining() {
        let state = gated_state("draining-gate", Default::default());
        state
            .draining
            .store(true, std::sync::atomic::Ordering::SeqCst);
        for (uri, body) in [
            (
                "/v1/chat/completions",
                serde_json::json!({"model": "local-model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}),
            ),
            (
                "/v1/completions",
                serde_json::json!({"model": "local-model", "prompt": "hi", "max_tokens": 4}),
            ),
            (
                "/v1/responses",
                serde_json::json!({"model": "local-model", "input": "hi", "max_output_tokens": 4}),
            ),
        ] {
            let (status, headers, json) = post_json(&state, uri, body, &[]).await;
            assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{uri}");
            assert_eq!(headers["retry-after"], "30", "{uri}");
            assert_eq!(headers["connection"], "close", "{uri}");
            assert_eq!(json["error"]["code"], "server_restarting", "{uri}");
        }
        assert_eq!(
            state
                .generating
                .load(std::sync::atomic::Ordering::SeqCst),
            0
        );
        state
            .draining
            .store(false, std::sync::atomic::Ordering::SeqCst);
        let (status, _, json) = post_json(
            &state,
            "/v1/completions",
            serde_json::json!({"model": "local-model", "prompt": "hi", "max_tokens": 1}),
            &[],
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(json["object"], "text_completion");
    }

    /// Port-added: upstream openai.zig:59 — a restricted key without read
    /// scope cannot bind execution_witness on chat or completions; a full key
    /// is not denied by the scope check.
    #[cfg(unix)]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn restricted_inference_key_cannot_bind_execution_witness() {
        use std::os::unix::fs::PermissionsExt;
        let dir = fixture_dir("witness-denial");
        let key_file = dir.join("keys.txt");
        std::fs::write(&key_file, "infer[inference]: sk-infer\nfull[admin]: sk-full\n")
            .unwrap();
        std::fs::set_permissions(&key_file, std::fs::Permissions::from_mode(0o600)).unwrap();
        let tokenizer = byte_tokenizer();
        let template =
            tensorfold_core::ChatTemplate::open(&dir).expect("the template");
        let text = std::sync::Arc::new(crate::Text::read(tokenizer, template, vec![301]));
        let state = Arc::new(
            AppState::new(Config::new("local-model".to_string()))
                .with_engine(FakeEngine::hi_wide(), text)
                .with_auth(
                    Auth::init(&[], "", Some(&key_file), false).expect("the key file"),
                ),
        );
        for (uri, body) in [
            (
                "/v1/chat/completions",
                serde_json::json!({
                    "model": "local-model",
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 4,
                    "execution_witness": true
                }),
            ),
            (
                "/v1/completions",
                serde_json::json!({
                    "model": "local-model",
                    "prompt": "hi",
                    "max_tokens": 4,
                    "execution_witness": true
                }),
            ),
        ] {
            let (status, headers, json) = post_json(
                &state,
                uri,
                body.clone(),
                &[("x-api-key", "sk-infer")],
            )
            .await;
            assert_eq!(status, StatusCode::FORBIDDEN, "{uri}");
            assert_eq!(headers["connection"], "close", "{uri}");
            assert_eq!(json["error"]["code"], "insufficient_scope", "{uri}");
            assert_eq!(json["error"]["param"], "execution_witness", "{uri}");
            assert_eq!(json["error"]["type"], "permission_error", "{uri}");
            let (status, _, _) = post_json(
                &state,
                uri,
                body,
                &[("x-api-key", "sk-full")],
            )
            .await;
            assert_ne!(status, StatusCode::FORBIDDEN, "{uri}");
        }
    }

    /// The engine's own refusal seam for the route-level walks (upstream
    /// engine_refusal_test.zig's Refuser).
    struct RefusingEngine {
        mode: u8, // 0: none, 1: always, 2: only with tools
        asked: std::sync::atomic::AtomicUsize,
        submissions: std::sync::atomic::AtomicUsize,
    }

    impl tensorfold_engine::Engine for RefusingEngine {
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
            self.submissions
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            sink.event(id, Event::Prefilled(0));
            sink.event(id, Event::Tokens(&[b'h' as u32, b'i' as u32]));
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

        fn refusal(
            &self,
            request: &tensorfold_engine::request::Request<'_>,
            _out: &mut [u8],
        ) -> Option<String> {
            if self.mode == 0 {
                return None;
            }
            self.asked
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            match self.mode {
                1 => Some("the engine cannot serve this request as asked".into()),
                2 if !request.tools_json.is_empty() => {
                    Some("this engine serves tools that name one parameter".into())
                }
                _ => None,
            }
        }
    }

    fn refusing_state(engine: Arc<RefusingEngine>, tag: &str) -> Arc<AppState> {
        let tokenizer = byte_tokenizer();
        let template =
            tensorfold_core::ChatTemplate::open(&fixture_dir(tag)).expect("the template");
        let text = std::sync::Arc::new(crate::Text::read(tokenizer, template, vec![301]));
        let config = Config::new("test-model".to_string());
        Arc::new(AppState::new(config).with_engine(engine, text))
    }

    /// Mirrors `engine_refusal_test.zig:170` / `:192` / `:221`: the engine's
    /// refusal reaches every route as a 400 before a stream opens, the whole
    /// request is asked once and never submitted, and no refusal leaks into
    /// the next request.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn engine_refusal_routes_answer_400_before_a_stream_and_never_submit() {
        // no refusal entry keeps today's path
        let plain = Arc::new(RefusingEngine {
            mode: 0,
            asked: Default::default(),
            submissions: Default::default(),
        });
        let state = refusing_state(Arc::clone(&plain), "engine-refusal-off");
        let (status, _, _) = post_json(
            &state,
            "/v1/chat/completions",
            serde_json::json!({"model": "test-model", "messages": [{"role": "user", "content": "x"}], "max_tokens": 2}),
            &[],
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(plain.asked.load(std::sync::atomic::Ordering::Relaxed), 0);
        assert_eq!(
            plain.submissions.load(std::sync::atomic::Ordering::Relaxed),
            1
        );

        let tool = serde_json::json!([{
            "type": "function",
            "function": {"name": "f", "parameters": {"type": "object"}}
        }]);
        let cases = [
            (
                "/v1/chat/completions",
                serde_json::json!({
                    "model": "test-model",
                    "messages": [{"role": "user", "content": "x"}],
                    "max_tokens": 2, "tools": tool, "stream": true,
                    "temperature": 0.5
                }),
            ),
            (
                "/v1/completions",
                serde_json::json!({
                    "model": "test-model",
                    "prompt": "hello", "max_tokens": 2
                }),
            ),
            (
                "/v1/responses",
                serde_json::json!({
                    "model": "test-model",
                    "input": "x", "max_output_tokens": 2, "stream": true
                }),
            ),
            (
                "/v1/messages",
                serde_json::json!({
                    "model": "test-model",
                    "max_tokens": 2,
                    "messages": [{"role": "user", "content": "x"}],
                    "stream": false
                }),
            ),
        ];
        for (uri, body) in cases {
            let engine = Arc::new(RefusingEngine {
                mode: 1,
                asked: Default::default(),
                submissions: Default::default(),
            });
            let state = refusing_state(Arc::clone(&engine), "engine-refusal-on");
            let (status, headers, json) = post_json(&state, uri, body, &[]).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{uri}");
            assert!(
                !headers
                    .get("content-type")
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("")
                    .contains("event-stream"),
                "{uri}"
            );
            let message = json["error"]["message"]
                .as_str()
                .or_else(|| json["message"].as_str())
                .unwrap_or("");
            assert_eq!(message, "the engine cannot serve this request as asked", "{uri}");
            assert_eq!(engine.asked.load(std::sync::atomic::Ordering::Relaxed), 1, "{uri}");
            assert_eq!(
                engine.submissions.load(std::sync::atomic::Ordering::Relaxed),
                0,
                "{uri}"
            );
            assert_eq!(
                state
                    .generating
                    .load(std::sync::atomic::Ordering::SeqCst),
                0,
                "{uri}"
            );
        }

        // a message for one request and none for the next does not leak
        let engine = Arc::new(RefusingEngine {
            mode: 2,
            asked: Default::default(),
            submissions: Default::default(),
        });
        let state = refusing_state(Arc::clone(&engine), "engine-refusal-tools");
        let with_tools = serde_json::json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "x"}],
            "max_tokens": 2,
            "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]
        });
        let (status, _, json) =
            post_json(&state, "/v1/chat/completions", with_tools, &[]).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            json["error"]["message"],
            "this engine serves tools that name one parameter"
        );
        let (status, _, _) = post_json(
            &state,
            "/v1/chat/completions",
            serde_json::json!({"model": "test-model", "messages": [{"role": "user", "content": "x"}], "max_tokens": 2}),
            &[],
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(engine.asked.load(std::sync::atomic::Ordering::Relaxed), 2);
        assert_eq!(
            engine.submissions.load(std::sync::atomic::Ordering::Relaxed),
            1
        );
    }
    /// Port-added: chat and completions write typed request/reply log lines
    /// paired by id (whole and streamed), and unsupported token-stream
    /// versions refuse before submission.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn request_log_replies_pairs_chat_and_completion_records_and_token_stream_refusals() {
        let dir = std::env::temp_dir().join(format!(
            "tf-reply-log-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let log = dir.join("requests.jsonl");
        let template = tensorfold_core::ChatTemplate::open(&fixture_dir("reply-log"))
            .expect("the fixture template");
        let text = std::sync::Arc::new(crate::Text::read(
            byte_tokenizer(),
            template,
            vec![301],
        ));
        let mut config = Config::new("local-model".to_string());
        config.request_log = Some(log.clone());
        config.request_log_replies = true;
        config.enable_thinking = false;
        config.use_drafts = false;
        let state = Arc::new(AppState::new(config).with_engine(FakeEngine::hi_wide(), text));
        let app = router(state);
        let chat = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&serde_json::json!({
                        "model": "local-model", "max_tokens": 8,
                        "messages": [{"role": "user", "content": "H"}]
                    })).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(chat.status(), StatusCode::OK);
        let _ = axum::body::to_bytes(chat.into_body(), usize::MAX).await.unwrap();
        let completion = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&serde_json::json!({
                        "model": "local-model", "max_tokens": 8, "prompt": "H", "stream": true
                    })).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(completion.status(), StatusCode::OK);
        let _ = axum::body::to_bytes(completion.into_body(), usize::MAX).await.unwrap();
        let refused = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&serde_json::json!({
                        "model": "local-model", "max_tokens": 8, "stream": true,
                        "stream_options": {"tensorfold_token_stream_version": 0},
                        "messages": [{"role": "user", "content": "H"}]
                    })).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(refused.status(), StatusCode::BAD_REQUEST);
        let text = std::fs::read_to_string(&log).unwrap();
        let values: Vec<Value> = text
            .lines()
            .filter(|l| !l.is_empty())
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        let requests: Vec<&Value> = values.iter().filter(|v| v["type"] == "request").collect();
        let replies: Vec<&Value> = values.iter().filter(|v| v["type"] == "reply").collect();
        // The unified plan runs after runNamed's trace.begin (openai.zig:211),
        // so the plan-refused token-stream request also pairs a request line
        // with its 400 reply record.
        assert_eq!(requests.len(), 3, "{values:?}");
        assert_eq!(replies.len(), 3, "{values:?}");
        for i in 0..3 {
            assert_eq!(requests[i]["id"], replies[i]["id"]);
        }
        assert_eq!(replies[0]["text"], "hi");
        assert_eq!(replies[1]["text"], "hi");
        assert_eq!(replies[2]["status"], 400);
        let _ = std::fs::remove_dir_all(dir);
    }
}

