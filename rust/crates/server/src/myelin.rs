//! Live /myelin Web UI and /v1/myelin Open-Kernel HTTP + SSE API.
//!
//! Port of `zig/src/server/myelin.zig` (342 lines): the query parser, the
//! install permission refusal, the disabled-surface responses and the live
//! route bodies over the engine's Myelin control surface (`MyelinApi`),
//! reached through `LaneHost::with_myelin_api` when the served engine is a
//! lane host with a hook attached.

use crate::auth_scope::Scopes;
use axum::extract::{Extension, State};
use axum::http::{StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use serde_json::{Map, Value};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Duration;
use tensorfold_core::myelin_api::{MyelinApi, MyelinInstallSpec, MyelinMode};

/// Upstream: `myelin.zig:14  const disabled_json`.
pub const DISABLED_JSON: &str = "{\"enabled\":false,\"mode\":\"baseline\",\"message\":\"Start tensorfold serve with --myelin to enable the live TensorFold Myelin runtime.\"}";

/// The drain refusal's Retry-After seconds (`routes.zig:289`).
pub const RETRY_AFTER_S: u32 = 30;

/// Upstream: `myelin.zig:229  pub fn installRefusal`.
#[must_use]
pub fn install_refusal(auth_enabled: bool, scopes: Scopes) -> Option<&'static str> {
    if !auth_enabled {
        return Some(
            "{\"error\":{\"code\":\"keys_required\",\"message\":\"installing a kernel needs API keys: it runs inside the serving process\"}}",
        );
    }
    if !scopes.admin {
        return Some(
            "{\"error\":{\"code\":\"admin_required\",\"message\":\"installing a kernel needs an admin key\"}}",
        );
    }
    None
}

/// Upstream: `myelin.zig:258  fn parseQueryValue` (the value before `&`).
#[must_use]
pub fn parse_query_value<'a>(raw_path: &'a str, key: &str) -> Option<&'a str> {
    let q = raw_path.find('?')?;
    for pair in raw_path[q + 1..].split('&') {
        let Some(eq) = pair.find('=') else {
            continue;
        };
        if &pair[..eq] == key {
            return Some(&pair[eq + 1..]);
        }
    }
    None
}

/// Upstream: `myelin.zig:273  fn parseQueryU32`.
#[must_use]
pub fn parse_query_u32(raw_path: &str, key: &str) -> Option<u32> {
    parse_query_value(raw_path, key)?.parse::<u32>().ok()
}

/// Upstream: `myelin.zig:279  fn parseQueryU64`.
#[must_use]
pub fn parse_query_u64(raw_path: &str, key: &str) -> Option<u64> {
    parse_query_value(raw_path, key)?.parse::<u64>().ok()
}

fn json_reply(status: StatusCode, body: impl Into<String>) -> Response {
    (
        status,
        [("content-type", "application/json")],
        body.into(),
    )
        .into_response()
}

fn disabled() -> Response {
    json_reply(StatusCode::NOT_IMPLEMENTED, DISABLED_JSON)
}

/// Upstream `routes.sendDraining`: 503, Retry-After and Connection: close.
fn draining_response() -> Response {
    (
        StatusCode::SERVICE_UNAVAILABLE,
        [
            ("content-type", "application/json"),
            ("retry-after", "30"),
            ("connection", "close"),
        ],
        "{\"status\":\"draining\"}",
    )
        .into_response()
}

fn draining(state: &crate::AppState) -> Option<Response> {
    if state.draining.load(Ordering::SeqCst) {
        Some(draining_response())
    } else {
        None
    }
}

/// The engine's Myelin control surface, when the served host attached one.
fn with_api<R>(state: &crate::AppState, f: impl FnOnce(Option<&mut dyn MyelinApi>) -> R) -> R {
    let Some(engine) = state.engine.as_ref() else {
        return f(None);
    };
    let Some(host) = engine
        .as_any()
        .downcast_ref::<tensorfold_lanes::LaneHost>()
    else {
        return f(None);
    };
    host.with_myelin_api(f)
}

fn has_api(state: &crate::AppState) -> bool {
    with_api(state, |api| api.is_some())
}

/// An empty body is `{}` (upstream `readBodyOrRefuse` + `if (raw.len == 0)`).
fn body_json(bytes: &[u8]) -> Result<Value, ()> {
    if bytes.is_empty() {
        return Ok(Value::Object(Map::new()));
    }
    serde_json::from_slice::<Value>(bytes).map_err(|_| ())
}

fn raw_path(uri: &Uri) -> String {
    uri.path_and_query()
        .map_or_else(|| uri.path().to_string(), |p| p.to_string())
}

/// Upstream: `myelin.zig:355  fn parseJsonU32`.
fn json_u32(v: &Value, key: &str) -> Option<u32> {
    let n = v.get(key)?;
    if !(n.is_i64() || n.is_u64()) {
        return None;
    }
    n.as_u64().and_then(|x| u32::try_from(x).ok())
}

/// Upstream: `myelin.zig:362  fn parseJsonU8`.
fn json_u8(v: &Value, key: &str) -> Option<u8> {
    let n = v.get(key)?;
    if !(n.is_i64() || n.is_u64()) {
        return None;
    }
    n.as_u64().and_then(|x| u8::try_from(x).ok())
}

/// Upstream: `myelin.zig:369  fn parseJsonBool`.
fn json_bool(v: &Value, key: &str) -> Option<bool> {
    v.get(key)?.as_bool()
}

/// GET /myelin: the live dashboard is not embedded in the port yet; answer
/// the disabled page text instead of 404.
pub async fn view() -> Response {
    (
        StatusCode::OK,
        [("content-type", "text/html; charset=utf-8"), ("cache-control", "no-store")],
        "<!doctype html><title>TensorFold Myelin</title><p>Start tensorfold serve with --myelin to enable the live TensorFold Myelin runtime.</p>",
    )
        .into_response()
}

/// GET /v1/myelin/status: the full snapshot, or the disabled 200 without a hook.
pub async fn status(State(state): State<Arc<crate::AppState>>) -> Response {
    if let Some(r) = draining(&state) {
        return r;
    }
    if !has_api(&state) {
        return json_reply(StatusCode::OK, DISABLED_JSON);
    }
    let body = with_api(&state, |api| api.map(|a| a.status_json()));
    match body {
        Some(b) => json_reply(StatusCode::OK, b),
        None => json_reply(StatusCode::OK, DISABLED_JSON),
    }
}

/// GET /v1/myelin/source?id=N or ?open_id=N.
pub async fn source(State(state): State<Arc<crate::AppState>>, uri: Uri) -> Response {
    if let Some(r) = draining(&state) {
        return r;
    }
    if !has_api(&state) {
        return disabled();
    }
    let raw = raw_path(&uri);
    if let Some(oid) = parse_query_u32(&raw, "open_id") {
        let body = with_api(&state, |api| api.and_then(|a| a.source_open_json(oid)));
        return match body {
            Some(b) => json_reply(StatusCode::OK, b),
            None => json_reply(StatusCode::NOT_FOUND, "{\"error\":\"open_id not found\"}"),
        };
    }
    let Some(id) = parse_query_u32(&raw, "id") else {
        return json_reply(
            StatusCode::BAD_REQUEST,
            "{\"error\":\"missing or invalid id or open_id parameter\"}",
        );
    };
    let body = with_api(&state, |api| api.and_then(|a| a.source_json(id)));
    match body {
        Some(b) => json_reply(StatusCode::OK, b),
        None => json_reply(StatusCode::NOT_FOUND, "{\"error\":\"shape id not found\"}"),
    }
}

/// GET /v1/myelin/receipts: the mutation receipt ledger + chain verification.
pub async fn receipts(State(state): State<Arc<crate::AppState>>) -> Response {
    if let Some(r) = draining(&state) {
        return r;
    }
    if !has_api(&state) {
        return disabled();
    }
    match with_api(&state, |api| api.map(|a| a.receipts_json())) {
        Some(b) => json_reply(StatusCode::OK, b),
        None => disabled(),
    }
}

/// POST /v1/myelin/install: compiles Metal source into this serving process;
/// install only on a keyed server and for an admin key.
pub async fn install(
    State(state): State<Arc<crate::AppState>>,
    scopes: Option<Extension<Scopes>>,
    _uri: Uri,
    body: axum::body::Bytes,
) -> Response {
    let Ok(val) = body_json(&body) else {
        return json_reply(StatusCode::BAD_REQUEST, "{\"error\":\"invalid JSON body\"}");
    };
    if let Some(r) = draining(&state) {
        return r;
    }
    if !has_api(&state) {
        return disabled();
    }
    let scopes = scopes.map_or(crate::auth_scope::FULL, |Extension(s)| s);
    if let Some(refusal) = install_refusal(state.auth.enabled(), scopes) {
        return json_reply(StatusCode::FORBIDDEN, refusal);
    }
    let Some(source) = val.get("source").and_then(Value::as_str) else {
        return json_reply(StatusCode::BAD_REQUEST, "{\"error\":\"missing source string\"}");
    };
    let mut spec = MyelinInstallSpec {
        source,
        label: val.get("label").and_then(Value::as_str).unwrap_or("CUSTOM"),
        ..MyelinInstallSpec::default()
    };
    if let Some(v) = json_u32(&val, "shape_id") {
        spec.shape_id = v;
    }
    if let Some(v) = json_u32(&val, "open_id") {
        spec.open_id = v;
    }
    if spec.shape_id == 0 && spec.open_id == 0 {
        return json_reply(StatusCode::BAD_REQUEST, "{\"error\":\"expected shape_id or open_id\"}");
    }
    if let Some(v) = json_u8(&val, "row_mult") {
        spec.row_mult = v;
    }
    if let Some(v) = json_u8(&val, "tile_mult") {
        spec.tile_mult = v;
    }
    if let Some(v) = json_u8(&val, "sg_m") {
        spec.sg_m = v;
    }
    if let Some(v) = json_bool(&val, "compact_m1") {
        spec.compact_m1 = v;
    }
    if let Some(v) = json_bool(&val, "inline_sums") {
        spec.inline_sums = v;
    }
    if let Some(v) = json_bool(&val, "force_if_exact") {
        spec.force_if_exact = v;
    }
    match with_api(&state, |api| api.map(|a| a.install_json(spec))) {
        Some(b) => json_reply(StatusCode::OK, b),
        None => disabled(),
    }
}

/// POST /v1/myelin/uninstall: instant zero-recompile journal undo.
pub async fn uninstall(
    State(state): State<Arc<crate::AppState>>,
    body: axum::body::Bytes,
) -> Response {
    let Ok(val) = body_json(&body) else {
        return json_reply(StatusCode::BAD_REQUEST, "{\"error\":\"invalid JSON body\"}");
    };
    if let Some(r) = draining(&state) {
        return r;
    }
    if !has_api(&state) {
        return disabled();
    }
    let sid = json_u32(&val, "shape_id").unwrap_or(0);
    let oid = json_u32(&val, "open_id").unwrap_or(0);
    if sid == 0 && oid == 0 {
        return json_reply(StatusCode::BAD_REQUEST, "{\"error\":\"expected shape_id or open_id\"}");
    }
    match with_api(&state, |api| api.map(|a| a.uninstall_json(sid, oid))) {
        Some(b) => json_reply(StatusCode::OK, b),
        None => disabled(),
    }
}

/// POST /v1/myelin/check: execution witness proof, SHA-256 identity and journal depth.
pub async fn check(
    State(state): State<Arc<crate::AppState>>,
    body: axum::body::Bytes,
) -> Response {
    let Ok(val) = body_json(&body) else {
        return json_reply(StatusCode::BAD_REQUEST, "{\"error\":\"invalid JSON body\"}");
    };
    if let Some(r) = draining(&state) {
        return r;
    }
    if !has_api(&state) {
        return disabled();
    }
    let sid = json_u32(&val, "shape_id").unwrap_or(0);
    let oid = json_u32(&val, "open_id").unwrap_or(0);
    if sid == 0 && oid == 0 {
        return json_reply(StatusCode::BAD_REQUEST, "{\"error\":\"expected shape_id or open_id\"}");
    }
    match with_api(&state, |api| api.map(|a| a.check_json(sid, oid))) {
        Some(b) => json_reply(StatusCode::OK, b),
        None => disabled(),
    }
}

/// POST /v1/myelin/profile: arms one GPU hardware profile pass on the next token.
pub async fn profile(
    State(state): State<Arc<crate::AppState>>,
    _body: axum::body::Bytes,
) -> Response {
    if let Some(r) = draining(&state) {
        return r;
    }
    if !has_api(&state) {
        return disabled();
    }
    with_api(&state, |api| {
        if let Some(a) = api {
            a.request_profile();
        }
    });
    json_reply(StatusCode::OK, "{\"ok\":true,\"armed\":true}")
}

/// GET /v1/myelin/graph: the Day-0 Block Graph, fusion opportunities and profile.
pub async fn graph(State(state): State<Arc<crate::AppState>>) -> Response {
    if let Some(r) = draining(&state) {
        return r;
    }
    if !has_api(&state) {
        return disabled();
    }
    match with_api(&state, |api| api.map(|a| a.graph_json())) {
        Some(b) => json_reply(StatusCode::OK, b),
        None => disabled(),
    }
}

/// POST /v1/myelin/graph/inspect: the served checkpoint's graph only, no request dir.
pub async fn inspect_graph(
    State(state): State<Arc<crate::AppState>>,
    body: axum::body::Bytes,
) -> Response {
    let Ok(val) = body_json(&body) else {
        return json_reply(StatusCode::BAD_REQUEST, "{\"error\":\"invalid JSON body\"}");
    };
    if let Some(r) = draining(&state) {
        return r;
    }
    if !has_api(&state) {
        return disabled();
    }
    if val.get("dir").is_some() {
        return json_reply(
            StatusCode::BAD_REQUEST,
            "{\"error\":\"graph/inspect reads the served model only; it takes no dir\"}",
        );
    }
    match with_api(&state, |api| api.map(|a| a.inspect_graph_json(""))) {
        Some(b) => json_reply(StatusCode::OK, b),
        None => disabled(),
    }
}

/// POST /v1/myelin/graph/fuse: compiles and verifies a fused megakernel.
pub async fn fuse_graph(
    State(state): State<Arc<crate::AppState>>,
    body: axum::body::Bytes,
) -> Response {
    let Ok(val) = body_json(&body) else {
        return json_reply(StatusCode::BAD_REQUEST, "{\"error\":\"invalid JSON body\"}");
    };
    if let Some(r) = draining(&state) {
        return r;
    }
    if !has_api(&state) {
        return disabled();
    }
    let pass = val
        .get("pass")
        .and_then(Value::as_str)
        .unwrap_or("fuse_add_norm_xs");
    let width = json_u32(&val, "width").unwrap_or(0);
    match with_api(&state, |api| api.map(|a| a.fuse_json(pass, width))) {
        Some(b) => json_reply(StatusCode::OK, b),
        None => disabled(),
    }
}

/// GET /v1/myelin/export-pckg?id=N or ?open_id=N: exports a Proof-Carrying Kernel Genome.
pub async fn export_pckg(State(state): State<Arc<crate::AppState>>, uri: Uri) -> Response {
    if let Some(r) = draining(&state) {
        return r;
    }
    if !has_api(&state) {
        return disabled();
    }
    let raw = raw_path(&uri);
    let sid = parse_query_u32(&raw, "id").unwrap_or(0);
    let oid = parse_query_u32(&raw, "open_id").unwrap_or(0);
    if sid == 0 && oid == 0 {
        return json_reply(
            StatusCode::BAD_REQUEST,
            "{\"error\":\"missing id or open_id parameter\"}",
        );
    }
    match with_api(&state, |api| api.and_then(|a| a.export_pckg_json(sid, oid))) {
        Some(b) => json_reply(StatusCode::OK, b),
        None => json_reply(StatusCode::NOT_FOUND, "{\"error\":\"target not found\"}"),
    }
}

/// GET /v1/myelin/events: SSE stream of discoveries, compiles, checks and hot-swaps.
pub async fn events(State(state): State<Arc<crate::AppState>>, uri: Uri) -> Response {
    if let Some(r) = draining(&state) {
        return r;
    }
    if !has_api(&state) {
        return (
            StatusCode::OK,
            [("content-type", "text/event-stream")],
            format!("event: disabled\ndata: {DISABLED_JSON}\n\n"),
        )
            .into_response();
    }
    let raw = raw_path(&uri);
    let mut after = parse_query_u64(&raw, "after").unwrap_or(0);
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<axum::body::Bytes, std::convert::Infallible>>(8);
    let task_state = Arc::clone(&state);
    tokio::spawn(async move {
        let mut idle_ticks: u32 = 0;
        while !task_state.draining.load(Ordering::SeqCst) {
            let chunk = with_api(&task_state, |api| api.map(|ma| ma.events_sse(after)));
            match chunk {
                None => {
                    let _ = tx
                        .send(Ok(axum::body::Bytes::from(format!(
                            "event: disabled\ndata: {DISABLED_JSON}\n\n"
                        ))))
                        .await;
                    break;
                }
                Some((text, last)) => {
                    after = last;
                    if !text.is_empty() {
                        idle_ticks = 0;
                        if tx.send(Ok(axum::body::Bytes::from(text))).await.is_err() {
                            break;
                        }
                    } else {
                        idle_ticks += 1;
                        if idle_ticks >= 80 {
                            idle_ticks = 0;
                            if tx
                                .send(Ok(axum::body::Bytes::from_static(b": keepalive\n\n")))
                                .await
                                .is_err()
                            {
                                break;
                            }
                        }
                        tokio::time::sleep(Duration::from_millis(125)).await;
                    }
                }
            }
        }
    });
    use tokio_stream::wrappers::ReceiverStream;
    Response::builder()
        .status(StatusCode::OK)
        .header("content-type", "text/event-stream")
        .header("cache-control", "no-cache")
        .header("connection", "close")
        .body(axum::body::Body::from_stream(ReceiverStream::new(rx)))
        .expect("static SSE head")
}

/// POST /v1/myelin/mode: dispatch mode, continuous toggle or rollback.
pub async fn mode(
    State(state): State<Arc<crate::AppState>>,
    body: axum::body::Bytes,
) -> Response {
    let Ok(val) = body_json(&body) else {
        return json_reply(StatusCode::BAD_REQUEST, "{\"error\":\"invalid JSON body\"}");
    };
    if let Some(r) = draining(&state) {
        return r;
    }
    if !has_api(&state) {
        return disabled();
    }
    let mut rollback: Option<u32> = None;
    let mut continuous: Option<bool> = None;
    if let Some(rv) = val.get("rollback_id") {
        let Some(rid) = rv
            .as_u64()
            .and_then(|v| u32::try_from(v).ok())
            .filter(|&v| v > 0)
        else {
            return json_reply(
                StatusCode::BAD_REQUEST,
                "{\"error\":\"rollback_id must be positive integer\"}",
            );
        };
        rollback = Some(rid);
    }
    if let Some(cv) = val.get("continuous") {
        let Some(on) = cv.as_bool() else {
            return json_reply(
                StatusCode::BAD_REQUEST,
                "{\"error\":\"continuous must be boolean\"}",
            );
        };
        continuous = Some(on);
    }
    let mode_field = val.get("mode").and_then(Value::as_str);
    let selected_mode = match mode_field {
        Some("myelin") => Some(MyelinMode::Myelin),
        Some("baseline") => Some(MyelinMode::Baseline),
        _ => None,
    };
    let changed = rollback.is_some() || continuous.is_some();
    with_api(&state, |api| {
        let Some(a) = api else { return };
        if let Some(rid) = rollback {
            a.rollback(rid);
        }
        if let Some(on) = continuous {
            a.set_continuous(on);
        }
        if let Some(m) = selected_mode {
            a.set_mode(m);
        }
    });
    if let Some(m) = mode_field {
        if m == "myelin" || m == "baseline" {
            return json_reply(
                StatusCode::OK,
                format!("{{\"ok\":true,\"mode\":\"{m}\"}}"),
            );
        }
        return json_reply(
            StatusCode::BAD_REQUEST,
            "{\"error\":\"mode must be myelin or baseline\"}",
        );
    }
    if changed {
        return json_reply(StatusCode::OK, "{\"ok\":true}");
    }
    json_reply(
        StatusCode::BAD_REQUEST,
        "{\"error\":\"expected mode or continuous field\"}",
    )
}

/// POST /v1/myelin/step: nudges an immediate background synthesis pass.
pub async fn step(State(state): State<Arc<crate::AppState>>, _body: axum::body::Bytes) -> Response {
    if let Some(r) = draining(&state) {
        return r;
    }
    if !has_api(&state) {
        return disabled();
    }
    with_api(&state, |api| {
        if let Some(a) = api {
            a.trigger_step();
        }
    });
    json_reply(StatusCode::OK, "{\"ok\":true}")
}

/// POST /v1/myelin/reset: clears evolved kernels back to baseline.
pub async fn reset(State(state): State<Arc<crate::AppState>>, body: axum::body::Bytes) -> Response {
    if let Some(r) = draining(&state) {
        return r;
    }
    if !has_api(&state) {
        return disabled();
    }
    let mut clear_cache = false;
    if !body.is_empty() {
        if let Ok(val) = serde_json::from_slice::<Value>(&body) {
            if let Some(v) = val.get("clear_cache").and_then(Value::as_bool) {
                clear_cache = v;
            }
        }
    }
    with_api(&state, |api| {
        if let Some(a) = api {
            a.reset(clear_cache);
        }
    });
    json_reply(
        StatusCode::OK,
        if clear_cache {
            "{\"ok\":true,\"clear_cache\":true}"
        } else {
            "{\"ok\":true,\"clear_cache\":false}"
        },
    )
}

/// Parses an install request body into the fields the runtime spec takes,
/// mirroring upstream `install`'s body checks.
pub fn install_fields(body: &Value) -> Result<(String, String, u32, u32), &'static str> {
    let source = body
        .get("source")
        .and_then(Value::as_str)
        .ok_or("missing source string")?;
    let label = body
        .get("label")
        .and_then(Value::as_str)
        .unwrap_or("CUSTOM");
    let shape_id = body
        .get("shape_id")
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .unwrap_or(0);
    let open_id = body
        .get("open_id")
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .unwrap_or(0);
    if shape_id == 0 && open_id == 0 {
        return Err("expected shape_id or open_id");
    }
    Ok((source.to_string(), label.to_string(), shape_id, open_id))
}

/// A disabled-surface JSON response's body as a value (tests).
#[must_use]
pub fn disabled_value() -> Value {
    serde_json::from_str(DISABLED_JSON).expect("static disabled JSON")
}

/// Port-added: the routes answer the disabled shape without a Myelin hook.
#[cfg(test)]
mod route_tests {
    use super::*;
    use axum::body::Body;
    use axum::http::{Request as HttpRequest, StatusCode};
    use tower::util::ServiceExt;
    use crate::Auth;

    struct Record {
        installs: u32,
        inspected: Option<String>,
        modes: Vec<MyelinMode>,
        rollbacks: Vec<u32>,
        reset: Option<bool>,
    }

    struct FakeApi(Arc<std::sync::Mutex<Record>>);

    impl MyelinApi for FakeApi {
        fn status_json(&self) -> String {
            "{\"enabled\":true}".into()
        }
        fn source_json(&self, _: u32) -> Option<String> {
            None
        }
        fn source_open_json(&self, _: u32) -> Option<String> {
            None
        }
        fn events_sse(&self, _: u64) -> (String, u64) {
            (String::new(), 0)
        }
        fn install_json(&self, spec: MyelinInstallSpec<'_>) -> String {
            self.0.lock().unwrap().installs += 1;
            format!("{{\"installed\":true,\"label\":\"{}\"}}", spec.label)
        }
        fn uninstall_json(&self, _: u32, _: u32) -> String {
            "{}".into()
        }
        fn check_json(&self, _: u32, _: u32) -> String {
            "{}".into()
        }
        fn receipts_json(&self) -> String {
            "{}".into()
        }
        fn graph_json(&self) -> String {
            "{}".into()
        }
        fn inspect_graph_json(&self, dir: &str) -> String {
            self.0.lock().unwrap().inspected = Some(dir.to_string());
            "{}".into()
        }
        fn fuse_json(&self, _: &str, _: u32) -> String {
            "{}".into()
        }
        fn export_pckg_json(&self, _: u32, _: u32) -> Option<String> {
            None
        }
        fn request_profile(&mut self) {}
        fn set_mode(&mut self, mode: MyelinMode) {
            self.0.lock().unwrap().modes.push(mode);
        }
        fn set_continuous(&mut self, _: bool) {}
        fn rollback(&mut self, shape_id: u32) {
            self.0.lock().unwrap().rollbacks.push(shape_id);
        }
        fn trigger_step(&mut self) {}
        fn reset(&mut self, clear_cache: bool) {
            self.0.lock().unwrap().reset = Some(clear_cache);
        }
    }

    struct FakeHook {
        api: FakeApi,
    }

    impl tensorfold_core::myelin_api::MyelinHook for FakeHook {
        fn api(&mut self) -> &mut dyn MyelinApi {
            &mut self.api
        }
        fn has_work(&self) -> bool {
            false
        }
        fn step(&mut self, _: &dyn Fn() -> bool) -> bool {
            false
        }
    }

    fn state_with_hook(record: Arc<std::sync::Mutex<Record>>, auth: Option<Auth>) -> Arc<crate::AppState> {
        let cfg: &'static tensorfold_lanes::config::Config = Box::leak(Box::new(
            tensorfold_lanes::config::Config::new(
                &tensorfold_lanes::config::Model::default(),
                1,
                0,
            )
            .expect("test config"),
        ));
        let fake: &'static mut tensorfold_lanes::fake::Fake =
            Box::leak(Box::new(tensorfold_lanes::fake::Fake::new()));
        let clock: &'static mut tensorfold_lanes::backend::FixedClock =
            Box::leak(Box::new(tensorfold_lanes::backend::FixedClock::default()));
        let core = tensorfold_lanes::Engine::init(cfg, fake, clock);
        let host = tensorfold_lanes::LaneHost::new(core, tensorfold_engine::Info::default())
            .with_myelin(Box::new(FakeHook {
                api: FakeApi(record),
            }));
        let engine: Arc<dyn tensorfold_engine::Engine> = Arc::new(host);
        let mut state = crate::AppState::new(crate::Config::new("m".into()));
        state.engine = Some(engine);
        if let Some(auth) = auth {
            state = state.with_auth(auth);
        }
        Arc::new(state)
    }

    async fn post(app: &axum::Router, uri: &str, body: &str, key: Option<&str>) -> (StatusCode, Value) {
        let mut req = HttpRequest::builder()
            .method("POST")
            .uri(uri)
            .header("content-type", "application/json");
        if let Some(k) = key {
            req = req.header("authorization", format!("Bearer {k}"));
        }
        let response = app
            .clone()
            .oneshot(req.body(Body::from(body.to_string())).unwrap())
            .await
            .unwrap();
        let status = response.status();
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX).await.unwrap();
        (status, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
    }

    /// Upstream: `myelin_route_test.zig` "myelin server: install compiles nothing without --myelin, API keys and an admin key".
    #[tokio::test]
    async fn myelin_live_install_needs_a_keyed_server_and_an_admin_key() {
        let record = Arc::new(std::sync::Mutex::new(Record {
            installs: 0,
            inspected: None,
            modes: vec![],
            rollbacks: vec![],
            reset: None,
        }));
        let auth = Auth::init(&["sk-admin".to_string()], "", None, false).unwrap();
        let state = state_with_hook(Arc::clone(&record), Some(auth));
        let app = crate::routes::router(state);
        let kernel = r#"{"source":"kernel void tf_lane_reg() {}","shape_id":1,"label":"mine"}"#;
        // keyless (no Authorization): the key gate refuses before the handler
        let (keyless, _) = post(&app, "/v1/myelin/install", kernel, None).await;
        assert_eq!(keyless, StatusCode::UNAUTHORIZED);
        // wrong key: refused, no install
        let (reader, _) = post(&app, "/v1/myelin/install", kernel, Some("sk-wrong")).await;
        assert_eq!(reader, StatusCode::UNAUTHORIZED);
        assert_eq!(record.lock().unwrap().installs, 0);
        let (admin, body) = post(&app, "/v1/myelin/install", kernel, Some("sk-admin")).await;
        assert_eq!(admin, StatusCode::OK);
        assert_eq!(body["installed"], Value::Bool(true));
        assert_eq!(body["label"], Value::String("mine".into()));
        assert_eq!(record.lock().unwrap().installs, 1);
    }

    /// Upstream: `myelin_route_test.zig` "myelin server: graph inspect reads the served model only, never a path from the request".
    #[tokio::test]
    async fn myelin_live_graph_inspect_reads_the_served_model_only() {
        let record = Arc::new(std::sync::Mutex::new(Record {
            installs: 0,
            inspected: None,
            modes: vec![],
            rollbacks: vec![],
            reset: None,
        }));
        let auth = Auth::init(&["sk-admin".to_string()], "", None, false).unwrap();
        let state = state_with_hook(Arc::clone(&record), Some(auth));
        let app = crate::routes::router(state);
        let (probe, _) = post(&app, "/v1/myelin/graph/inspect", r#"{"dir":"/etc"}"#, Some("sk-admin")).await;
        assert_eq!(probe, StatusCode::BAD_REQUEST);
        assert_eq!(record.lock().unwrap().inspected, None);
        let (ok, _) = post(&app, "/v1/myelin/graph/inspect", "{}", Some("sk-admin")).await;
        assert_eq!(ok, StatusCode::OK);
        assert_eq!(record.lock().unwrap().inspected.as_deref(), Some(""));
        let (mode, body) = post(&app, "/v1/myelin/mode", r#"{"mode":"baseline"}"#, Some("sk-admin")).await;
        assert_eq!(mode, StatusCode::OK);
        assert_eq!(body["mode"], Value::String("baseline".into()));
        assert_eq!(record.lock().unwrap().modes, vec![MyelinMode::Baseline]);
        let (reset, body) = post(&app, "/v1/myelin/reset", r#"{"clear_cache":true}"#, Some("sk-admin")).await;
        assert_eq!(reset, StatusCode::OK);
        assert_eq!(body["clear_cache"], Value::Bool(true));
        assert_eq!(record.lock().unwrap().reset, Some(true));
        let (status, body) = {
            let response = app
                .oneshot(
                    HttpRequest::builder()
                        .uri("/v1/myelin/status")
                        .header("authorization", "Bearer sk-admin")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            let s = response.status();
            let bytes = axum::body::to_bytes(response.into_body(), usize::MAX).await.unwrap();
            (s, serde_json::from_slice::<Value>(&bytes).unwrap())
        };
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["enabled"], Value::Bool(true));
    }

    #[tokio::test]
    async fn myelin_disabled_routes_answer_the_disabled_shape() {
        let state = Arc::new(crate::AppState::new(crate::Config::new("m".into())));
        let app = crate::routes::router(state);
        let response = app
            .clone()
            .oneshot(
                HttpRequest::builder()
                    .uri("/v1/myelin/status")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let value: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(value["enabled"], Value::Bool(false));
        assert_eq!(value["mode"], Value::String("baseline".into()));
        let response = app
            .oneshot(
                HttpRequest::builder()
                    .method("POST")
                    .uri("/v1/myelin/install")
                    .header("content-type", "application/json")
                    .body(Body::from("{\"source\":\"x\",\"shape_id\":1}"))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::NOT_IMPLEMENTED);
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let value: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(value["enabled"], Value::Bool(false));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `myelin.zig:299  test "myelin query parser extracts numeric parameters cleanly"`.
    #[test]
    fn myelin_query_parser_extracts_numeric_parameters_cleanly() {
        assert_eq!(
            parse_query_u32("/v1/myelin/source?id=7", "id"),
            Some(7)
        );
        assert_eq!(
            parse_query_u32("/v1/myelin/source?open_id=3", "open_id"),
            Some(3)
        );
        assert_eq!(
            parse_query_u32("/v1/myelin/source?foo=bar&id=42&baz=1", "id"),
            Some(42)
        );
        assert_eq!(parse_query_u32("/v1/myelin/source?id=abc", "id"), None);
        assert_eq!(
            parse_query_u64("/v1/myelin/events?after=19", "after"),
            Some(19)
        );
    }

    /// Upstream: `myelin_route_test.zig`'s install permission rule (pure).
    #[test]
    fn myelin_install_refusal_needs_keys_and_an_admin_key() {
        assert!(install_refusal(false, crate::auth_scope::FULL)
            .unwrap()
            .contains("keys_required"));
        assert!(
            install_refusal(
                true,
                Scopes {
                    read: true,
                    inference: true,
                    admin: false
                }
            )
            .unwrap()
            .contains("admin_required")
        );
        assert_eq!(install_refusal(true, crate::auth_scope::FULL), None);
    }

    /// Upstream: `myelin_route_test.zig`'s install body checks.
    #[test]
    fn myelin_install_fields_require_source_and_a_target() {
        assert_eq!(
            install_fields(&serde_json::json!({"shape_id": 1})),
            Err("missing source string")
        );
        assert_eq!(
            install_fields(&serde_json::json!({"source": "x"})),
            Err("expected shape_id or open_id")
        );
        assert_eq!(
            install_fields(&serde_json::json!({"source": "x", "shape_id": 1, "label": "mine"})),
            Ok(("x".into(), "mine".into(), 1, 0))
        );
        assert_eq!(disabled_value()["enabled"], Value::Bool(false));
    }
}
