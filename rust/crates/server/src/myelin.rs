//! Live /myelin Web UI and /v1/myelin Open-Kernel HTTP + SSE API.
//!
//! Port of `zig/src/server/myelin.zig` (342 lines): the query parser, the
//! install permission refusal and the disabled-surface responses. The
//! engine's Myelin control surface is not yet exposed through the port's
//! `Engine` trait, so every route answers the disabled shape (501) until a
//! backend attaches one; its status endpoint answers 200 with `enabled:false`.

use crate::auth_scope::Scopes;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode, Uri};
use axum::response::IntoResponse;
use serde_json::Value;
use std::sync::Arc;

/// Upstream: `myelin.zig:14  const disabled_json`.
pub const DISABLED_JSON: &str = "{\"enabled\":false,\"mode\":\"baseline\",\"message\":\"Start tensorfold serve with --myelin to enable the live TensorFold Myelin runtime.\"}";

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

fn disabled() -> axum::response::Response {
    // the body is fixed JSON; Content-Type: application/json
    (
        StatusCode::NOT_IMPLEMENTED,
        [("content-type", "application/json")],
        DISABLED_JSON,
    )
        .into_response()
}

/// GET /myelin: the live dashboard is not embedded in the port yet; answer
/// the disabled page text instead of 404.
pub async fn view() -> axum::response::Response {
    (
        StatusCode::OK,
        [("content-type", "text/html; charset=utf-8"), ("cache-control", "no-store")],
        "<!doctype html><title>TensorFold Myelin</title><p>Start tensorfold serve with --myelin to enable the live TensorFold Myelin runtime.</p>",
    )
        .into_response()
}

/// GET /v1/myelin/status: 200 with the disabled snapshot when no runtime.
pub async fn status(State(_state): State<Arc<crate::AppState>>) -> axum::response::Response {
    (
        StatusCode::OK,
        [("content-type", "application/json")],
        DISABLED_JSON,
    )
        .into_response()
}

pub async fn source(State(_s): State<Arc<crate::AppState>>, _uri: Uri) -> axum::response::Response {
    disabled()
}
pub async fn receipts(State(_s): State<Arc<crate::AppState>>) -> axum::response::Response {
    disabled()
}
pub async fn install(
    State(_s): State<Arc<crate::AppState>>,
    _headers: HeaderMap,
    _body: axum::body::Bytes,
) -> axum::response::Response {
    disabled()
}
pub async fn uninstall(State(_s): State<Arc<crate::AppState>>, _body: axum::body::Bytes) -> axum::response::Response {
    disabled()
}
pub async fn check(State(_s): State<Arc<crate::AppState>>, _body: axum::body::Bytes) -> axum::response::Response {
    disabled()
}
pub async fn profile(State(_s): State<Arc<crate::AppState>>, _body: axum::body::Bytes) -> axum::response::Response {
    disabled()
}
pub async fn graph(State(_s): State<Arc<crate::AppState>>) -> axum::response::Response {
    disabled()
}
pub async fn inspect_graph(State(_s): State<Arc<crate::AppState>>, _body: axum::body::Bytes) -> axum::response::Response {
    disabled()
}
pub async fn fuse_graph(State(_s): State<Arc<crate::AppState>>, _body: axum::body::Bytes) -> axum::response::Response {
    disabled()
}
pub async fn export_pckg(State(_s): State<Arc<crate::AppState>>, _uri: Uri) -> axum::response::Response {
    disabled()
}
pub async fn events(State(_s): State<Arc<crate::AppState>>) -> axum::response::Response {
    (
        StatusCode::OK,
        [("content-type", "text/event-stream")],
        format!("event: disabled\ndata: {DISABLED_JSON}\n\n"),
    )
        .into_response()
}
pub async fn mode(State(_s): State<Arc<crate::AppState>>, _body: axum::body::Bytes) -> axum::response::Response {
    disabled()
}
pub async fn step(State(_s): State<Arc<crate::AppState>>, _body: axum::body::Bytes) -> axum::response::Response {
    disabled()
}
pub async fn reset(State(_s): State<Arc<crate::AppState>>, _body: axum::body::Bytes) -> axum::response::Response {
    disabled()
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
