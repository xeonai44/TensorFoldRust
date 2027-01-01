//! Model discovery by id through the router fallback.
//!
//! Mirrors the four walks of `zig/src/server/models_id_test.zig`:
//! served id/alias lookup, escaped org/name ids, 404 `model_not_found`,
//! and paths ending in `/models` still listing every model.

use crate::state::AppState;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use serde_json::{json, Value};
use std::sync::Arc;
use tower::ServiceExt as _;

fn served() -> axum::Router {
    let mut config = crate::Config::new("model".to_string());
    config.model_ids = vec![
        "model".into(),
        "alias".into(),
        "example-org/model".into(),
        "50%off".into(),
    ];
    crate::routes::router(Arc::new(AppState::new(config)))
}

async fn get(app: axum::Router, path: &str) -> (StatusCode, Value) {
    let response = app
        .oneshot(
            Request::builder()
                .method("GET")
                .uri(path)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    (status, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
}

fn timeless(mut entry: Value) -> Value {
    if let Some(obj) = entry.as_object_mut() {
        obj.insert("created".into(), json!(0));
    }
    entry
}

/// Mirrors `models_id_test.zig:33`: the served name and every alias return
/// the listing's own entry under both `/v1/models/` and `/models/`.
#[tokio::test]
async fn served_name_and_aliases_return_the_listing_entry() {
    let app = served();
    let (_, listed) = get(app.clone(), "/v1/models").await;
    let entries = listed["data"].as_array().expect("data");
    for (id, entry) in ["model", "alias", "example-org/model", "50%off"]
        .into_iter()
        .zip(entries)
    {
        for head in ["/v1/models/", "/models/"] {
            let (status, got) = get(app.clone(), &format!("{head}{id}")).await;
            assert_eq!(status, StatusCode::OK, "{head}{id}");
            assert_eq!(timeless(got), timeless(entry.clone()), "{head}{id}");
        }
    }
}

/// Mirrors `models_id_test.zig:49`: an org/name id is found raw, escaped
/// with `%2F`/`%2f`, with other escapes, and past a query or trailing slash.
#[tokio::test]
async fn org_name_ids_resolve_raw_escaped_and_past_query() {
    let app = served();
    for path in [
        "/v1/models/example-org/model",
        "/v1/models/example-org%2Fmodel",
        "/models/example-org%2fmodel",
        "/v1/models/%65xample-org/model",
        "/v1/models/example-org/model/?x=1",
    ] {
        let (status, body) = get(app.clone(), path).await;
        assert_eq!(status, StatusCode::OK, "{path}");
        assert_eq!(body["id"], "example-org/model", "{path}");
        assert_eq!(body["object"], "model", "{path}");
    }
    for path in ["/v1/models/50%off", "/v1/models/50%25off"] {
        let (_, body) = get(app.clone(), path).await;
        assert_eq!(body["id"], "50%off", "{path}");
    }
}

/// Mirrors `models_id_test.zig:67`: any other id is a 404
/// `model_not_found` naming the decoded id.
#[tokio::test]
async fn unknown_id_is_404_model_not_found_naming_decoded_id() {
    let app = served();
    for (path, message) in [
        ("/v1/models/missing", "model 'missing' is not served here"),
        (
            "/v1/models/example-org%2Fmissing",
            "model 'example-org/missing' is not served here",
        ),
        ("/models/MODEL", "model 'MODEL' is not served here"),
        (
            "/v1/models/example-org",
            "model 'example-org' is not served here",
        ),
    ] {
        let (status, body) = get(app.clone(), path).await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{path}");
        let err = &body["error"];
        assert_eq!(err["message"], message, "{path}");
        assert_eq!(err["type"], "invalid_request_error", "{path}");
        assert_eq!(err["param"], "model", "{path}");
        assert_eq!(err["code"], "model_not_found", "{path}");
    }
}

/// Mirrors `models_id_test.zig:86`: a path ending in `/models` still lists
/// every model.
#[tokio::test]
async fn paths_ending_in_models_still_list_every_model() {
    let app = served();
    for path in [
        "/v1/models",
        "/models/",
        "/v1/models/model/models",
        "/models/models",
    ] {
        let (status, body) = get(app.clone(), path).await;
        assert_eq!(status, StatusCode::OK, "{path}");
        assert_eq!(body["object"], "list", "{path}");
        assert_eq!(
            body["data"].as_array().expect("data").len(),
            4,
            "{path}"
        );
    }
}
