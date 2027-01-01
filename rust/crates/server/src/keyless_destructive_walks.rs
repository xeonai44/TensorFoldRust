//! Keyless destructive routes through the router: remote or relayed callers
//! get the named 403 before the handler; direct loopback and keyed callers
//! keep their routes and scope rules.
//!
//! Mirrors both walks of `zig/src/server/keyless_destructive_test.zig`.

use crate::state::AppState;
use axum::body::Body;
use axum::extract::ConnectInfo;
use axum::http::{Request, StatusCode};
use serde_json::Value;
use std::net::SocketAddr;
use std::sync::Arc;
use tower::ServiceExt as _;

const DESTRUCTIVE: [(&str, &str); 7] = [
    ("DELETE", "/v1/imprint"),
    ("DELETE", "/v1/slide/graph"),
    ("DELETE", "/v1/slide/facts"),
    ("DELETE", "/v1/slide/fact/3"),
    ("DELETE", "/v1/recall"),
    ("DELETE", "/v1/voices/nobody"),
    ("POST", "/v1/slide/consolidate"),
];

fn keyless_state() -> Arc<AppState> {
    let mut config = crate::Config::new("m".to_string());
    config.model_ids = vec!["m".into()];
    config.voice.manage = true;
    Arc::new(AppState::new(config))
}

async fn call(
    app: axum::Router,
    method: &str,
    path: &str,
    peer: Option<&str>,
    relayed: bool,
    key: Option<&str>,
) -> (StatusCode, Value) {
    let mut builder = Request::builder().method(method).uri(path);
    if let Some(peer) = peer {
        let ip: std::net::IpAddr = peer.parse().unwrap();
        builder = builder.extension(ConnectInfo(SocketAddr::new(ip, 1)));
    }
    if relayed {
        builder = builder.header("x-forwarded-for", "10.9.9.9");
    }
    if let Some(key) = key {
        builder = builder.header("authorization", format!("Bearer {key}"));
    }
    let response = app
        .oneshot(builder.body(Body::empty()).unwrap())
        .await
        .unwrap();
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    let body: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, body)
}

fn loopback_only(body: &Value) -> bool {
    body["error"]["code"] == "loopback_only"
}

/// Mirrors `keyless_destructive_test.zig:53`: a keyless server refuses a
/// remote or relayed caller by name on every destructive route; a direct
/// loopback caller reaches the route; a client's own stored response delete
/// is not an admin wipe.
#[tokio::test]
async fn keyless_refuses_remote_and_relayed_destructive_callers_by_name() {
    let app = crate::routes::router(keyless_state());
    for (method, path) in DESTRUCTIVE {
        for (peer, relayed) in [
            ("10.1.2.3", false),
            ("2001:db8::1", false),
            ("127.0.0.1", true),
        ] {
            let (status, body) = call(
                app.clone(),
                method,
                path,
                Some(peer),
                relayed,
                None,
            )
            .await;
            assert_eq!(status, StatusCode::FORBIDDEN, "{method} {path} from {peer}");
            assert!(loopback_only(&body), "{method} {path}: {body}");
            assert_eq!(body["error"]["type"], "permission_error");
        }
        let (_, body) = call(
            app.clone(),
            method,
            path,
            Some("127.0.0.1"),
            false,
            None,
        )
        .await;
        assert!(!loopback_only(&body), "{method} {path} local: {body}");
    }
    let (_, own) = call(
        app,
        "DELETE",
        "/v1/responses/resp_none",
        Some("10.1.2.3"),
        false,
        None,
    )
    .await;
    assert!(!loopback_only(&own), "{own}");
}

/// Mirrors `keyless_destructive_test.zig:79`: with API keys the same routes
/// keep their scope rules from any address.
#[tokio::test]
async fn keyed_keeps_scope_rules_for_destructive_routes_from_any_address() {
    let mut config = crate::Config::new("m".to_string());
    config.model_ids = vec!["m".into()];
    config.voice.manage = true;
    let auth = crate::auth::Auth::init(&["sk-wipe-test".into()], "", None, false).unwrap();
    let app = crate::routes::router(Arc::new(AppState::new(config).with_auth(auth)));
    for (method, path) in DESTRUCTIVE {
        let (_, got) = call(
            app.clone(),
            method,
            path,
            Some("10.1.2.3"),
            false,
            Some("sk-wipe-test"),
        )
        .await;
        assert!(!loopback_only(&got), "{method} {path}: {got}");
    }
}
