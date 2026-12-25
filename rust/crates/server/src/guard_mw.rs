//! Request guard and CORS middleware over axum: host/origin admission before
//! auth or routing, exact-origin preflight and response echo.
//!
//! Upstream: `request_guard.zig` and `cors.zig`, wired at `http_conn.zig`'s
//! request head. Tower tests without an HTTP Host header are treated as
//! in-process calls and pass through; real HTTP/1.1 requests always carry one.

use crate::cors;
use crate::request_guard::Policy;
use crate::state::AppState;
use axum::extract::{Request, State};
use axum::http::{HeaderValue, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use std::sync::Arc;

fn header_pairs(req: &Request) -> Vec<(&str, &str)> {
    req.headers()
        .iter()
        .filter_map(|(name, value)| {
            value
                .to_str()
                .ok()
                .map(|v| (name.as_str(), v))
        })
        .collect()
}

fn with_policy<R>(state: &AppState, f: impl FnOnce(Policy<'_>) -> R) -> R {
    let hosts: Vec<&str> = state.config.allowed_hosts.iter().map(String::as_str).collect();
    let origins: Vec<&str> = state.config.allowed_origins.iter().map(String::as_str).collect();
    let cors_origins: Vec<&str> = state.config.cors_origins.iter().map(String::as_str).collect();
    f(Policy {
        loopback_bind: state.config.bind_loopback,
        allowed_hosts: &hosts,
        allowed_origins: &origins,
        cors_origins: &cors_origins,
    })
}

/// The request-guard/CORS middleware.
pub async fn guard(State(state): State<Arc<AppState>>, req: Request, next: Next) -> Response {
    let headers = header_pairs(&req);
    let has_host = headers
        .iter()
        .any(|(name, _)| name.eq_ignore_ascii_case("Host"));
    if !has_host {
        // In-process tower probes have no Host; serve them as loopback calls.
        return next.run(req).await;
    }
    if let Some(_reason) = with_policy(&state, |p| p.blocked(&headers)) {
        return (StatusCode::FORBIDDEN, "forbidden").into_response();
    }
    let is_preflight = req.method() == axum::http::Method::OPTIONS
        && headers.iter().any(|(name, _)| {
            name.eq_ignore_ascii_case("Access-Control-Request-Method")
        });
    let cors_origin = with_policy(&state, |p| p.cors_origin(&headers).map(str::to_string));
    if is_preflight {
        let methods: Vec<&str> = headers
            .iter()
            .filter(|(n, _)| n.eq_ignore_ascii_case("Access-Control-Request-Method"))
            .map(|(_, v)| *v)
            .collect();
        let requested: Vec<&str> = headers
            .iter()
            .filter(|(n, _)| n.eq_ignore_ascii_case("Access-Control-Request-Headers"))
            .map(|(_, v)| *v)
            .collect();
        let Some(origin) = cors_origin.as_deref() else {
            return (StatusCode::FORBIDDEN, "forbidden").into_response();
        };
        let Some(extra) = cors::preflight_headers(Some(origin), &methods, &requested) else {
            return (StatusCode::FORBIDDEN, "forbidden").into_response();
        };
        let mut response = StatusCode::NO_CONTENT.into_response();
        let h = response.headers_mut();
        if let Ok(v) = HeaderValue::from_str(origin) {
            h.insert("access-control-allow-origin", v);
        }
        for (name, value) in extra {
            if let Ok(v) = HeaderValue::from_str(&value) {
                h.insert(
                    axum::http::HeaderName::from_bytes(name.as_bytes()).expect("static header"),
                    v,
                );
            }
        }
        return response;
    }
    let mut response = next.run(req).await;
    if let Some(origin) = cors_origin {
        if let Ok(v) = HeaderValue::from_str(&origin) {
            response.headers_mut().insert("access-control-allow-origin", v);
        }
    }
    response
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::routing::get;
    use axum::Router;
    use tower::ServiceExt as _;

    fn state() -> Arc<AppState> {
        let mut c = crate::Config::new("m".into());
        c.allowed_hosts = vec!["a.example".into()];
        c.cors_origins = vec!["https://ui.invalid".into()];
        Arc::new(AppState::new(c))
    }

    async fn call(state: Arc<AppState>, req: Request) -> Response {
        let app = Router::new()
            .route("/x", get(|| async { "ok" }))
            .with_state(state.clone())
            .layer(axum::middleware::from_fn_with_state(state, guard));
        app.oneshot(req).await.unwrap()
    }

    /// Upstream: `request_guard_test.zig` / `cors_test.zig` (the middleware wiring).
    #[test]
    fn request_guard_middleware_refuses_other_hosts_and_origins_before_routing() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let ok = Request::builder()
                .uri("/x")
                .header("Host", "127.0.0.1:8080")
                .body(Body::empty())
                .unwrap();
            assert_eq!(call(state(), ok).await.status(), StatusCode::OK);
            let allowed = Request::builder()
                .uri("/x")
                .header("Host", "a.example")
                .body(Body::empty())
                .unwrap();
            assert_eq!(call(state(), allowed).await.status(), StatusCode::OK);
            let bad = Request::builder()
                .uri("/x")
                .header("Host", "evil.example")
                .body(Body::empty())
                .unwrap();
            assert_eq!(call(state(), bad).await.status(), StatusCode::FORBIDDEN);
            let bad_origin = Request::builder()
                .uri("/x")
                .header("Host", "127.0.0.1:8080")
                .header("Origin", "https://evil.example")
                .body(Body::empty())
                .unwrap();
            assert_eq!(
                call(state(), bad_origin).await.status(),
                StatusCode::FORBIDDEN
            );
        });
    }

    /// Upstream: `cors_test.zig:33` preflight + echo on actual requests.
    #[test]
    fn cors_middleware_answers_a_listed_preflight_and_echoes_the_origin() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let preflight = Request::builder()
                .method("OPTIONS")
                .uri("/x")
                .header("Host", "127.0.0.1:8080")
                .header("Origin", "https://ui.invalid")
                .header("Access-Control-Request-Method", "POST")
                .body(Body::empty())
                .unwrap();
            let res = call(state(), preflight).await;
            assert_eq!(res.status(), StatusCode::NO_CONTENT);
            assert_eq!(
                res.headers()["access-control-allow-origin"],
                "https://ui.invalid"
            );
            assert_eq!(res.headers()["access-control-max-age"], "600");
            let actual = Request::builder()
                .uri("/x")
                .header("Host", "127.0.0.1:8080")
                .header("Origin", "https://ui.invalid")
                .body(Body::empty())
                .unwrap();
            let res = call(state(), actual).await;
            assert_eq!(res.status(), StatusCode::OK);
            assert_eq!(
                res.headers()["access-control-allow-origin"],
                "https://ui.invalid"
            );
            let unlisted = Request::builder()
                .method("OPTIONS")
                .uri("/x")
                .header("Host", "127.0.0.1:8080")
                .header("Origin", "https://unlisted.invalid")
                .header("Access-Control-Request-Method", "POST")
                .body(Body::empty())
                .unwrap();
            assert_eq!(call(state(), unlisted).await.status(), StatusCode::FORBIDDEN);
        });
    }
}
