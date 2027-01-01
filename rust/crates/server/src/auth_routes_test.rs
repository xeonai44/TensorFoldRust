//! Walk the real dispatcher's route strings, including the providers of its dynamic paths.
//!
//! Mirrors `zig/src/server/auth_routes_test.zig` (2 walks) against the ported
//! `auth::gated`, `auth::route_path` and `auth::gated_request`.

use crate::auth;

fn static_asset(path: &str) -> bool {
    [
        "/slide/data.js",
        "/slide/panel.js",
        "/slide/flat.js",
        "/slide/scene.js",
        "/slide/tower.js",
        "/slide/fx.js",
        "/slide/bloom.js",
        "/slide/layout.js",
    ]
    .contains(&path)
}

fn open(raw: &str, metrics: bool) -> bool {
    let path = auth::route_path(raw);
    path.is_empty()
        || path == "/health"
        || path == "/slide"
        || static_asset(path)
        || (metrics && matches!(path, "/metrics" | "/v1/metrics" | "/v1/load"))
}

/// The string literals of a Zig source file, enough to mirror the tokenizer
/// walk in `auth_routes_test.zig:10`: line comments, char literals and `\\`
/// multiline lines are skipped and backslash escapes are decoded.
fn zig_string_literals(source: &str) -> Vec<String> {
    let bytes = source.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let comment = (bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/')
            || (bytes[i] == b'\\' && i + 1 < bytes.len() && bytes[i + 1] == b'\\');
        if comment {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
        } else if bytes[i] == b'\'' {
            i += 1;
            while i < bytes.len() && bytes[i] != b'\'' {
                if bytes[i] == b'\\' {
                    i += 1;
                }
                i += 1;
            }
            i += 1;
        } else if bytes[i] == b'"' {
            i += 1;
            let mut text = Vec::new();
            while i < bytes.len() && bytes[i] != b'"' {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 1;
                    match bytes[i] {
                        b'n' => text.push(b'\n'),
                        b'r' => text.push(b'\r'),
                        b't' => text.push(b'\t'),
                        b'\\' => text.push(b'\\'),
                        b'"' => text.push(b'"'),
                        other => text.push(other),
                    }
                } else {
                    text.push(bytes[i]);
                }
                i += 1;
            }
            i += 1;
            if let Ok(s) = String::from_utf8(text) {
                out.push(s);
            }
        } else {
            i += 1;
        }
    }
    out
}

/// Upstream: `auth_routes_test.zig:11  test "auth route policy covers every dispatcher path and future private routes"`.
#[test]
fn auth_route_policy_covers_every_dispatcher_path_and_future_private_routes() {
    let sources = [
        include_str!("../../../../zig/src/server/routes.zig"),
        include_str!("../../../../zig/src/server/tokens.zig"),
        include_str!("../../../../zig/src/server/responses.zig"),
        include_str!("../../../../zig/src/server/anthropic.zig"),
        include_str!("../../../../zig/src/server/recall_routes.zig"),
    ];
    let mut walked = 0usize;
    for source in sources {
        for path in zig_string_literals(source) {
            if !path.starts_with('/') {
                continue;
            }
            walked += 1;
            for metrics in [false, true] {
                assert_eq!(
                    !open(&path, metrics),
                    auth::gated(&path, metrics),
                    "route {path} metrics={metrics}"
                );
                let prefixed = format!("/x{path}");
                assert_eq!(
                    !open(&prefixed, metrics),
                    auth::gated(&prefixed, metrics),
                    "prefixed route {prefixed} metrics={metrics}"
                );
            }
        }
    }
    assert!(walked > 25, "walked {walked}");
    for path in [
        "/systemone",
        "/v1/systemone",
        "/x/systemone",
        "/systemone/?x=1",
        "/future/private",
        "/v1/slide/learn",
        "/memory",
        "/v1/responses/id",
    ] {
        assert!(auth::gated(path, true), "{path}");
    }
    for path in ["", "/", "/health/", "/slide", "/slide/data.js"] {
        assert!(!auth::gated(path, false), "{path}");
    }
    assert!(auth::gated("/metrics", false));
    assert!(!auth::gated("/v1/metrics/?x=1", true));
    assert!(auth::gated("/v1/load", false));
    assert!(!auth::gated("/v1/load/", true));
}

/// Upstream: `auth_routes_test.zig:35  test "only fixed static GET assets and GET health or opened metrics are public"`.
#[test]
fn only_fixed_static_get_assets_and_get_health_or_opened_metrics_are_public() {
    for method in ["POST", "DELETE", "PUT", "HEAD", "get"] {
        for path in [
            "/",
            "/health",
            "/metrics",
            "/v1/metrics",
            "/slide",
            "/slide/data.js",
        ] {
            assert!(auth::gated_request(method, path, true), "{method} {path}");
        }
    }
    for path in [
        "/slide/unknown.js",
        "/slide/../systemone",
        "/health/../systemone",
        "/./systemone",
        "/system%6fne",
        "/future/private",
    ] {
        assert!(auth::gated(path, true), "{path}");
    }
}
