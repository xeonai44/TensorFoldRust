//! --confidential's output rule: an error the client or the log sees has a
//! fixed message, allowed code, request id.
//!
//! Port of `zig/src/server/confidential_output.zig` (229 lines): the pure
//! error-object/event/HTTP-body reconstruction, the process flag and the axum
//! response middleware seam (the connection-bound log line stays with the
//! port's logger).

use crate::errors;
use crate::json;
use crate::wait_reason;
use serde_json::{Map, Value};
#[cfg(not(test))]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(test)]
pub(crate) static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Tests other modules use: confines for its lifetime and releases after.
#[cfg(test)]
pub(crate) struct TestGuard;

#[cfg(test)]
impl Drop for TestGuard {
    fn drop(&mut self) {
        release();
    }
}

/// Serialises tests that toggle the process-wide confinement flag.
#[cfg(test)]
#[allow(clippy::mutex_atomic)]
pub(crate) fn test_lock() -> std::sync::MutexGuard<'static, ()> {
    TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(not(test))]
static ON: AtomicBool = AtomicBool::new(false);
#[cfg(test)]
thread_local! {
    /// Tests run in parallel on separate threads, so the confinement toggle
    /// must not leak from one test into another.
    static TEST_ON: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
static SERIALS: AtomicU64 = AtomicU64::new(0);

/// From here on errors and log lines follow this file's rule.
pub fn confine() {
    #[cfg(not(test))]
    ON.store(true, Ordering::Release);
    #[cfg(test)]
    TEST_ON.with(|on| on.set(true));
}

/// Tests only: the rule off again.
pub fn release() {
    #[cfg(not(test))]
    ON.store(false, Ordering::Release);
    #[cfg(test)]
    TEST_ON.with(|on| on.set(false));
}

pub fn active() -> bool {
    #[cfg(not(test))]
    {
        ON.load(Ordering::Acquire)
    }
    #[cfg(test)]
    {
        TEST_ON.with(|on| on.get())
    }
}

/// Numbers each request in the process.
pub fn next_serial() -> u64 {
    SERIALS.fetch_add(1, Ordering::Relaxed) + 1
}

/// The error types an error object keeps.
const TYPES: [&str; 10] = [
    "invalid_request_error",
    "server_error",
    "error",
    "authentication_error",
    "permission_error",
    "not_found_error",
    "rate_limit_error",
    "overloaded_error",
    "api_error",
    "request_too_large",
];

/// The error codes an error object keeps: fixed words clients key on.
const CODES: [&str; 32] = [
    "context_length_exceeded",
    "invalid_prompt",
    "server_error",
    "timeout",
    "model_unloaded",
    "model_not_found",
    "request_not_found",
    "steering_not_supported",
    "loopback_only",
    "invalid_api_key",
    "invalid_event",
    "invalid_stream_id",
    "previous_response_not_found",
    "request_quarantined",
    wait_reason::RESTARTING.code,
    wait_reason::LOADING.code,
    wait_reason::RELOAD_FAILED.code,
    wait_reason::ENGINE_BUSY,
    wait_reason::ENGINE_UNAVAILABLE,
    wait_reason::MEMORY_PRESSURE,
    "websocket_connection_limit_reached",
    "websocket_stream_limit_reached",
    "max_inflight_exceeded",
    "insufficient_scope",
    "max_inflight_per_key_exceeded",
    "admission_capacity_exceeded",
    "requests_per_second_exceeded",
    "background_limit_exceeded",
    "reasoning_loop",
    "not_supported",
    "invalid_request_error",
    "confidential",
];

fn listed_static(list: &[&'static str], text: Option<&str>) -> Option<&'static str> {
    let s = text?;
    for item in list {
        if *item == s {
            return Some(*item);
        }
    }
    None
}

pub fn allowed_type(text: Option<&str>) -> Option<&'static str> {
    listed_static(&TYPES, text)
}

pub fn allowed_code(text: Option<&str>) -> Option<&'static str> {
    listed_static(&CODES, text)
}

pub const REFUSED_MESSAGE: &str = "the request was refused; --confidential gives no detail";
pub const FAILED_MESSAGE: &str =
    "the server could not complete the request; --confidential gives no detail";

/// The message an error gets: a wait's own words, the context-limit wording
/// clients match, or one per status class.
pub fn message(status: u16, code: Option<&str>) -> String {
    if let Some(c) = code {
        if c == "context_length_exceeded" {
            return format!("{} too short for this request", errors::CONTEXT_LIMIT);
        }
        for w in wait_reason::ALL {
            if c == w.code {
                return w.message.to_string();
            }
        }
    }
    if status >= 500 {
        FAILED_MESSAGE.to_string()
    } else {
        REFUSED_MESSAGE.to_string()
    }
}

/// An error object in OpenAI's shape built only from fixed parts.
pub fn error_object(
    status: u16,
    kind: Option<&str>,
    code: Option<&str>,
    request_id: &str,
) -> Value {
    let c = allowed_code(code);
    let mut o = Map::new();
    o.insert("message".into(), Value::String(message(status, c)));
    o.insert(
        "type".into(),
        allowed_type(kind).map_or(Value::Null, |k| Value::String(k.to_string())),
    );
    o.insert(
        "code".into(),
        c.map_or(Value::Null, |x| Value::String(x.to_string())),
    );
    o.insert("param".into(), Value::Null);
    o.insert("request_id".into(), Value::String(request_id.to_string()));
    Value::Object(o)
}

/// An HTTP error body (status 400 and up) in place of whatever the route
/// wrote: `{"error": {fixed parts}}`.
pub fn http_body(status: u16, body: &[u8], request_id: &str) -> Vec<u8> {
    let parsed = crate::json_parse::parse(body).ok();
    let mut kind = None;
    let mut code = None;
    if let Some(root) = parsed.as_ref() {
        let e = root.get("error").unwrap_or(root);
        kind = e.get("type").and_then(Value::as_str);
        code = e.get("code").and_then(Value::as_str);
    }
    let mut o = Map::new();
    if parsed.as_ref().is_some_and(|root| json::type_is(root, "error")) {
        o.insert("type".into(), Value::String("error".into()));
    }
    o.insert(
        "error".into(),
        error_object(status, kind, code, request_id),
    );
    crate::json::stringify(&Value::Object(o), &crate::json_write::Options::default()).into_bytes()
}

/// An NDJSON error line's text (Ollama's `{"error": "..."}`): the fixed
/// message for its status or its error's class.
pub fn line_message(status: Option<u16>, e: Option<&Value>) -> String {
    let err = e.unwrap_or(&Value::Null);
    let code = field_of(err, "code");
    message(
        status.unwrap_or_else(|| status_of(None, field_of(err, "type"), code)),
        allowed_code(code),
    )
}

/// A stored response read back after it failed: generated ids, its status
/// fields and the fixed error, nothing echoed.
pub fn stored_failure(value: Value, request_id: &str) -> Value {
    if !active() {
        return value;
    }
    let Some(e) = value.get("error") else {
        return value;
    };
    if e.is_null() || value.get("status").and_then(Value::as_str) != Some("failed") {
        return value;
    }
    let code = field_of(e, "code");
    let kind = field_of(e, "type");
    let fixed = error_object(
        status_of(None, kind, code),
        kind,
        code,
        request_id,
    );
    Value::Object(failed_response(&value, fixed))
}

/// A failed response's safe fields: its `resp_` id, object, status and
/// background flag, and `fixed` as its error.
fn failed_response(r: &Value, fixed: Value) -> Map<String, Value> {
    let mut o = Map::new();
    if let Some(id) = r.get("id").and_then(Value::as_str) {
        if id.starts_with("resp_") {
            o.insert("id".into(), Value::String(id.to_string()));
        }
    }
    o.insert("object".into(), Value::String("response".into()));
    o.insert("status".into(), Value::String("failed".into()));
    if let Some(b) = r.get("background").filter(|b| b.is_boolean()) {
        o.insert("background".into(), b.clone());
    }
    if let Some(n) = r.get("created_at").filter(|n| n.is_i64() || n.is_u64()) {
        o.insert("created_at".into(), n.clone());
    }
    o.insert("error".into(), fixed);
    o
}

/// A stream or socket error event rebuilt from fixed parts only; any other
/// event as given.
pub fn event(value: Value, request_id: &str) -> Value {
    if !active() {
        return value;
    }
    let Some(top) = value.as_object() else {
        return value;
    };
    let nested = top.get("error");
    let failed: Option<&Value> = top
        .get("response")
        .and_then(|r| r.get("error"))
        .filter(|e| !e.is_null());
    let bare = json::type_is(&value, "error") && top.get("message").is_some();
    if nested.is_none() && failed.is_none() && !bare {
        return value;
    }
    let e = nested.or(failed).unwrap_or(&value);
    let kind = if bare && nested.is_none() {
        None
    } else {
        field_of(e, "type")
    };
    let code = field_of(e, "code");
    let fixed = error_object(
        status_of(top.get("status"), kind, code),
        kind,
        code,
        request_id,
    );
    // nothing else of the event is kept: its other fields may echo the request
    let mut o = Map::new();
    let kinds = ["error", "response.failed", "response.steer.failed"];
    if let Some(t) = value.get("type").and_then(Value::as_str) {
        if listed_static(&kinds, Some(t)).is_some() {
            o.insert("type".into(), Value::String(t.to_string()));
        }
    }
    for k in ["sequence_number", "status"] {
        if let Some(n) = top.get(k).filter(|n| n.is_i64() || n.is_u64()) {
            o.insert(k.into(), n.clone());
        }
    }
    if failed.is_some() {
        let response = top.get("response").expect("failed has response");
        o.insert(
            "response".into(),
            Value::Object(failed_response(response, fixed)),
        );
    } else if nested.is_some() {
        o.insert("error".into(), fixed);
    } else if let Value::Object(fields) = fixed {
        for (k, v) in fields {
            if k != "type" {
                o.insert(k, v);
            }
        }
    }
    Value::Object(o)
}

/// The response head and body after `--confidential`'s rule, or the route's
/// own when the status is under 400: the fixed JSON body with its own
/// Content-Type and Content-Length in place of the route's, other headers
/// kept, and no body for HEAD.
///
/// Upstream: `confidential_output.zig:196  pub fn head`.
pub fn rewrite_response(
    status: u16,
    headers: &axum::http::HeaderMap,
    body: &[u8],
    request_id: &str,
    head: bool,
) -> (axum::http::HeaderMap, Vec<u8>) {
    if status < 400 {
        return (headers.clone(), body.to_vec());
    }
    let fixed = http_body(status, body, request_id);
    let mut out = headers.clone();
    out.insert(
        axum::http::header::CONTENT_TYPE,
        axum::http::HeaderValue::from_static("application/json"),
    );
    if let Ok(len) = axum::http::HeaderValue::from_str(&fixed.len().to_string()) {
        out.insert(axum::http::header::CONTENT_LENGTH, len);
    }
    let sent = if head { Vec::new() } else { fixed };
    (out, sent)
}

/// The axum middleware: under `--confidential`, an error status's body is
/// rebuilt from fixed parts with a process-made request id; other replies
/// pass as they were.
///
/// Upstream: the `head` call in `http_conn.zig`'s reply finish.
pub async fn middleware(
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    let head = req.method() == axum::http::Method::HEAD;
    let response = next.run(req).await;
    if !active() || response.status().as_u16() < 400 {
        return response;
    }
    let (parts, body) = response.into_parts();
    let bytes = axum::body::to_bytes(body, 8 << 20)
        .await
        .unwrap_or_default();
    let id = format!("req-{}", next_serial());
    let (headers, sent) = rewrite_response(
        parts.status.as_u16(),
        &parts.headers,
        &bytes,
        &id,
        head,
    );
    let mut out = axum::response::Response::new(axum::body::Body::from(sent));
    *out.status_mut() = parts.status;
    *out.headers_mut() = headers;
    out
}

/// An error's status: the one it names, else its class from its type and
/// code (a refusal is 4xx, a failure 5xx).
fn status_of(named: Option<&Value>, kind: Option<&str>, code: Option<&str>) -> u16 {
    if let Some(n) = named.and_then(Value::as_i64) {
        return n.clamp(400, 599) as u16;
    }
    if let Some(c) = allowed_code(code) {
        for w in [
            wait_reason::RESTARTING.code,
            wait_reason::LOADING.code,
            wait_reason::RELOAD_FAILED.code,
            wait_reason::ENGINE_BUSY,
            wait_reason::ENGINE_UNAVAILABLE,
            wait_reason::MEMORY_PRESSURE,
        ] {
            if c == w {
                return 503;
            }
        }
    }
    if listed_static(&["overloaded_error"], kind).is_some() {
        return 503;
    }
    if listed_static(&["server_error", "api_error"], kind).is_some()
        || listed_static(&["server_error"], code).is_some()
    {
        return 500;
    }
    400
}

fn field_of<'a>(e: &'a Value, key: &str) -> Option<&'a str> {
    e.as_object().and_then(|o| o.get(key)).and_then(Value::as_str)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const MARKER: &str = "MARKER-7f3a";
    static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn parse(text: &str) -> Value {
        crate::json_parse::parse(text.as_bytes()).expect("json")
    }

    /// Mirrors `confidential_output_test.zig:57` (the event half).
    #[test]
    fn confidential_an_error_events_message_type_and_code_are_fixed_parts_another_event_is_as_given() {
        let _lock = TEST_LOCK.lock().unwrap();
        let chunk = parse("{\"choices\":[{\"delta\":{\"content\":\"MARKER-7f3a\"}}]}");
        let failed = parse("{\"error\":{\"message\":\"bad MARKER-7f3a\",\"type\":\"server_error\",\"code\":\"MARKER-7f3a\",\"param\":\"MARKER-7f3a\"}}");
        let bare = parse("{\"type\":\"error\",\"code\":\"context_length_exceeded\",\"message\":\"MARKER-7f3a\",\"param\":\"x\"}");
        let response = parse("{\"type\":\"response.failed\",\"response\":{\"id\":\"resp_1\",\"error\":{\"message\":\"MARKER-7f3a\",\"code\":\"server_error\"}}}");
        // the control: without the flag every event is as given
        assert_eq!(failed, event(failed.clone(), "req-1"));
        confine();
        let restore = Guard;
        assert_eq!(chunk, event(chunk.clone(), "req-1"));
        for v in [failed.clone(), bare.clone(), response] {
            let text = crate::json::stringify(&event(v, "req-1"), &Default::default());
            assert!(!text.contains(MARKER));
            assert!(text.contains("\"request_id\": \"req-1\""));
        }
        let kept = crate::json::stringify(&event(bare, "req-1"), &Default::default());
        assert!(kept.contains("\"code\": \"context_length_exceeded\""));
        assert!(kept.contains(errors::CONTEXT_LIMIT));
        // a refusal that names no status is still a refusal, and the event
        // keeps none of its echoed fields
        let lane = parse("{\"type\":\"error\",\"stream_id\":\"MARKER-7f3a\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"MARKER-7f3a\"}}");
        let shown = event(lane, "req-1");
        assert!(!crate::json::stringify(&shown, &Default::default()).contains(MARKER));
        assert_eq!(shown["error"]["message"], REFUSED_MESSAGE);
        // the caller's own value is left as it was
        assert!(crate::json::stringify(&failed, &Default::default()).contains(MARKER));
        drop(restore);
    }

    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            release();
        }
    }

    /// Mirrors `confidential_output_test.zig:166`'s protocol-shape half.
    #[test]
    fn confidential_protocol_shapes_survive_anthropics_top_level_type_and_response_steer_faileds_own_type() {
        let _lock = TEST_LOCK.lock().unwrap();
        confine();
        let _guard = Guard;
        let anthropic = "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"MARKER-7f3a\"}}";
        let text = http_body(400, anthropic.as_bytes(), "req-1");
        let body = crate::json_parse::parse(&text).expect("json");
        assert_eq!(body["type"], "error");
        assert_eq!(body["error"]["type"], "invalid_request_error");
        let steer = parse("{\"type\":\"response.steer.failed\",\"steer\":{\"input\":\"MARKER-7f3a\"},\"error\":{\"type\":\"invalid_request_error\",\"code\":\"steering_not_supported\",\"message\":\"x\"}}");
        let shown = event(steer, "req-1");
        assert_eq!(shown["type"], "response.steer.failed");
        assert_eq!(shown["error"]["code"], "steering_not_supported");
        assert!(!crate::json::stringify(&shown, &Default::default()).contains(MARKER));
    }

    /// Port-added: allowed sets, messages, error objects, HTTP bodies and
    /// stored failures are built only from the fixed parts.
    #[test]
    fn confidential_error_objects_and_http_bodies_use_only_fixed_parts() {
        let _lock = TEST_LOCK.lock().unwrap();
        assert_eq!(allowed_type(Some("server_error")), Some("server_error"));
        assert_eq!(allowed_type(Some("made-up")), None);
        assert_eq!(allowed_code(Some("not_supported")), Some("not_supported"));
        assert_eq!(allowed_code(Some("made-up")), None);
        assert_eq!(message(400, None), REFUSED_MESSAGE);
        assert_eq!(message(503, None), FAILED_MESSAGE);
        assert_eq!(message(500, Some("engine_loading")), wait_reason::LOADING.message);
        let e = error_object(
            400,
            Some("invalid_request_error"),
            Some("context_length_exceeded"),
            "req-9",
        );
        assert_eq!(e["request_id"], "req-9");
        assert_eq!(e["param"], Value::Null);
        assert_eq!(e["type"], "invalid_request_error");
        assert!(e["message"].as_str().unwrap().contains(errors::CONTEXT_LIMIT));
        let o = error_object(400, Some("bogus"), Some("bogus"), "req-9");
        assert_eq!(o["type"], Value::Null);
        assert_eq!(o["code"], Value::Null);
        assert_eq!(o["message"], REFUSED_MESSAGE);

        let body = http_body(400, b"not json MARKER-7f3a", "req-2");
        let text = String::from_utf8(body).unwrap();
        assert!(!text.contains(MARKER));
        assert!(text.contains("\"request_id\":\"req-2\"") || text.contains("\"request_id\": \"req-2\""));
        assert!(text.contains(REFUSED_MESSAGE));

        // stored failures keep only generated safe fields and the fixed error
        let stored = parse("{\"id\":\"resp_1\",\"object\":\"response\",\"status\":\"failed\",\"background\":true,\"created_at\":7,\"error\":{\"type\":\"server_error\",\"code\":\"made-up\",\"message\":\"MARKER-7f3a\"},\"output\":\"MARKER-7f3a\"}");
        assert_eq!(stored_failure(stored.clone(), "req-1")["error"]["message"], "MARKER-7f3a");
        confine();
        let _guard = Guard;
        let fixed = stored_failure(stored, "req-1");
        assert_eq!(fixed["id"], "resp_1");
        assert_eq!(fixed["object"], "response");
        assert_eq!(fixed["status"], "failed");
        assert_eq!(fixed["background"], true);
        assert_eq!(fixed["created_at"], 7);
        assert_eq!(fixed["error"]["message"], FAILED_MESSAGE);
        assert_eq!(fixed["error"]["code"], Value::Null);
        assert!(fixed.get("output").is_none());
        assert_eq!(line_message(Some(503), None), FAILED_MESSAGE);
        assert_eq!(
            line_message(None, Some(&json!({"type":"server_error","code":"made-up"}))),
            FAILED_MESSAGE
        );
    }

    /// Port-added: ports the fixed-code producer check to the Rust sources
    /// that write each code.
    #[test]
    fn confidential_every_fixed_code_a_producer_writes_is_kept_tied_to_the_file_that_writes_it() {
        let _lock = TEST_LOCK.lock().unwrap();
        let produced = [
            ("insufficient_scope", include_str!("routes.rs")),
            ("max_inflight_per_key_exceeded", include_str!("request_admission.rs")),
            ("admission_capacity_exceeded", include_str!("request_admission.rs")),
            ("requests_per_second_exceeded", include_str!("request_admission.rs")),
            ("background_limit_exceeded", include_str!("responses_background.rs")),
            ("reasoning_loop", include_str!("loop_stop.rs")),
            ("not_supported", include_str!("video_jobs.rs")),
            ("invalid_request_error", include_str!("errors.rs")),
            ("confidential", include_str!("auth_scope.rs")),
        ];
        for (code, source) in produced {
            assert!(source.contains(code), "{code} missing from producer");
            assert_eq!(allowed_code(Some(code)), Some(code));
        }
    }

    /// Port-added: the connection-bound head helper keeps only the fixed body
    /// and its Content-Type/Length, leaving other headers and HEAD's empty
    /// body as upstream does.
    #[test]
    fn confidential_rewrite_response_replaces_error_bodies_and_keeps_other_headers_under_confidential() {
        let mut headers = axum::http::HeaderMap::new();
        headers.insert("content-type", "text/plain".parse().unwrap());
        headers.insert("connection", "close".parse().unwrap());
        let (out, sent) = rewrite_response(
            400,
            &headers,
            b"{\"error\":{\"message\":\"MARKER-7f3a\",\"type\":\"bogus\",\"code\":\"bogus\"}}",
            "req-4",
            false,
        );
        assert_eq!(out["content-type"], "application/json");
        assert_eq!(out["connection"], "close");
        assert_eq!(
            out["content-length"].to_str().unwrap(),
            sent.len().to_string()
        );
        let text = String::from_utf8(sent.clone()).unwrap();
        assert!(!text.contains("MARKER-7f3a"));
        assert!(text.contains("\"request_id\":\"req-4\"") || text.contains("\"request_id\": \"req-4\""));
        let (_, empty) = rewrite_response(500, &headers, b"MARKER", "req-5", true);
        assert!(empty.is_empty());
        let (same, body) = rewrite_response(200, &headers, b"ok", "req-6", false);
        assert_eq!(same["content-type"], "text/plain");
        assert_eq!(body, b"ok");
    }

    /// Port-added: `next_serial` counts from one and `truthy` stays linked.
    #[test]
    fn confidential_serials_count_up_and_truthy_is_available() {
        let _lock = TEST_LOCK.lock().unwrap();
        let a = next_serial();
        let b = next_serial();
        assert!(b > a);
        assert!(crate::json::truthy(&json!(1)));
    }
}
