//! Python-compatible SSE: the head, data frames, typed event frames and
//! `[DONE]`.
//!
//! Port of `zig/src/server/sse.zig` (48 lines). The Zig `Conn` writer calls
//! become pure frame builders over strings; the axum route layer writes the
//! returned bytes. `fixed` applies `--confidential`'s event rule to every
//! payload, as upstream does before serialising.

use crate::json_write::dumps;
use serde_json::Value;

/// The headers of a `200 text/event-stream` reply whose connection closes
/// after the stream.
///
/// Upstream: `open` (sse.zig:9) — `Content-Type`, `Cache-Control`, `Connection`.
pub fn open_headers() -> [(&'static str, &'static str); 3] {
    [
        ("Content-Type", "text/event-stream"),
        ("Cache-Control", "no-cache"),
        ("Connection", "close"),
    ]
}

/// Under `--confidential`, an error event's fixed parts and the request id;
/// other payloads as given.
///
/// Upstream: `fixed` (sse.zig:45).
pub fn fixed(payload: Value, request_id: &str) -> Value {
    crate::confidential_output::event(payload, request_id)
}

/// `data: {json}` and a blank line.
///
/// Upstream: `data` (sse.zig:18).
pub fn data(payload: &Value, request_id: &str) -> String {
    let shown = fixed(payload.clone(), request_id);
    format!("data: {}\n\n", dumps(&shown))
}

/// An SSE comment line, which clients skip: it keeps a stream alive while
/// nothing else is sent.
///
/// Upstream: `comment` (sse.zig:27).
pub fn comment() -> &'static str {
    ": keepalive\n\n"
}

/// The stream terminator.
///
/// Upstream: `done` (sse.zig:31).
pub fn done() -> &'static str {
    "data: [DONE]\n\n"
}

/// `event: KIND` then its data line (Responses and Messages events).
///
/// Upstream: `event` (sse.zig:36).
pub fn event(kind: &str, payload: &Value, request_id: &str) -> String {
    let shown = fixed(payload.clone(), request_id);
    format!("event: {kind}\ndata: {}\n\n", dumps(&shown))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Port-added: the head headers, a data frame with Python spacing, the
    /// keepalive comment, `[DONE]`, and a typed event frame.
    #[test]
    fn frames_match_pythons_sse_wire() {
        assert_eq!(
            open_headers(),
            [
                ("Content-Type", "text/event-stream"),
                ("Cache-Control", "no-cache"),
                ("Connection", "close"),
            ]
        );
        assert_eq!(
            data(&json!({"a": 1, "b": [true, null]}), "req-1"),
            "data: {\"a\": 1, \"b\": [true, null]}\n\n"
        );
        assert_eq!(comment(), ": keepalive\n\n");
        assert_eq!(done(), "data: [DONE]\n\n");
        assert_eq!(
            event("response.created", &json!({"type": "response.created"}), "req-2"),
            "event: response.created\ndata: {\"type\": \"response.created\"}\n\n"
        );
    }

    /// Port-added: under `--confidential` an error event's payload is rebuilt
    /// from fixed parts with the request id; ordinary events pass unchanged.
    #[test]
    fn confidential_error_events_are_rebuilt_from_fixed_parts() {
        let _lock = crate::confidential_output::test_lock();
        crate::confidential_output::release();
        assert_eq!(
            event(
                "error",
                &json!({"type": "error", "error": {"type": "invalid_api_key", "message": "secret key sk-x"}}),
                "req-3"
            ),
            "event: error\ndata: {\"type\": \"error\", \"error\": {\"type\": \"invalid_api_key\", \"message\": \"secret key sk-x\"}}\n\n"
        );
        crate::confidential_output::confine();
        let framed = event(
            "error",
            &json!({"type": "error", "error": {"type": "invalid_api_key", "message": "secret key sk-x"}}),
            "req-3",
        );
        assert!(!framed.contains("sk-x"), "{framed}");
        assert!(framed.contains("\"request_id\": \"req-3\""), "{framed}");
        assert!(framed.starts_with("event: error\ndata: "));
        let plain = data(&json!({"type": "response.created", "id": "r"}), "req-4");
        assert_eq!(plain, "data: {\"type\": \"response.created\", \"id\": \"r\"}\n\n");
        // restoring the global flag happens before the lock guard drops on a
        // panic too: release explicitly here
        crate::confidential_output::release();
    }
}
