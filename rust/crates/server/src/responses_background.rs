//! `background: true` Responses: the queue limits, the pure job-state
//! transitions, cancellation route naming and query detection.
//!
//! Port of `zig/src/server/responses_background.zig` (386 lines). The thread
//! manager, run loop and store hookup need the ported server's request gate and
//! cancel registry (tracked gap: background Responses manager); the pure
//! limits, `failed` / `ending` response shapes, `cancelPath` and `streamAsked`
//! are ported whole.

use crate::json;
use serde_json::{Map, Value};

/// Background responses queued or running at once, on the server and per API
/// key, and the request bytes they hold.
///
/// Upstream: `Limits` (responses_background.zig:14).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub jobs: usize,
    pub per_key: usize,
    pub bytes: usize,
}

impl Default for Limits {
    fn default() -> Limits {
        Limits {
            jobs: 64,
            per_key: 16,
            bytes: 256 << 20,
        }
    }
}

/// How long a cancel waits for its response to end before it answers with the
/// response as it stands.
///
/// Upstream: `cancel_wait_ms` (responses_background.zig:17).
pub const CANCEL_WAIT_MS: u64 = 2000;

/// The response failed with the chat route's error (`payload`, or none):
/// "invalid_prompt" for the request's own fault.
///
/// Upstream: `failed` (responses_background.zig:283).
pub fn failed(base: &Map<String, Value>, payload: &Value) -> Value {
    let why = payload.get("error").unwrap_or(&Value::Null);
    let own = json::str_or(why.get("type")) == "invalid_request_error";
    let mut e = Map::new();
    e.insert(
        "code".into(),
        Value::String(if own { "invalid_prompt" } else { "server_error" }.to_string()),
    );
    e.insert(
        "message".into(),
        Value::String(
            json::str_field(why, "message")
                .unwrap_or("the background response ended without a reply")
                .to_string(),
        ),
    );
    let mut o = base.clone();
    o.insert("status".into(), Value::String("failed".into()));
    o.insert("error".into(), Value::Object(e));
    Value::Object(o)
}

/// The end as kept: the turn's response, or a failure; once a cancel was
/// answered, "cancelled".
///
/// Upstream: `Job.ending` (responses_background.zig:266).
pub fn ending(cancelled: bool, base: &Map<String, Value>, got: Option<&Value>) -> Option<Value> {
    if !cancelled {
        return Some(match got {
            Some(v) => v.clone(),
            None => failed(base, &Value::Null),
        });
    }
    let mut o = match got.and_then(Value::as_object) {
        Some(obj) => obj.clone(),
        None => base.clone(),
    };
    o.remove("completed_at");
    o.insert("status".into(), Value::String("cancelled".into()));
    o.insert("incomplete_details".into(), Value::Null);
    o.insert("error".into(), Value::Null);
    Some(Value::Object(o))
}

/// The response as a poll shows it: as created, with the status it has now.
///
/// Upstream: `Job.snapshot` (responses_background.zig:230).
pub fn snapshot(base: &Map<String, Value>, state: &str, cancelled: bool) -> Value {
    let mut o = base.clone();
    o.insert(
        "status".into(),
        Value::String(if cancelled { "cancelled" } else { state }.to_string()),
    );
    Value::Object(o)
}

/// The id in a `/v1/responses/{id}/cancel` route (or without `/v1`), else None.
///
/// Upstream: `cancelPath` (responses_background.zig:328).
pub fn cancel_path(route: &str) -> Option<&str> {
    let route = route.strip_suffix("/cancel")?;
    // `responses.route` accepts `/v1/responses/{id}`, `/responses/{id}` and
    // with or without `/v1` prefixes.
    let id = route_id(route)?;
    if id.is_empty() {
        None
    } else {
        Some(id)
    }
}

/// The response id at the end of a responses path, as `responses.route` reads
/// it (`responses.zig`'s route table).
fn route_id(route: &str) -> Option<&str> {
    let stripped = route.strip_prefix("/v1").unwrap_or(route);
    let rest = stripped.strip_prefix("/responses/")?;
    if rest.is_empty() || rest.contains('/') {
        return None;
    }
    Some(rest)
}

/// `stream=true` (or 1) in a GET's query: an event stream asked of a stored
/// response.
///
/// Upstream: `streamAsked` (responses_background.zig:366).
pub fn stream_asked(path: &str) -> bool {
    let Some(q) = path.find('?') else {
        return false;
    };
    for pair in path[q + 1..].split('&') {
        let Some(eq) = pair.find('=') else {
            continue;
        };
        if &pair[..eq] != "stream" {
            continue;
        }
        let value = &pair[eq + 1..];
        return value.eq_ignore_ascii_case("true") || value == "1";
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Upstream: `responses_background.zig:379  test "the cancel route names
    /// one response id, and only stream=true asks for a stream"`.
    #[test]
    fn cancel_route_names_one_id_and_only_stream_true_asks_for_a_stream() {
        assert_eq!(cancel_path("/v1/responses/resp_a/cancel"), Some("resp_a"));
        assert_eq!(cancel_path("/responses/resp_b/cancel"), Some("resp_b"));
        for r in [
            "/v1/responses/cancel",
            "/v1/responses//cancel",
            "/v1/responses/a/b/cancel",
            "/v1/responses/a",
        ] {
            assert_eq!(cancel_path(r), None, "{r}");
        }
        assert!(stream_asked("/v1/responses/r?stream=true&starting_after=3"));
        assert!(stream_asked("/v1/responses/r?include=x&stream=1"));
        for p in [
            "/v1/responses/r",
            "/v1/responses/r?stream=false",
            "/v1/responses/r?streams=true",
        ] {
            assert!(!stream_asked(p), "{p}");
        }
    }

    /// Port-added: the failed and cancelled response shapes.
    #[test]
    fn failed_and_cancelled_response_shapes_follow_upstream() {
        let base = json!({"id": "resp_1", "background": true, "completed_at": 123});
        let base = base.as_object().unwrap();
        let own = failed(
            base,
            &json!({"error": {"type": "invalid_request_error", "message": "bad field"}}),
        );
        assert_eq!(own["status"], "failed");
        assert_eq!(own["error"]["code"], "invalid_prompt");
        assert_eq!(own["error"]["message"], "bad field");
        let other = failed(base, &Value::Null);
        assert_eq!(other["error"]["code"], "server_error");
        assert_eq!(
            other["error"]["message"],
            "the background response ended without a reply"
        );
        let got = json!({"id": "resp_1", "status": "completed", "completed_at": 9});
        let cancelled = ending(true, base, Some(&got)).unwrap();
        assert_eq!(cancelled["status"], "cancelled");
        assert!(cancelled.get("completed_at").is_none());
        assert!(cancelled["error"].is_null());
        assert!(cancelled["incomplete_details"].is_null());
        let snap = snapshot(base, "in_progress", false);
        assert_eq!(snap["status"], "in_progress");
        let snap = snapshot(base, "in_progress", true);
        assert_eq!(snap["status"], "cancelled");
        assert_eq!(Limits::default().jobs, 64);
        assert_eq!(CANCEL_WAIT_MS, 2000);
    }
}
