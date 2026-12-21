//! --loop-guard-stop: the finish reason and the error a reply carries when the
//! loop guard ended it in its reasoning.
//!
//! Port of `zig/src/server/loop_stop.zig` (21 lines).

/// OpenAI's finish reason for a reply the server ended before its answer,
/// which OpenAI-compatible clients all parse (loop_stop.zig:6).
pub const FINISH_REASON: &str = "content_filter";

/// The error's `code`, which a client keys on (loop_stop.zig:9).
pub const CODE: &str = "reasoning_loop";

/// OpenAI's error object for a stopped reply: beside a whole reply's choices,
/// or as a stream's last event (loop_stop.zig:12).
#[must_use]
pub fn error_body(period: u32) -> serde_json::Value {
    serde_json::json!({
        "message": format!(
            "the loop guard ended the reply in its reasoning, which repeated a {period}-token cycle: no answer or tool calls follow (--loop-guard-stop)"
        ),
        "type": "server_error",
        "param": null,
        "code": CODE,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk; this one pins the OpenAI-shaped body.
    #[test]
    fn the_error_body_names_the_cycle_and_the_code() {
        let body = error_body(300);
        assert_eq!(body["type"], "server_error");
        assert_eq!(body["param"], serde_json::Value::Null);
        assert_eq!(body["code"], CODE);
        let message = body["message"].as_str().unwrap();
        assert!(message.contains("300-token cycle"), "{message}");
        assert!(message.contains("--loop-guard-stop"), "{message}");
        assert_eq!(FINISH_REASON, "content_filter");
    }
}
