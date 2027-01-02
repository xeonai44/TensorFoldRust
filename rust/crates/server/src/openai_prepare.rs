//! A chat body checked and rendered as its run would be, never submitted:
//! the pure outcome and refusal planning of a Responses warmup.
//!
//! Host port of `zig/src/server/openai_prepare.zig` (55 lines): the
//! `PrepareResult` union, the chat route's refusal wrapper (which logs a
//! client refusal under the request id and wraps `openai.errorBody` for
//! `"messages"` under `"error"`), the out-of-memory result, and the failure
//! mapping for a refused or cancelled prepare. The server-bound `prepare`
//! flow (`openai.plan` then `chat.prepare` with a `Gone` probe) stays in the
//! route layer. Also carries `openai.failStatus` (`openai.zig:80`), the
//! matching status rule for an unsent reply.

use crate::errors::{self, Kind, Refused};
use crate::log;
use serde_json::Value;

/// Upstream: `openai_prepare.zig:11  pub const PrepareResult`.
pub enum PrepareResult {
    /// Rendered and checked: the caller reads `prompt_len` and hands it to
    /// its release.
    ///
    /// Labelled adaptation: boxed so the outcome enum stays small.
    Prepared(Box<crate::chat::Prepared>),
    /// The whole error reply `runNamed` would send before its run.
    Refused { status: u16, payload: Value },
    /// The client left while it was prepared.
    Cancelled,
}

/// A chat prepare failure as `openai_prepare.zig:24`'s catch switch sees it.
pub enum PrepareFailure {
    Cancelled,
    OutOfMemory,
    Failed,
    Refused(Refused),
}

/// The status a refused run sends (`Run.fail`, `serve --check-request`): the
/// request's own, or 500 for a server/other kind.
///
/// Upstream: `openai.zig:80  pub fn failStatus`.
#[must_use]
pub fn fail_status(cx: &Refused) -> u16 {
    if !matches!(cx.kind, Kind::Other | Kind::Server) {
        cx.status()
    } else {
        500
    }
}

/// The chat route's error reply for `refused`, logged as its refusal when it
/// is the client's (non-server kind and nonempty id).
///
/// Upstream: `openai_prepare.zig:49  fn refusal`.
#[must_use]
pub fn refusal(id: &str, refused: &Refused, status: u16) -> PrepareResult {
    if refused.kind != Kind::Server
        && !id.is_empty()
        && let Some(line) = log::refused_line(id, &refused.message)
    {
        log::line(&line);
    }
    PrepareResult::Refused {
        status,
        payload: errors::wrap_error(errors::error_body(refused, "messages")),
    }
}

/// The 500 out-of-memory result: an empty id (so never logged as a client
/// refusal) and the server message alone.
///
/// Upstream: `openai_prepare.zig:44  fn outOfMemory`.
#[must_use]
pub fn out_of_memory() -> PrepareResult {
    refusal("", &Refused::server("out of memory"), 500)
}

/// `openai.plan`'s catch: an out-of-memory failure rewrites the message and
/// keeps the context's kind/status; any other refusal is sent as its status.
///
/// Upstream: `openai_prepare.zig:26-30`.
#[must_use]
pub fn plan_failure(id: &str, refused: &Refused, out_of_memory: bool) -> PrepareResult {
    let reply = if out_of_memory {
        Refused {
            kind: refused.kind,
            message: "out of memory".to_string(),
            code: None,
            handover_status: None,
        }
    } else {
        refused.clone()
    };
    refusal(id, &reply, reply.status())
}

/// `chat.prepare`'s catch: cancelled passes through, out-of-memory is the
/// empty-id 500, a failed reply is the 500 server message, and a refused
/// prepare promotes `other` to `server` before choosing 500 or its status.
///
/// Upstream: `openai_prepare.zig:33-42`.
#[must_use]
pub fn prepare_failure(id: &str, failure: PrepareFailure) -> PrepareResult {
    match failure {
        PrepareFailure::Cancelled => PrepareResult::Cancelled,
        PrepareFailure::OutOfMemory => out_of_memory(),
        PrepareFailure::Failed => refusal(id, &Refused::server("the reply failed"), 500),
        PrepareFailure::Refused(mut refused) => {
            if refused.kind == Kind::Other {
                refused.kind = Kind::Server;
            }
            let status = if refused.kind == Kind::Server {
                500
            } else {
                refused.status()
            };
            refusal(id, &refused, status)
        }
    }
}

/// The status and payload of a refused result, or `None` for prepared or
/// cancelled outcomes.
#[must_use]
pub fn refused(result: &PrepareResult) -> Option<(u16, &Value)> {
    match result {
        PrepareResult::Refused { status, payload } => Some((*status, payload)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Port-added: the refusal wrapper writes `errorBody` over `"messages"`
    /// under `"error"` at the requested status, for every refusal kind.
    #[test]
    fn refusal_wraps_the_messages_error_body_at_the_given_status() {
        let request = Refused::request("messages must be a list");
        assert_eq!(
            refused(&refusal("chatcmpl-1", &request, request.status())),
            Some((
                400,
                &json!({"error": {"message": "messages must be a list", "type": "invalid_request_error"}})
            ))
        );
        let context = Refused::context_length("too long");
        assert_eq!(
            refused(&refusal("chatcmpl-1", &context, context.status())),
            Some((
                400,
                &json!({
                    "error": {
                        "message": "too long",
                        "type": "invalid_request_error",
                        "param": "messages",
                        "code": "context_length_exceeded",
                    }
                })
            ))
        );
        let other = Refused::other("bad value");
        assert_eq!(
            refused(&refusal("chatcmpl-1", &other, other.status())),
            Some((400, &json!({"error": {"message": "bad value"}})))
        );
        let server = Refused::server("the reply failed");
        assert_eq!(
            refused(&refusal("chatcmpl-1", &server, 500)),
            Some((500, &json!({"error": {"message": "the reply failed"}})))
        );
    }

    /// Port-added: the out-of-memory result is the 500 server message with no
    /// refusal type and no request id.
    #[test]
    fn out_of_memory_is_a_500_server_message() {
        let result = out_of_memory();
        assert_eq!(
            refused(&result),
            Some((500, &json!({"error": {"message": "out of memory"}})))
        );
    }

    /// Port-added: plan failures keep the context's status (out-of-memory
    /// rewrites only the message, as upstream's `cx.message` assignment
    /// does) and refused prepares promote `other` to a 500 server result.
    #[test]
    fn plan_and_prepare_failures_map_to_the_upstream_outcomes() {
        // plan's OOM: the default request kind keeps its 400 status
        let empty = Refused::request("");
        let planned = plan_failure("chatcmpl-1", &empty, true);
        assert_eq!(
            refused(&planned),
            Some((
                400,
                &json!({
                    "error": {
                        "message": "out of memory",
                        "type": "invalid_request_error",
                    }
                })
            ))
        );
        let capacity = Refused::capacity("busy");
        assert_eq!(
            refused(&plan_failure("chatcmpl-1", &capacity, false)),
            Some((
                503,
                &json!({"error": {"message": "busy", "type": "invalid_request_error"}})
            ))
        );
        let unimplemented = Refused::unimplemented("missing");
        assert_eq!(
            refused(&plan_failure("chatcmpl-1", &unimplemented, false)),
            Some((
                501,
                &json!({"error": {"message": "missing", "type": "invalid_request_error"}})
            ))
        );

        assert!(matches!(
            prepare_failure("chatcmpl-1", PrepareFailure::Cancelled),
            PrepareResult::Cancelled
        ));
        assert_eq!(
            refused(&prepare_failure("chatcmpl-1", PrepareFailure::OutOfMemory)),
            Some((500, &json!({"error": {"message": "out of memory"}})))
        );
        assert_eq!(
            refused(&prepare_failure("chatcmpl-1", PrepareFailure::Failed)),
            Some((500, &json!({"error": {"message": "the reply failed"}})))
        );
        let refused_prepare = prepare_failure(
            "chatcmpl-1",
            PrepareFailure::Refused(Refused::request("no room")),
        );
        assert_eq!(
            refused(&refused_prepare),
            Some((
                400,
                &json!({"error": {"message": "no room", "type": "invalid_request_error"}})
            ))
        );
        let other_prepare = prepare_failure(
            "chatcmpl-1",
            PrepareFailure::Refused(Refused::other("bad value")),
        );
        assert_eq!(
            refused(&other_prepare),
            Some((500, &json!({"error": {"message": "bad value"}})))
        );
        let server_prepare = prepare_failure(
            "chatcmpl-1",
            PrepareFailure::Refused(Refused::server("failed")),
        );
        assert_eq!(
            refused(&server_prepare),
            Some((500, &json!({"error": {"message": "failed"}})))
        );
    }

    /// Port-added: `openai.failStatus` keeps request-family statuses and maps
    /// `other`/`server` to 500.
    #[test]
    fn fail_status_maps_other_and_server_to_500() {
        assert_eq!(fail_status(&Refused::request("x")), 400);
        assert_eq!(fail_status(&Refused::context_length("x")), 400);
        assert_eq!(fail_status(&Refused::unimplemented("x")), 501);
        assert_eq!(fail_status(&Refused::capacity("x")), 503);
        assert_eq!(fail_status(&Refused::other("x")), 500);
        assert_eq!(fail_status(&Refused::server("x")), 500);
    }
}
