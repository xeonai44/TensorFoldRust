//! `/v1/imprint`: how much of a conversation the server resumes and from
//! where, a disk read into RAM now, and forgetting.
//!
//! Host port of `zig/src/server/imprint_routes.zig` (126 lines): the pure
//! planning half — the 200 reply shape for every ask operation, the salted
//! lookup key (`askKey`) and the disabled-route wording. The HTTP handlers,
//! chat rendering and engine ask plumbing stay in the route layer.

use crate::errors::{self, Refused};
use serde_json::{Map, Value, json};
use tensorfold_lanes::rows_ask::{Ask, Op};
use tensorfold_lanes::rows_read::ResumeFrom;

/// An answer comes from the engine thread between rounds; a long prompt pass
/// can hold it this long.
///
/// Upstream: `imprint_routes.zig:20  const wait_ms`.
pub const WAIT_MS: u32 = 10 * 60 * 1000;

/// The 501 message for an engine with no imprint hook.
///
/// Upstream: `imprint_routes.zig:76`.
pub const NO_IMPRINT_MESSAGE: &str = "this engine keeps no prompt states it can report on";

/// The 503 message when the engine did not answer within [`WAIT_MS`].
///
/// Upstream: `imprint_routes.zig:80`.
pub const TIMEOUT_MESSAGE: &str = "the engine did not answer in time";

/// The 404 message when saved conversations are off, naming both disk-cache
/// spellings.
///
/// Upstream: `imprint_routes.zig:118  fn off`.
pub const OFF_MESSAGE: &str = "saved conversations are off: start the server with --prompt-cache-disk DIR (or --learn-conversations)";

/// The timeout log line: `imprint: the engine did not answer in {s} s`.
///
/// Upstream: `imprint_routes.zig:79`.
#[must_use]
pub fn timeout_log(ms: u32) -> String {
    format!("imprint: the engine did not answer in {} s", ms / 1000)
}

/// The 404 body a disabled route sends: `{"error": {"message": ...}}`.
///
/// Upstream: `imprint_routes.zig:117  fn off`.
#[must_use]
pub fn off_body() -> Value {
    json!({"error": {"message": OFF_MESSAGE}})
}

/// What an ask looks up: a salted request's key (its salt's states only),
/// else its tokens as before.
///
/// Upstream: `imprint_routes.zig:62  pub fn askKey`.
#[must_use]
pub fn ask_key<'a>(r: &tensorfold_engine::Request<'a>) -> &'a [u32] {
    if r.salted { r.cache_key } else { r.prompt }
}

/// The request's refusal as the route sends it: `openai.errorBody` over
/// `"messages"`, wrapped under `"error"`, with `cx.status()`.
///
/// Upstream: `imprint_routes.zig:123  fn refuse`.
#[must_use]
pub fn refusal(cx: &Refused) -> (u16, Value) {
    (
        cx.status(),
        errors::wrap_error(errors::error_body(cx, "messages")),
    )
}

/// The answer as JSON: where the next request would resume, and what a load
/// or a forget did.
///
/// Upstream: `imprint_routes.zig:88  fn reply`.
#[must_use]
pub fn reply(ask: &Ask) -> Value {
    let mut o = Map::new();
    o.insert(
        "object".into(),
        json!(match ask.op {
            Op::Where => "imprint.resume",
            Op::Load => "imprint.load",
            Op::Forget => "imprint.forget",
            Op::Flush => "prompt_cache.flush",
            Op::ScopeOpen | Op::ScopeDrop | Op::ExportState | Op::ImportState => "imprint.handover",
        }),
    );
    o.insert("disk".into(), json!(ask.disk));
    if ask.op == Op::Forget {
        o.insert("freed_bytes".into(), json!(ask.freed));
        return Value::Object(o);
    }
    let x = &ask.out;
    o.insert("tokens".into(), json!(x.tokens));
    o.insert(
        "resume_from".into(),
        json!(match x.from {
            ResumeFrom::Ram => "ram",
            ResumeFrom::Disk => "disk",
            ResumeFrom::None => "none",
        }),
    );
    o.insert("ram_tokens".into(), json!(x.ram));
    o.insert("disk_tokens".into(), json!(x.disk));
    o.insert("disk_bytes".into(), json!(x.disk_bytes));
    o.insert("wait_seconds".into(), json!(x.seconds));
    if ask.op == Op::Load {
        o.insert("loaded_tokens".into(), json!(ask.loaded));
        o.insert("load_seconds".into(), json!(ask.load_seconds));
    }
    Value::Object(o)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache_salt;
    use serde_json::json;
    use tensorfold_lanes::rows_ask::Ask;

    /// Upstream: `cache_salt_test.zig:388  test "the routes: Messages passes
    /// the salt on, and an imprint ask looks up a salted request by its
    /// salted key"` (the `askKey` half).
    ///
    /// Adaptation: the request's fields become owned scratch requests over
    /// the same prompt and salted key.
    #[test]
    fn an_imprint_ask_looks_up_a_salted_request_by_its_salted_key() {
        let salt_a: u64 = 0x51a7;
        let prompt = [1u32, 2, 3, 4, 5];
        let key = cache_salt::salted(&prompt, salt_a).expect("salted key");
        let plain = tensorfold_engine::Request {
            prompt: &prompt,
            ..tensorfold_engine::Request::default()
        };
        assert_eq!(ask_key(&plain), prompt.as_slice());
        let salted = tensorfold_engine::Request {
            prompt: &prompt,
            cache_key: &key,
            salted: true,
            ..tensorfold_engine::Request::default()
        };
        assert_eq!(ask_key(&salted), key.as_slice());
    }

    /// Upstream: `late_system_test.zig:213  test "/v1/imprint: disabled routes
    /// name both disk-cache spellings; enabled routes reach the engine"` (the
    /// disabled-route wording).
    ///
    /// Adaptation: the HTTP exchange becomes the pure message and body the
    /// route sends with status 404.
    #[test]
    fn disabled_routes_name_both_disk_cache_spellings() {
        let off = "saved conversations are off: start the server with --prompt-cache-disk DIR (or --learn-conversations)";
        assert_eq!(OFF_MESSAGE, off);
        assert_eq!(off_body(), json!({"error": {"message": off}}));
        assert!(OFF_MESSAGE.contains("--prompt-cache-disk"));
        assert!(OFF_MESSAGE.contains("--learn-conversations"));
    }

    /// Port-added: every ask operation's reply shape, field order and
    /// values, including forget's short form and load's extra fields.
    #[test]
    fn replies_match_each_operations_json_shape() {
        let mut where_ask = Ask::new(Op::Where);
        where_ask.disk = true;
        where_ask.out.tokens = 12;
        where_ask.out.ram = 4;
        where_ask.out.disk = 8;
        where_ask.out.disk_bytes = 128;
        where_ask.out.from = ResumeFrom::Ram;
        where_ask.out.seconds = 0.25;
        let got = reply(&where_ask);
        assert_eq!(
            got,
            json!({
                "object": "imprint.resume",
                "disk": true,
                "tokens": 12,
                "resume_from": "ram",
                "ram_tokens": 4,
                "disk_tokens": 8,
                "disk_bytes": 128,
                "wait_seconds": 0.25,
            })
        );
        let keys: Vec<&str> = got
            .as_object()
            .expect("object")
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(
            keys,
            [
                "object",
                "disk",
                "tokens",
                "resume_from",
                "ram_tokens",
                "disk_tokens",
                "disk_bytes",
                "wait_seconds",
            ]
        );

        let mut load = Ask::new(Op::Load);
        load.disk = true;
        load.loaded = 6;
        load.load_seconds = 0.5;
        load.out.tokens = 12;
        load.out.disk = 12;
        load.out.disk_bytes = 64;
        load.out.from = ResumeFrom::Disk;
        load.out.seconds = 0.75;
        assert_eq!(
            reply(&load),
            json!({
                "object": "imprint.load",
                "disk": true,
                "tokens": 12,
                "resume_from": "disk",
                "ram_tokens": 0,
                "disk_tokens": 12,
                "disk_bytes": 64,
                "wait_seconds": 0.75,
                "loaded_tokens": 6,
                "load_seconds": 0.5,
            })
        );

        let mut forget = Ask::new(Op::Forget);
        forget.disk = true;
        forget.freed = 4096;
        forget.out.tokens = 12;
        assert_eq!(
            reply(&forget),
            json!({"object": "imprint.forget", "disk": true, "freed_bytes": 4096})
        );

        let mut flush = Ask::new(Op::Flush);
        flush.out.from = ResumeFrom::None;
        assert_eq!(
            reply(&flush),
            json!({
                "object": "prompt_cache.flush",
                "disk": false,
                "tokens": 0,
                "resume_from": "none",
                "ram_tokens": 0,
                "disk_tokens": 0,
                "disk_bytes": 0,
                "wait_seconds": 0.0,
            })
        );
        for op in [
            Op::ScopeOpen,
            Op::ScopeDrop,
            Op::ExportState,
            Op::ImportState,
        ] {
            let ask = Ask::new(op);
            assert_eq!(reply(&ask)["object"], "imprint.handover");
        }
    }

    /// Port-added: the refusal wrapper matches `errors.error_body` over
    /// `"messages"` under `"error"`, with the refusal's status.
    #[test]
    fn refusals_wrap_the_messages_error_body_with_the_refusals_status() {
        let request = Refused::request("model must be a string");
        assert_eq!(
            refusal(&request),
            (
                400,
                json!({"error": {"message": "model must be a string", "type": "invalid_request_error"}})
            )
        );
        let context = Refused::context_length("too long");
        assert_eq!(
            refusal(&context),
            (
                400,
                json!({
                    "error": {
                        "message": "too long",
                        "type": "invalid_request_error",
                        "param": "messages",
                        "code": "context_length_exceeded",
                    }
                })
            )
        );
        let server = Refused::server("the reply failed");
        assert_eq!(
            refusal(&server),
            (500, json!({"error": {"message": "the reply failed"}}))
        );
        assert_eq!(
            timeout_log(WAIT_MS),
            "imprint: the engine did not answer in 600 s"
        );
        assert_eq!(
            NO_IMPRINT_MESSAGE,
            "this engine keeps no prompt states it can report on"
        );
        assert_eq!(TIMEOUT_MESSAGE, "the engine did not answer in time");
    }
}
