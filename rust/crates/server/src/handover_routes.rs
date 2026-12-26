//! #2349 routes: make and delete a scope, export and import its bundle; a
//! chat's handover is checked before render. The HTTP transport and engine
//! ask plumbing stay in the route; this module is the host-testable route
//! table, body validation and response planning.
//!
//! Port of `zig/src/server/handover_routes.zig` (260 lines).

use crate::errors::Refused;
use crate::handover::{self, Checked, Registry};
use serde_json::{json, Map, Value};

/// Upstream: `handover_routes.zig:20  pub const Route`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Route {
    Create,
    ExportState,
    ImportState,
}

/// Upstream: `handover_routes.zig:22  pub fn postRoute`.
pub fn post_route(route: &str) -> Option<Route> {
    match route {
        "/v1/imprint/handover" => Some(Route::Create),
        "/v1/imprint/export" => Some(Route::ExportState),
        "/v1/imprint/import" => Some(Route::ImportState),
        _ => None,
    }
}

/// Upstream: `handover_routes.zig:29  pub const delete_path`.
pub const DELETE_PATH: &str = "/v1/imprint/handover";

/// One refusal the route sends: HTTP status, machine code and message.
/// Upstream's `errors.Refused` carries the same through `cx.handover`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Problem {
    pub status: u16,
    pub code: String,
    pub message: String,
}

impl Problem {
    fn simple(status: u16, code: &str, message: impl Into<String>) -> Problem {
        Problem {
            status,
            code: code.to_string(),
            message: message.into(),
        }
    }

    /// The refusal when handover is off on the server.
    ///
    /// Upstream: `handover_routes.zig:65  "handover is off: ..."`.
    pub fn unsupported() -> Problem {
        Problem::simple(
            404,
            "handover_unsupported",
            "handover is off: start the server with --handover and --prompt-cache-disk DIR",
        )
    }

    /// A registry refusal (`handover.Refusal`'s status and code).
    ///
    /// Upstream: `handover_routes.zig:46  cx.handover(...)`.
    pub fn from_registry(r: handover::Refusal) -> Problem {
        Problem {
            status: r.status(),
            code: r.code().to_string(),
            message: "this handover's id and token reach no scope here".to_string(),
        }
    }

    fn request(refused: Refused) -> Problem {
        Problem::simple(400, "invalid_request_error", refused.message)
    }
}

/// A chat body's `handover` object (`id`, `token`).
///
/// Upstream: `handover_routes.zig:51  const Pair`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pair {
    pub id: handover::Id,
    pub token: handover::Token,
}

/// Upstream: `handover_routes.zig:53  fn parsePair`.
pub fn parse_pair(v: &Value) -> Result<Pair, Refused> {
    let Some(obj) = v.as_object() else {
        return Err(Refused::request(
            "handover must be an object with \"id\" and \"token\"",
        ));
    };
    let id_v = obj
        .get("id")
        .ok_or_else(|| Refused::request("handover.id is required"))?;
    let token_v = obj
        .get("token")
        .ok_or_else(|| Refused::request("handover.token is required"))?;
    let (Some(id_text), Some(token_text)) = (id_v.as_str(), token_v.as_str()) else {
        return Err(Refused::request(
            "handover.id and handover.token must be strings",
        ));
    };
    let id = handover::parse_hex::<16>(id_text)
        .ok_or_else(|| Refused::request("handover.id must be 32 hex digits"))?;
    let token = handover::parse_hex::<32>(token_text)
        .ok_or_else(|| Refused::request("handover.token must be 64 hex digits"))?;
    Ok(Pair { id, token })
}

/// Validate a chat body's `handover` object and resolve the scope its id and
/// token reach. Returns scope 0 when handover is disabled, as upstream
/// `scopeOf` does.
///
/// Upstream: `handover_routes.zig:42  pub fn scopeOf`.
pub fn scope_of(
    registry: &Registry,
    enabled: bool,
    v: &Value,
    now: i128,
) -> Result<u64, Problem> {
    if !enabled {
        return Ok(0);
    }
    let pair = parse_pair(v).map_err(Problem::request)?;
    match registry.check(pair.id, pair.token, now) {
        Checked::Scope(scope) => Ok(scope),
        Checked::Refused(r) => Err(Problem::from_registry(r)),
    }
}

/// The expiry times an export ask carries: both milliseconds from the
/// epoch, the second `lifetime_ns` later.
///
/// Upstream: `handover_routes.zig:138-139  ask.now_ms / ask.expires_ms`.
pub fn export_times(now_ns: i128) -> (i64, i64) {
    let now_ms = (now_ns / 1_000_000) as i64;
    let lifetime_ms = (handover::LIFETIME_NS / 1_000_000) as i64;
    (now_ms, now_ms + lifetime_ms)
}

/// `POST /v1/imprint/handover`'s reply after the scope was opened.
///
/// Upstream: `handover_routes.zig:114-119  create's response object`.
pub fn plan_create(made: handover::Made) -> Value {
    let mut o = Map::new();
    o.insert("object".into(), json!("imprint.handover"));
    o.insert("id".into(), json!(handover::hex(&made.id)));
    o.insert("token".into(), json!(handover::hex(&made.token)));
    o.insert(
        "expires_in_seconds".into(),
        json!(handover::LIFETIME_NS / 1_000_000_000),
    );
    Value::Object(o)
}

/// `DELETE /v1/imprint/handover`'s reply.
///
/// Upstream: `handover_routes.zig:91-93  delete's response object`.
pub fn plan_delete() -> Value {
    json!({"object": "imprint.handover.deleted"})
}

/// `POST /v1/imprint/export`'s reply: the id, the token count and the scope
/// identity as 16 lowercase hex digits.
///
/// Upstream: `handover_routes.zig:142-146  exportState's response object`.
pub fn plan_export(id: handover::Id, tokens: u64, identity: u64) -> Value {
    let mut o = Map::new();
    o.insert("object".into(), json!("imprint.export"));
    o.insert("id".into(), json!(handover::hex(&id)));
    o.insert("tokens".into(), json!(tokens));
    o.insert("identity".into(), json!(format!("{identity:016x}")));
    Value::Object(o)
}

/// `POST /v1/imprint/import`'s reply.
///
/// Upstream: `handover_routes.zig:175-178  importState's response object`.
pub fn plan_import(id: handover::Id, loaded_tokens: u64) -> Value {
    let mut o = Map::new();
    o.insert("object".into(), json!("imprint.import"));
    o.insert("id".into(), json!(handover::hex(&id)));
    o.insert("loaded_tokens".into(), json!(loaded_tokens));
    Value::Object(o)
}

/// Engine ask errors the route's `refuseErr` names.
///
/// Upstream: `handover_routes.zig:231-246  refuseErr's switch over errors`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngineError {
    HandoverNotFound,
    HandoverDenied,
    HandoverForeignBuild,
    HandoverCorrupt,
    HandoverPromptDiffers,
    HandoverNoState,
    HandoverNoRoom,
    HandoverScopes,
    HandoverUnsupported,
    HandoverNoDisk,
    Other(&'static str),
}

/// Map an engine error and its optional detail to the route's refusal.
/// A nonempty detail is appended as `": detail"` to the fixed message, as
/// upstream's `refuseErr` does.
///
/// Upstream: `handover_routes.zig:231  fn refuseErr`.
pub fn refuse_error(err: EngineError, detail: &str) -> Problem {
    let (status, code, message) = match err {
        EngineError::HandoverNotFound => (404, "handover_not_found", "no bundle for this handover here"),
        EngineError::HandoverDenied => (
            403,
            "handover_denied",
            "this handover's id and token reach no scope here",
        ),
        EngineError::HandoverForeignBuild => (
            409,
            "handover_foreign_build",
            "the bundle was made by another build or model",
        ),
        EngineError::HandoverCorrupt => (422, "handover_corrupt", "the bundle failed its check"),
        EngineError::HandoverPromptDiffers => (
            422,
            "handover_corrupt",
            "the bundle's state is not a prefix of this prompt",
        ),
        EngineError::HandoverNoState => (
            404,
            "handover_no_state",
            "this handover's scope holds no state for this prompt",
        ),
        EngineError::HandoverNoRoom | EngineError::HandoverScopes => (
            503,
            "handover_no_room",
            "no room for another handover scope or state",
        ),
        EngineError::HandoverUnsupported | EngineError::HandoverNoDisk => (
            501,
            "handover_unsupported",
            "this engine keeps no prompt states it can hand over",
        ),
        EngineError::Other(name) => (500, "handover_failed", name),
    };
    let message = if detail.is_empty() {
        message.to_string()
    } else {
        format!("{message}: {detail}")
    };
    Problem {
        status,
        code: code.to_string(),
        message,
    }
}

/// The error body for a request validation refusal whose details come from
/// `errors::Refused` (the route's `refuseCx`).
///
/// Upstream: `handover_routes.zig:254  fn refuseCx`.
pub fn refuse_body(refused: &Refused) -> Value {
    crate::errors::wrap_error(crate::errors::error_body(refused, "messages"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: the route table and delete path match upstream's literals.
    #[test]
    fn the_route_table_maps_the_three_post_paths() {
        assert_eq!(post_route("/v1/imprint/handover"), Some(Route::Create));
        assert_eq!(post_route("/v1/imprint/export"), Some(Route::ExportState));
        assert_eq!(post_route("/v1/imprint/import"), Some(Route::ImportState));
        assert_eq!(post_route("/v1/imprint/handover/"), None);
        assert_eq!(post_route("/v1/imprint/other"), None);
        assert_eq!(DELETE_PATH, "/v1/imprint/handover");
    }

    /// Port-added: parsePair checks the object, both required strings and
    /// the exact hex widths.
    #[test]
    fn parse_pair_validates_the_handover_object() {
        let id = "00112233445566778899aabbccddeeff";
        let token = "a".repeat(64);
        let good = json!({"id": id, "token": token});
        let pair = parse_pair(&good).unwrap();
        assert_eq!(handover::hex(&pair.id), id);
        assert_eq!(handover::hex(&pair.token), token);

        for (body, message) in [
            (json!(null), "handover must be an object with \"id\" and \"token\""),
            (json!({"token": token}), "handover.id is required"),
            (json!({"id": id}), "handover.token is required"),
            (
                json!({"id": 1, "token": token}),
                "handover.id and handover.token must be strings",
            ),
            (
                json!({"id": "xyz", "token": token}),
                "handover.id must be 32 hex digits",
            ),
            (
                json!({"id": id, "token": "abc"}),
                "handover.token must be 64 hex digits",
            ),
        ] {
            assert_eq!(parse_pair(&body).unwrap_err().message, message);
        }
    }

    /// Port-added: scopeOf is 0 when disabled, refuses an unknown pair with
    /// the registry's status/code, and reaches a made scope.
    #[test]
    fn scope_of_checks_the_registry_and_honors_the_flag() {
        let registry = Registry::default();
        let made = registry.make(0);
        let body = json!({
            "id": handover::hex(&made.id),
            "token": handover::hex(&made.token),
        });
        assert_eq!(scope_of(&registry, false, &json!("bad"), 1), Ok(0));
        assert_eq!(scope_of(&registry, true, &body, 1), Ok(made.scope));
        let denied = scope_of(&registry, true, &json!({"id": "bad"}), 1).unwrap_err();
        assert_eq!(denied.status, 400);
        assert_eq!(denied.code, "invalid_request_error");
        let mut wrong = made;
        wrong.token[0] ^= 1;
        let body = json!({
            "id": handover::hex(&made.id),
            "token": handover::hex(&wrong.token),
        });
        let refused = scope_of(&registry, true, &body, 1).unwrap_err();
        assert_eq!(refused.status, 403);
        assert_eq!(refused.code, "handover_denied");
        assert_eq!(
            refused.message,
            "this handover's id and token reach no scope here"
        );
    }

    /// Port-added: the planned responses and export/import times match the
    /// route's JSON fields.
    #[test]
    fn plans_carry_the_documented_fields_and_expiry() {
        let made = handover::Made {
            id: [0xab; 16],
            token: [0xcd; 32],
            scope: 7,
        };
        let created = plan_create(made);
        assert_eq!(created["object"], "imprint.handover");
        assert_eq!(created["id"], handover::hex(&[0xab; 16]));
        assert_eq!(created["token"], handover::hex(&[0xcd; 32]));
        assert_eq!(created["expires_in_seconds"], 86_400);
        assert_eq!(plan_delete(), json!({"object": "imprint.handover.deleted"}));
        let exported = plan_export([0x01; 16], 123, 0x1f);
        assert_eq!(exported["object"], "imprint.export");
        assert_eq!(exported["id"], handover::hex(&[0x01; 16]));
        assert_eq!(exported["tokens"], 123);
        assert_eq!(exported["identity"], "000000000000001f");
        let imported = plan_import([0x02; 16], 45);
        assert_eq!(imported["object"], "imprint.import");
        assert_eq!(imported["id"], handover::hex(&[0x02; 16]));
        assert_eq!(imported["loaded_tokens"], 45);
        let (now_ms, expires_ms) = export_times(1_000_000_000 * 5 + 999);
        assert_eq!(now_ms, 5000);
        assert_eq!(expires_ms, 5000 + 86_400_000);
    }

    /// Port-added: the engine error table and detail suffix.
    #[test]
    fn engine_errors_map_to_status_code_and_message() {
        let p = refuse_error(EngineError::HandoverForeignBuild, "");
        assert_eq!((p.status, p.code.as_str()), (409, "handover_foreign_build"));
        assert_eq!(p.message, "the bundle was made by another build or model");
        let p = refuse_error(EngineError::HandoverPromptDiffers, "chunk 3");
        assert_eq!((p.status, p.code.as_str()), (422, "handover_corrupt"));
        assert_eq!(
            p.message,
            "the bundle's state is not a prefix of this prompt: chunk 3"
        );
        let p = refuse_error(EngineError::HandoverNoRoom, "");
        assert_eq!((p.status, p.code.as_str()), (503, "handover_no_room"));
        let p = refuse_error(EngineError::HandoverScopes, "");
        assert_eq!((p.status, p.code.as_str()), (503, "handover_no_room"));
        let p = refuse_error(EngineError::HandoverNoDisk, "");
        assert_eq!((p.status, p.code.as_str()), (501, "handover_unsupported"));
        let p = refuse_error(EngineError::Other("Weird"), "");
        assert_eq!((p.status, p.code.as_str()), (500, "handover_failed"));
        assert_eq!(p.message, "Weird");
        assert_eq!(Problem::unsupported().status, 404);
        assert_eq!(Problem::unsupported().code, "handover_unsupported");
        let body = refuse_body(&Refused::request("x"));
        assert_eq!(body["error"]["type"], "invalid_request_error");
    }
}
