//! Opt-in key-file scopes: a restricted key reaches exact routes only; a key
//! without scopes keeps every route.
//!
//! Port of `zig/src/server/auth_scope.zig` (132 lines). The packed `u8`
//! scopes become a small copy struct; the route checks call the ported
//! `auth::route_path` and the five exact video shapes from `video_route.zig`.

use serde_json::Value;

/// Upstream: `auth_scope.zig:6  pub const Scopes`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Scopes {
    pub inference: bool,
    pub read: bool,
    pub admin: bool,
}

impl Scopes {
    /// Upstream: `auth_scope.zig:12  pub fn eql`.
    pub fn eql(self, other: Scopes) -> bool {
        self == other
    }
}

/// Every key without a scope list, from a flag, the environment or a plain
/// file line. Upstream: `auth_scope.zig:18  pub const full`.
pub const FULL: Scopes = Scopes {
    inference: false,
    read: false,
    admin: true,
};

/// Automatic learning takes an admin key's turns (no keys: every turn), any
/// key's only with TF_SLIDE_AUTO_ALL.
///
/// Upstream: `auth_scope.zig:21  pub fn learnsFrom`.
pub fn learns_from(scopes: Scopes) -> bool {
    scopes.admin
        || tensorfold_core::environment_read::read("TF_SLIDE_AUTO_ALL", false)
            .unwrap_or(false)
}

/// A parsed key-file label. Upstream: `auth_scope.zig:24  pub const Label`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Label<'a> {
    pub name: &'a str,
    pub scopes: Scopes,
}

/// The label syntax's refusals. Upstream: `auth_scope.zig:25  pub const ParseError`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParseError {
    InvalidLabel,
    InvalidScopes,
}

impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            ParseError::InvalidLabel => "InvalidLabel",
            ParseError::InvalidScopes => "InvalidScopes",
        })
    }
}

impl std::error::Error for ParseError {}

/// A file label: `name`, or `name[inference]`, `name[read]`,
/// `name[inference,read]`, `name[admin]`.
///
/// Upstream: `auth_scope.zig:28  pub fn parseLabel`.
pub fn parse_label(raw: &str) -> Result<Label<'_>, ParseError> {
    let Some(bracket) = raw.find('[') else {
        if !valid_label(raw) {
            return Err(ParseError::InvalidLabel);
        }
        return Ok(Label {
            name: raw,
            scopes: FULL,
        });
    };
    let name = &raw[..bracket];
    if !valid_label(name) {
        return Err(ParseError::InvalidLabel);
    }
    if raw.len() < bracket + 3 || !raw.ends_with(']') {
        return Err(ParseError::InvalidScopes);
    }
    let mut scopes = Scopes::default();
    for member in raw[bracket + 1..raw.len() - 1].split(',') {
        let text = member.trim_matches([' ', '\t']);
        let bit = if text == "inference" {
            Scopes {
                inference: true,
                ..Scopes::default()
            }
        } else if text == "read" {
            Scopes {
                read: true,
                ..Scopes::default()
            }
        } else if text == "admin" {
            FULL
        } else {
            return Err(ParseError::InvalidScopes);
        };
        let before = scopes;
        if (before.admin && bit.admin)
            || (before.inference && bit.inference)
            || (before.read && bit.read)
        {
            return Err(ParseError::InvalidScopes);
        }
        scopes = Scopes {
            inference: before.inference || bit.inference,
            read: before.read || bit.read,
            admin: before.admin || bit.admin,
        };
    }
    if scopes.admin && (scopes.inference || scopes.read) {
        return Err(ParseError::InvalidScopes);
    }
    Ok(Label { name, scopes })
}

/// 1 to 64 letters, digits, dots, underscores or hyphens.
/// Upstream: `auth_scope.zig:58  fn validLabel`.
fn valid_label(label: &str) -> bool {
    (1..=64).contains(&label.len())
        && label
            .bytes()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, b'_' | b'.' | b'-'))
}

const LISTING: &[&str] = &[
    "/models",
    "/v1/models",
    "/v1/voices",
    "/api/tags",
    "/api/ps",
    "/api/version",
];
const READING: &[&str] = &[
    "/memory",
    "/v1/memory",
    "/metrics",
    "/v1/metrics",
    "/v1/load",
    "/stats",
    "/dashboard",
    "/myelin",
    "/v1/myelin/status",
    "/v1/myelin/events",
    "/v1/myelin/source",
    "/v1/myelin/receipts",
    "/v1/myelin/graph",
    "/v1/myelin/export-pckg",
    "/v1/benchmark/manifest",
    "/api/show",
    "/v1/execution/witness",
];
const INFERRING: &[&str] = &[
    "/chat/completions",
    "/v1/chat/completions",
    "/completions",
    "/v1/completions",
    "/messages",
    "/v1/messages",
    "/messages/count_tokens",
    "/v1/messages/count_tokens",
    "/responses",
    "/v1/responses",
    "/tokenize",
    "/v1/tokenize",
    "/detokenize",
    "/v1/detokenize",
    "/v1/audio/speech",
    "/v1/embeddings",
    "/v1/images/generations",
    "/decisions",
    "/v1/decisions",
    "/systemone",
    "/v1/systemone",
    "/rerank",
    "/v1/rerank",
    "/ocr",
    "/v1/ocr",
    "/v2/rerank",
    "/score",
    "/v1/score",
    "/api/chat",
    "/api/generate",
    "/api/embed",
    "/api/embeddings",
    "/api/show",
    "/apply-template",
    "/v1/apply-template",
];

/// A gated request a key may make: the route as the dispatcher reads it,
/// matched exactly, never by suffix.
///
/// Upstream: `auth_scope.zig:79  pub fn allows`.
pub fn allows(scopes: Scopes, method: &str, raw_path: &str) -> bool {
    if scopes.admin {
        return true;
    }
    let route = crate::auth::route_path(raw_path);
    if method == "GET" {
        if (scopes.inference || scopes.read)
            && (one_of(route, LISTING) || model_id(route).is_some())
        {
            return true;
        }
        if scopes.inference && video_allowed(method, raw_path) {
            return true;
        }
        return scopes.read && one_of(route, READING);
    }
    if method == "DELETE" {
        return scopes.inference && video_allowed(method, raw_path);
    }
    if method == "POST" {
        return scopes.inference
            && (one_of(route, INFERRING) || video_allowed(method, raw_path));
    }
    scopes.inference && method == "PUT" && put_route(route)
}

/// The id in GET /v1/models/{id} or /models/{id}, still escaped; a path
/// ending in /models stays the listing's alias.
///
/// Upstream: `auth_scope.zig:93  pub fn modelId`.
pub fn model_id(route: &str) -> Option<&str> {
    if route.ends_with("/models") {
        return None;
    }
    for head in ["/v1/models/", "/models/"] {
        if route.len() > head.len() {
            if let Some(rest) = route.strip_prefix(head) {
                return Some(rest);
            }
        }
    }
    None
}

/// A key that may open a Responses WebSocket: admin, or inference (each
/// create is checked again over the socket).
///
/// Upstream: `auth_scope.zig:102  pub fn allowsUpgrade`.
pub fn allows_upgrade(scopes: Scopes) -> bool {
    scopes.admin || scopes.inference
}

/// The routes a PUT reaches as it would by POST: SGLang's rerank route takes
/// both. Upstream: `auth_scope.zig:107  pub fn putRoute`.
pub fn put_route(route: &str) -> bool {
    route == "/v1/rerank" || route == "/rerank"
}

fn one_of(route: &str, names: &[&str]) -> bool {
    names.contains(&route)
}

/// The exact five /v1/videos method/path shapes from `video_route.zig:57
/// pub fn allowed`.
fn video_allowed(method: &str, path: &str) -> bool {
    let raw = path.split('?').next().unwrap_or(path);
    let node = video_node(raw);
    if method == "POST" {
        return raw == "/v1/videos"
            || matches!(node, Some((_, VideoKind::Cancel)));
    }
    if method == "GET" {
        return matches!(
            node,
            Some((_, VideoKind::Status | VideoKind::Content))
        );
    }
    if method == "DELETE" {
        return matches!(node, Some((_, VideoKind::Status)));
    }
    false
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum VideoKind {
    Status,
    Content,
    Cancel,
}

/// `video_route.zig:24  fn node` with `video_jobs_types.zig:88  pub fn validId`.
fn video_node(path: &str) -> Option<(&str, VideoKind)> {
    const PREFIX: &str = "/v1/videos/";
    let rest = path.strip_prefix(PREFIX)?;
    if rest.is_empty() {
        return None;
    }
    let (id, tail) = match rest.find('/') {
        Some(at) => (&rest[..at], Some(&rest[at + 1..])),
        None => (rest, None),
    };
    if !valid_video_id(id) {
        return None;
    }
    let Some(tail) = tail else {
        return Some((id, VideoKind::Status));
    };
    if tail.is_empty() {
        return None;
    }
    match tail {
        "content" => Some((id, VideoKind::Content)),
        "cancel" => Some((id, VideoKind::Cancel)),
        _ => None,
    }
}

fn valid_video_id(id: &str) -> bool {
    id.len() == "video_".len() + 32
        && id.starts_with("video_")
        && id["video_".len()..]
            .bytes()
            .all(|ch| ch.is_ascii_digit() || (b'a'..=b'f').contains(&ch))
}

/// Why a request needs a stateless or unwitnessed reply.
///
/// Upstream: `auth_scope.zig:116  pub const Denial`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Denial {
    Route,
    ResponseHistory,
    ResponseStorage,
    ExecutionWitness,
    ConfidentialHistory,
    ConfidentialStorage,
}

/// The stored Responses are the server's, so a restricted key's request, and
/// any under --confidential, is stateless.
///
/// Upstream: `auth_scope.zig:119  pub fn responseDenial`.
pub fn response_denial(scopes: Scopes, confidential: bool, body: &Value) -> Option<Denial> {
    if (scopes.admin && !confidential) || !body.is_object() {
        return None;
    }
    if let Some(parent) = body.get("previous_response_id") {
        if *parent != Value::Null {
            return Some(if confidential {
                Denial::ConfidentialHistory
            } else {
                Denial::ResponseHistory
            });
        }
    }
    let Some(store) = body.get("store") else {
        return Some(if confidential {
            Denial::ConfidentialStorage
        } else {
            Denial::ResponseStorage
        });
    };
    if !store.is_boolean() || store.as_bool() == Some(true) {
        return Some(if confidential {
            Denial::ConfidentialStorage
        } else {
            Denial::ResponseStorage
        });
    }
    None
}

/// Why this key may not store or continue a Responses conversation
/// (upstream `auth_scope_reply.zig:19 text`): the message, param and code
/// in OpenAI's error shape.
pub fn denial_body(reason: Denial) -> Value {
    let (message, param, code) = match reason {
        Denial::Route => (
            "This API key does not permit this operation",
            None,
            "insufficient_scope",
        ),
        Denial::ResponseHistory => (
            "This API key cannot read stored responses: send the whole conversation without previous_response_id",
            Some("previous_response_id"),
            "insufficient_scope",
        ),
        Denial::ResponseStorage => (
            "This API key cannot store responses: send \"store\": false",
            Some("store"),
            "insufficient_scope",
        ),
        Denial::ExecutionWitness => (
            "This API key cannot read the execution witness: send the request without execution_witness",
            Some("execution_witness"),
            "insufficient_scope",
        ),
        Denial::ConfidentialHistory => (
            "This server is --confidential and keeps no responses: send the whole conversation without previous_response_id",
            Some("previous_response_id"),
            "confidential",
        ),
        Denial::ConfidentialStorage => (
            "This server is --confidential and keeps no responses: send \"store\": false",
            Some("store"),
            "confidential",
        ),
    };
    serde_json::json!({
        "error": {
            "message": message,
            "type": "permission_error",
            "param": param,
            "code": code,
        }
    })
}

/// The witness is read-scoped, so a reply binds it only for a key that may
/// read it: admin, or one with read.
///
/// Upstream: `auth_scope.zig:128  pub fn witnessDenial`.
pub fn witness_denial(scopes: Scopes, body: &Value) -> Option<Denial> {
    if scopes.admin || scopes.read || !body.is_object() {
        return None;
    }
    let asked = body.get("execution_witness")?;
    if asked.as_bool() == Some(true) {
        Some(Denial::ExecutionWitness)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Mirrors `auth_scope_test.zig:42`.
    #[test]
    fn plain_labels_keep_every_route_and_bracketed_sets_are_strict() {
        let cases: [(&str, &str, Scopes); 6] = [
            ("ops", "ops", FULL),
            ("a_b.c-9[admin]", "a_b.c-9", FULL),
            (
                "app[inference]",
                "app",
                Scopes {
                    inference: true,
                    ..Scopes::default()
                },
            ),
            (
                "monitor[read]",
                "monitor",
                Scopes {
                    read: true,
                    ..Scopes::default()
                },
            ),
            (
                "app[inference, read]",
                "app",
                Scopes {
                    inference: true,
                    read: true,
                    admin: false,
                },
            ),
            (
                "app[read,inference]",
                "app",
                Scopes {
                    inference: true,
                    read: true,
                    admin: false,
                },
            ),
        ];
        for (text, label, expected) in cases {
            let parsed = parse_label(text).expect("valid label");
            assert_eq!(parsed.name, label);
            assert!(parsed.scopes.eql(expected));
        }
        for bad in [
            "x[]",
            "x[read,]",
            "x[,read]",
            "x[read,read]",
            "x[Read]",
            "x[all]",
            "x[infer]",
            "x[read",
            "x[read][admin]",
            "x[[read]]",
            "x[admin,read]",
            "x[read]extra",
        ] {
            assert_eq!(parse_label(bad), Err(ParseError::InvalidScopes));
        }
        let oversized = "a".repeat(65);
        for bad in [
            "",
            "[read]",
            "bad label[read]",
            "bad]",
            oversized.as_str(),
        ] {
            assert_eq!(parse_label(bad), Err(ParseError::InvalidLabel));
        }
    }

    const INFERENCE_ROUTES: &[&str] = &[
        "/v1/completions",
        "/completions",
        "/v1/chat/completions",
        "/chat/completions",
        "/v1/responses",
        "/responses",
        "/v1/messages",
        "/messages",
        "/messages/count_tokens",
        "/v1/messages/count_tokens",
        "/v1/tokenize",
        "/tokenize",
        "/v1/detokenize",
        "/detokenize",
        "/v1/audio/speech",
        "/v1/embeddings",
        "/decisions",
        "/v1/decisions",
        "/systemone",
        "/v1/systemone",
        "/apply-template",
        "/v1/apply-template",
        "/rerank",
        "/v1/rerank",
        "/v2/rerank",
        "/score",
        "/v1/score",
    ];
    const READ_ROUTES: &[&str] = &[
        "/metrics",
        "/v1/metrics",
        "/v1/load",
        "/memory",
        "/v1/memory",
        "/stats",
        "/dashboard",
        "/v1/benchmark/manifest",
    ];
    const PRIVATE_ROUTES: &[&str] = &[
        "/v1/slide/learn",
        "/v1/slide/graph",
        "/v1/slide/fact/1",
        "/v1/recall",
        "/v1/imprint",
        "/v1/imprint/load",
        "/v1/imprint/resume",
        "/v1/responses/id",
        "/responses/id",
        "/x/models",
        "/x/completions",
        "/x/chat/completions",
        "/x/systemone",
        "/v1/completions/more",
        "/v1/../imprint/load",
        "/v1/%63ompletions",
        "/V1/COMPLETIONS",
        "/v1/completions#x",
        "http://h/v1/models",
        "/future/private",
        "/slide/unknown.js",
        "/v1/completions/..",
        "/./v1/completions",
        "/v2/score",
        "/v1/v2/rerank",
    ];

    /// Mirrors `auth_scope_test.zig:87`.
    #[test]
    fn route_grants_are_exact_and_every_other_method_or_resource_is_refused() {
        let infer = Scopes {
            inference: true,
            ..Scopes::default()
        };
        let read = Scopes {
            read: true,
            ..Scopes::default()
        };
        let both = Scopes {
            inference: true,
            read: true,
            admin: false,
        };
        for path in INFERENCE_ROUTES {
            assert!(allows(infer, "POST", path) && allows(both, "POST", path));
            assert!(!allows(read, "POST", path) && !allows(infer, "GET", path));
            for tail in ["/", "///", "?x=1", "/?stream=true"] {
                let variant = format!("{path}{tail}");
                assert!(allows(infer, "POST", &variant));
            }
        }
        for path in READ_ROUTES {
            assert!(allows(read, "GET", path) && allows(both, "GET", path));
            assert!(!allows(infer, "GET", path) && !allows(read, "POST", path));
        }
        for path in ["/models", "/v1/models", "/v1/voices"] {
            assert!(allows(read, "GET", path) && allows(infer, "GET", path));
            assert!(!allows(both, "POST", path));
        }
        for path in PRIVATE_ROUTES {
            for method in ["GET", "POST", "DELETE", "PUT", "PATCH", "HEAD", "OPTIONS"] {
                assert!(!allows(both, method, path));
                assert!(allows(FULL, method, path));
            }
        }
        for method in [
            "DELETE", "PUT", "PATCH", "HEAD", "post", "OPTIONS", "CONNECT", "",
        ] {
            assert!(!allows(both, method, "/v1/completions"));
            assert!(!allows(both, method, "/v1/models"));
        }
        assert!(!allows(Scopes::default(), "GET", "/v1/models"));
        // Video routes are granted by their exact five shapes only.
        let video = format!("/v1/videos/video_{}", "0123456789abcdef0123456789abcdef");
        assert!(allows(infer, "POST", "/v1/videos"));
        assert!(allows(infer, "GET", &video));
        assert!(allows(infer, "GET", &format!("{video}/content")));
        assert!(allows(infer, "POST", &format!("{video}/cancel")));
        assert!(allows(infer, "DELETE", &video));
        assert!(!allows(read, "GET", &video));
        assert!(!allows(infer, "GET", "/v1/videos"));
    }

    /// Mirrors `auth_scope_test.zig:127`.
    #[test]
    fn one_models_entry_is_granted_with_the_listing_by_get_only_and_a_models_suffix_stays_refused() {
        let infer = Scopes {
            inference: true,
            ..Scopes::default()
        };
        let read = Scopes {
            read: true,
            ..Scopes::default()
        };
        let both = Scopes {
            inference: true,
            read: true,
            admin: false,
        };
        for path in [
            "/v1/models/m",
            "/models/m",
            "/v1/models/org/m",
            "/v1/models/org%2Fm",
            "/models/m/?x=1",
        ] {
            assert!(allows(read, "GET", path) && allows(infer, "GET", path));
            for method in ["POST", "DELETE", "PUT", "HEAD", "OPTIONS"] {
                assert!(!allows(both, method, path));
            }
            assert!(!allows(Scopes::default(), "GET", path));
        }
        for path in [
            "/v1/models/m/models",
            "/models/models",
            "/x/models/m",
            "/v2/models/m",
        ] {
            assert!(!allows(both, "GET", path));
        }
        assert_eq!(model_id("/v1/models/org/m"), Some("org/m"));
        assert_eq!(model_id("/models/org%2Fm"), Some("org%2Fm"));
        for route in [
            "/v1/models",
            "/models",
            "/v1/models/",
            "/v1/models/m/models",
            "/v1/modelsx",
        ] {
            assert!(model_id(route).is_none());
        }
    }

    /// Mirrors `auth_scope_test.zig:143`.
    #[test]
    fn restricted_responses_requests_must_be_stateless_and_full_keys_keep_storage() {
        let infer = Scopes {
            inference: true,
            ..Scopes::default()
        };
        assert_eq!(
            response_denial(infer, false, &json!({"input":"x","store":false})),
            None
        );
        assert_eq!(
            response_denial(
                infer,
                false,
                &json!({"input":"x","store":false,"previous_response_id":null})
            ),
            None
        );
        assert_eq!(response_denial(infer, false, &json!([1])), None);
        for body in [
            json!({"input":"x"}),
            json!({"store":true}),
            json!({"store":null}),
            json!({"store":0}),
            json!({"store":"false"}),
        ] {
            assert_eq!(
                response_denial(infer, false, &body),
                Some(Denial::ResponseStorage)
            );
        }
        let both = Scopes {
            inference: true,
            read: true,
            admin: false,
        };
        for body in [
            json!({"store":false,"previous_response_id":"resp_1"}),
            json!({"previous_response_id":1}),
        ] {
            assert_eq!(
                response_denial(both, false, &body),
                Some(Denial::ResponseHistory)
            );
        }
        for body in [json!({"input":"x"}), json!({"previous_response_id":"resp_1"})] {
            assert_eq!(response_denial(FULL, false, &body), None);
        }
    }

    /// Mirrors `auth_scope_test.zig:152`.
    #[test]
    fn under_confidential_every_key_full_ones_too_sends_store_false_and_no_parent() {
        for s in [
            FULL,
            Scopes {
                inference: true,
                ..Scopes::default()
            },
        ] {
            assert_eq!(
                response_denial(s, true, &json!({"input":"x","store":false})),
                None
            );
            for body in [
                json!({"input":"x"}),
                json!({"store":true}),
                json!({"store":null}),
            ] {
                assert_eq!(
                    response_denial(s, true, &body),
                    Some(Denial::ConfidentialStorage)
                );
            }
            assert_eq!(
                response_denial(
                    s,
                    true,
                    &json!({"store":false,"previous_response_id":"resp_1"})
                ),
                Some(Denial::ConfidentialHistory)
            );
        }
    }

    /// Mirrors `auth_scope_test.zig:162`.
    #[test]
    fn a_replys_execution_witness_needs_read_beside_inference_and_admin_and_full_keys_keep_it() {
        let asked = json!({"prompt":"x","execution_witness":true});
        let infer = Scopes {
            inference: true,
            ..Scopes::default()
        };
        assert_eq!(
            witness_denial(infer, &asked),
            Some(Denial::ExecutionWitness)
        );
        for s in [
            Scopes {
                inference: true,
                read: true,
                admin: false,
            },
            FULL,
        ] {
            assert_eq!(witness_denial(s, &asked), None);
        }
        for body in [
            json!({"prompt":"x"}),
            json!({"execution_witness":false}),
            json!({"execution_witness":1}),
            json!([1]),
        ] {
            assert_eq!(witness_denial(infer, &body), None);
        }
    }

    /// Mirrors `auth_scope_test.zig:238`.
    #[test]
    fn post_api_embeddings_requires_inference_scope_and_refuses_read_only_keys() {
        let infer = Scopes {
            inference: true,
            ..Scopes::default()
        };
        let read = Scopes {
            read: true,
            ..Scopes::default()
        };
        assert!(allows(infer, "POST", "/api/embeddings"));
        assert!(!allows(read, "POST", "/api/embeddings"));
        assert!(allows(FULL, "POST", "/api/embeddings"));
        assert!(allows_upgrade(infer));
        assert!(allows_upgrade(FULL));
        assert!(!allows_upgrade(read));
        assert!(put_route("/v1/rerank") && put_route("/rerank"));
    }
}
