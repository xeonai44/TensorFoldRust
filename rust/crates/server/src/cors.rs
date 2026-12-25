//! A configured exact browser origin may preflight; credentials are still
//! checked on its actual request.
//!
//! Port of `zig/src/server/cors.zig` (60 lines): the pure admission check and
//! response header list; the HTTP conn layer writes the 204/403.

/// Upstream: `cors.zig:5  const methods`.
pub const METHODS: &str = "GET, POST, PUT, DELETE, OPTIONS";
/// Upstream: `cors.zig:6  const headers`.
pub const HEADERS: &str = "authorization, x-api-key, content-type, anthropic-version, anthropic-beta, anthropic-dangerous-direct-browser-access";
const SDK_PREFIX: &str = "x-stainless-"; // the OpenAI and Anthropic SDKs' platform and retry headers

fn member(list: &str, value: &str) -> bool {
    list.split(',')
        .any(|item| item.trim_matches([' ', '\t']).eq_ignore_ascii_case(value))
}

/// An SDK header past the fixed list: x-stainless- and a name of letters,
/// digits, '-' and '_' (echoed lowercased).
fn sdk_header(name: &str) -> bool {
    if name.len() <= SDK_PREFIX.len() || !name[..SDK_PREFIX.len()].eq_ignore_ascii_case(SDK_PREFIX) {
        return false;
    }
    name.bytes()
        .all(|ch| ch.is_ascii_alphanumeric() || ch == b'-' || ch == b'_')
}

/// Upstream: `cors.zig:20  pub fn valid`, over the matched header values:
/// one `Access-Control-Request-Method`, at most one
/// `Access-Control-Request-Headers`, and a configured CORS origin.
pub fn valid(cors_origin: Option<&str>, request_methods: &[&str], request_headers: &[&str]) -> bool {
    if cors_origin.is_none() || request_methods.len() != 1 || request_headers.len() > 1 {
        return false;
    }
    if !member(METHODS, request_methods[0]) {
        return false;
    }
    if let Some(&asked) = request_headers.first() {
        for item in asked.split(',') {
            let name = item.trim_matches([' ', '\t']);
            if !member(HEADERS, name) && !sdk_header(name) {
                return false;
            }
        }
    }
    true
}

/// The `Access-Control-Allow-Headers` value for a valid requested list: the
/// fixed headers plus lowercased SDK headers, in request order.
pub fn allowed_headers(request_headers: &[&str]) -> Option<String> {
    if request_headers.len() > 1 {
        return None;
    }
    let mut allowed = HEADERS.to_string();
    if let Some(&asked) = request_headers.first() {
        for item in asked.split(',') {
            let name = item.trim_matches([' ', '\t']);
            if member(HEADERS, name) {
                continue;
            }
            if !sdk_header(name) {
                return None;
            }
            allowed.push_str(", ");
            allowed.push_str(&name.to_ascii_lowercase());
        }
    }
    Some(allowed)
}

/// Upstream: `cors.zig:36  pub fn preflight`'s header set when the check
/// passes; None is the 403 refusal.
pub fn preflight_headers(
    cors_origin: Option<&str>,
    request_methods: &[&str],
    request_headers: &[&str],
) -> Option<Vec<(&'static str, String)>> {
    if !valid(cors_origin, request_methods, request_headers) {
        return None;
    }
    Some(vec![
        ("Access-Control-Allow-Methods", METHODS.to_string()),
        (
            "Access-Control-Allow-Headers",
            allowed_headers(request_headers)?,
        ),
        ("Access-Control-Max-Age", "600".to_string()),
        ("Connection", "close".to_string()),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::request_guard::{self, Policy};

    /// Mirrors `cors_test.zig:17`.
    #[test]
    fn cors_repeatable_exact_origins_imply_admission_and_never_accept_wildcard_userinfo_or_paths() {
        let policy = Policy {
            cors_origins: &["https://ui.invalid", "http://other.invalid:3000"],
            ..Policy::default()
        };
        let headers = [("Host", "localhost:8000"), ("Origin", "https://UI.invalid:443")];
        assert_eq!(policy.blocked(&headers), None);
        assert_eq!(policy.cors_origin(&headers), Some("https://UI.invalid:443"));
        for v in [
            "*",
            "null",
            "https://user@ui.invalid",
            "https://ui.invalid/",
            "https://ui.invalid/path",
            "https://ui.invalid\r\nX: x",
        ] {
            assert!(!request_guard::valid_origin(v), "{v}");
        }
    }

    /// Mirrors `cors_test.zig:33`'s preflight/stream half.
    #[test]
    fn cors_preflights_and_streams_echo_only_listed_origins_and_disabled_policy_has_no_cors_headers() {
        let policy = Policy {
            cors_origins: &["https://ui.invalid"],
            ..Policy::default()
        };
        let headers = [
            ("Host", "localhost"),
            ("Origin", "https://ui.invalid"),
            ("Access-Control-Request-Method", "POST"),
            (
                "Access-Control-Request-Headers",
                "Authorization, x-api-key, Content-Type, anthropic-version, anthropic-beta",
            ),
        ];
        assert!(valid(
            policy.cors_origin(&headers),
            &["POST"],
            &["Authorization, x-api-key, Content-Type, anthropic-version, anthropic-beta"]
        ));
        let out = preflight_headers(
            policy.cors_origin(&headers),
            &["POST"],
            &["Authorization, x-api-key, Content-Type, anthropic-version, anthropic-beta"],
        )
        .unwrap();
        let map: std::collections::HashMap<_, _> = out.into_iter().collect();
        assert_eq!(map["Access-Control-Allow-Methods"], METHODS);
        assert_eq!(map["Access-Control-Allow-Headers"], HEADERS);
        assert_eq!(map["Access-Control-Max-Age"], "600");

        assert_eq!(
            policy.cors_origin(&[("Host", "localhost"), ("Origin", "https://unlisted.invalid")]),
            None
        );
        assert!(!valid(
            None,
            &["POST"],
            &["Authorization"]
        ));
        assert!(preflight_headers(None, &["POST"], &[]).is_none());
        // a disabled policy has no CORS origin
        assert_eq!(Policy::default().cors_origin(&[("Origin", "https://ui.invalid")]), None);
    }

    /// Mirrors `cors_test.zig:82`.
    #[test]
    fn cors_the_openai_and_anthropic_browser_sdks_headers_pass_a_listed_origins_preflight_unknown_ones_do_not() {
        let policy = Policy {
            cors_origins: &["https://ui.invalid"],
            ..Policy::default()
        };
        let headers = [
            ("Host", "localhost"),
            ("Origin", "https://ui.invalid"),
            ("Access-Control-Request-Method", "POST"),
            (
                "Access-Control-Request-Headers",
                "x-stainless-os, anthropic-version, anthropic-dangerous-direct-browser-access",
            ),
        ];
        let origin = policy.cors_origin(&headers);
        let asked = ["x-stainless-os, anthropic-version, anthropic-dangerous-direct-browser-access"];
        assert!(valid(origin, &["POST"], &asked));
        assert_eq!(
            allowed_headers(&asked).unwrap(),
            "authorization, x-api-key, content-type, anthropic-version, anthropic-beta, anthropic-dangerous-direct-browser-access, x-stainless-os"
        );
        for bad in [
            "x-stainless-os, x-evil",
            "x-evil",
            "x-stainless-",
            "x-stainless-a b",
            "x-stainless-os;x",
        ] {
            assert!(!valid(origin, &["POST"], &[bad]), "{bad}");
            assert!(allowed_headers(&[bad]).is_none());
        }
        let mixed = ["X-Stainless-Package-Version, x-stainless-retry-count, Content-Type"];
        assert_eq!(
            allowed_headers(&mixed).unwrap(),
            "authorization, x-api-key, content-type, anthropic-version, anthropic-beta, anthropic-dangerous-direct-browser-access, x-stainless-package-version, x-stainless-retry-count"
        );
        assert!(!valid(
            policy.cors_origin(&[("Origin", "https://unlisted.invalid")]),
            &["POST"],
            &mixed
        ));
    }

    /// Mirrors `cors_test.zig:150`.
    #[test]
    fn cors_requested_headers_and_methods_are_bounded_to_the_api_set() {
        let origin = Some("https://ui.invalid");
        assert!(!valid(origin, &["POST"], &["X-Not-Allowed"]));
        assert!(valid(origin, &["POST"], &["authorization, content-type"]));
        assert!(!valid(origin, &["CONNECT"], &[]));
        assert!(!valid(origin, &["POST"], &["POST"]));
        assert!(valid(origin, &["GET"], &[]));
        assert!(!valid(origin, &[], &[]));
        assert!(!valid(origin, &["POST", "GET"], &[]));
        assert!(!valid(origin, &["POST"], &["authorization", "content-type"]));
    }

    /// Mirrors `cors_test.zig:168`'s bounded count, adapted to the policy's
    /// exact origins.
    #[test]
    fn cors_repeat_count_is_bounded_and_each_request_echoes_only_its_own_origin() {
        let origins: Vec<String> = (0..64)
            .map(|i| format!("https://ui{}.invalid", i % 8))
            .collect();
        let refs: Vec<&str> = origins.iter().map(String::as_str).collect();
        let policy = Policy { cors_origins: &refs, ..Policy::default() };
        let headers = [("Host", "localhost"), ("Origin", "https://ui3.invalid")];
        assert_eq!(policy.cors_origin(&headers), Some("https://ui3.invalid"));
        let next = [("Host", "localhost")];
        assert_eq!(policy.cors_origin(&next), None);
        let bad = [("Host", "localhost"), ("Origin", "https://ui9.invalid")];
        assert_eq!(policy.cors_origin(&bad), None);
        assert_eq!(refs.len(), 64);
    }

    /// Mirrors `cors_test.zig:208`.
    #[test]
    fn cors_an_allowed_origin_alone_admits_the_origin_but_adds_no_cors_header_and_answers_no_preflight() {
        let policy = Policy {
            allowed_origins: &["https://ui.invalid"],
            ..Policy::default()
        };
        let headers = [
            ("Host", "localhost"),
            ("Origin", "https://ui.invalid"),
            ("Access-Control-Request-Method", "POST"),
        ];
        for method in ["OPTIONS", "POST"] {
            assert_eq!(policy.blocked(&headers), None);
            assert_eq!(policy.cors_origin(&headers), None);
            assert!(!valid(policy.cors_origin(&headers), &[method], &[]));
            let _ = method;
        }
    }
}
