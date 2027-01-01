//! Without API keys, routes that delete or rewrite stored state answer only a
//! direct loopback caller, like the flush.
//!
//! Port of `zig/src/server/keyless_local.zig` (40 lines): the route table
//! (`deleting`), the keyless loopback/relayed-header rule (`allows`) and the
//! 403 body (`refusal`). The axum wiring lives in `routes.rs`'s key gate;
//! an in-process tower probe without `ConnectInfo` is allowed as upstream's
//! test harness always supplies a peer.

use serde_json::{json, Value};
use std::net::IpAddr;

/// What a DELETE at `route` would wipe, in the refusal's words; None for a
/// route this rule leaves alone (upstream `keyless_local.zig:11 deleting`).
pub fn deleting(route: &str, voice_manage: bool) -> Option<&'static str> {
    if route == "/v1/imprint" {
        return Some("forget this model's saved conversations");
    }
    if route == "/v1/slide/graph" {
        return Some("clear the learned facts");
    }
    if route == "/v1/slide/facts" {
        return Some("forget learned facts");
    }
    if route.starts_with("/v1/slide/fact/") {
        return Some("forget a learned fact");
    }
    if route == crate::recall_routes::PATH {
        return Some("empty the recall record");
    }
    if voice_manage && route.starts_with("/v1/voices/") {
        return Some("delete a voice");
    }
    None
}

/// Keyed servers keep their scope rules; a keyless one takes these routes
/// from a loopback peer no proxy relayed (upstream `keyless_local.zig:23 allows`).
pub fn allows(keyed: bool, peer: Option<IpAddr>, headers: &axum::http::HeaderMap) -> bool {
    keyed || crate::cancel_ids::allowed(false, false, false, peer, headers)
}

/// The 403 by name (upstream `keyless_local.zig:29 refuse`, JSON half).
pub fn refusal(what: &str) -> Value {
    json!({
        "error": {
            "message": format!("without API keys, only a direct loopback caller may {what}"),
            "type": "permission_error",
            "code": "loopback_only",
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderMap;
    use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};

    /// Mirrors the route list in `keyless_destructive_test.zig:29`: every
    /// destructive route names its wipe; other routes and unmanaged voices
    /// are left alone.
    #[test]
    fn destructive_routes_name_their_wipe_and_others_are_left_alone() {
        let cases = [
            ("/v1/imprint", "forget this model's saved conversations"),
            ("/v1/slide/graph", "clear the learned facts"),
            ("/v1/slide/facts", "forget learned facts"),
            ("/v1/slide/fact/3", "forget a learned fact"),
            ("/v1/recall", "empty the recall record"),
            ("/v1/voices/nobody", "delete a voice"),
        ];
        for (route, what) in cases {
            assert_eq!(deleting(route, true), Some(what), "{route}");
        }
        assert_eq!(deleting("/v1/voices/nobody", false), None);
        for route in [
            "/v1/responses/resp_none",
            "/v1/prompt_cache/flush",
            "/v1/models",
            "/",
        ] {
            assert_eq!(deleting(route, true), None, "{route}");
        }
    }

    /// Mirrors `keyless_destructive_test.zig:53`: a keyless server refuses
    /// remote and relayed peers, a direct loopback caller passes; keyed
    /// servers leave the routes to their scope rules.
    #[test]
    fn keyless_allows_only_direct_loopback_and_keyed_keeps_scope_rules() {
        let h = HeaderMap::new();
        let local = Some(IpAddr::V4(Ipv4Addr::LOCALHOST));
        let local6 = Some(IpAddr::V6(Ipv6Addr::LOCALHOST));
        assert!(allows(false, local, &h));
        assert!(allows(false, local6, &h));
        assert!(!allows(false, Some(IpAddr::V4(Ipv4Addr::new(10, 1, 2, 3))), &h));
        assert!(!allows(false, Some(IpAddr::V6("2001:db8::1".parse().unwrap())), &h));
        assert!(!allows(false, None, &h));
        let mut relayed = HeaderMap::new();
        relayed.insert("x-forwarded-for", "10.9.9.9".parse().unwrap());
        assert!(!allows(false, local, &relayed));
        // a keyed server is allowed here and checked by auth_scope instead
        assert!(allows(true, Some(IpAddr::V4(Ipv4Addr::new(10, 1, 2, 3))), &h));
        assert!(allows(true, None, &relayed));
    }

    /// The refusal carries the loopback_only code and names the wipe.
    #[test]
    fn loopback_refusal_names_the_action() {
        let body = refusal("clear the learned facts");
        assert_eq!(body["error"]["type"], "permission_error");
        assert_eq!(body["error"]["code"], "loopback_only");
        assert_eq!(
            body["error"]["message"],
            "without API keys, only a direct loopback caller may clear the learned facts"
        );
    }
}
