//! POST /v1/requests/{id}/cancel: a running or queued request cancelled by
//! the id its client got.
//!
//! Port of `zig/src/server/cancel_ids.zig` (150 lines): the process's
//! client-request registry by public id, its path matcher, reply body and
//! proxy/relayed-header refusal. The axum port has no connection peer in its
//! handlers, so the loopback-address check for a keyless server is replaced
//! by the relayed-header check alone (documented gap).

use axum::http::HeaderMap;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::net::IpAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, Mutex};

/// A client request's ask: set by the route, read by each of its generation
/// loops (upstream `cancel_ids.zig:9 Entry`).
#[derive(Default)]
pub struct Entry {
    pub asked: AtomicBool,
    pub owner: Option<[u8; 32]>,
}

impl Entry {
    pub fn new(owner: Option<[u8; 32]>) -> Arc<Entry> {
        Arc::new(Entry {
            asked: AtomicBool::new(false),
            owner,
        })
    }

    /// Whether the route was asked to stop this request.
    pub fn is_asked(&self) -> bool {
        self.asked.load(Ordering::Acquire)
    }

    /// Ask the request to stop.
    pub fn ask(&self) {
        self.asked.store(true, Ordering::Release);
    }
}

/// The process's client requests by public id (ids are random).
/// Upstream: `cancel_ids.zig:15 registry`.
pub struct Registry {
    map: Mutex<HashMap<String, Arc<Entry>>>,
}

impl Default for Registry {
    fn default() -> Registry {
        Registry {
            map: Mutex::new(HashMap::new()),
        }
    }
}

/// The global registry (upstream `pub var registry`).
pub fn registry() -> &'static Registry {
    static REGISTRY: LazyLock<Registry> = LazyLock::new(Registry::default);
    &REGISTRY
}

impl Registry {
    fn lock(&self) -> std::sync::MutexGuard<'_, HashMap<String, Arc<Entry>>> {
        self.map.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// `entry` under each nonempty name in `names` (a name already held
    /// keeps its entry) (upstream `add`).
    pub fn add(&self, names: &[&str], entry: &Arc<Entry>) {
        let mut map = self.lock();
        for n in names {
            if !n.is_empty() {
                map.entry((*n).to_string())
                    .or_insert_with(|| Arc::clone(entry));
            }
        }
    }

    /// Drops the names `entry` holds (a name another entry holds stays)
    /// (upstream `remove`).
    pub fn remove(&self, names: &[&str], entry: &Arc<Entry>) {
        let mut map = self.lock();
        for n in names {
            if map
                .get(*n)
                .is_some_and(|held| Arc::ptr_eq(held, entry))
            {
                map.remove(*n);
            }
        }
    }

    /// Asks the caller's request to stop; another key's id is the same miss
    /// as an unknown id (upstream `cancel`).
    pub fn cancel(&self, id: &str, owner: Option<[u8; 32]>) -> bool {
        let map = self.lock();
        let Some(e) = map.get(id) else {
            return false;
        };
        if e.owner != owner {
            return false;
        }
        e.asked.store(true, Ordering::Release);
        true
    }

    /// The names held now, sorted (for tests; upstream `held`).
    pub fn held(&self) -> Vec<String> {
        let map = self.lock();
        let mut out: Vec<String> = map.keys().cloned().collect();
        out.sort();
        out
    }
}

/// A request's registration in the cancel registry, held until dropped.
/// The foreground chat/completion/Responses routes keep one beside their
/// reply work so `/v1/requests/{id}/cancel` finds each public id while it
/// runs and the names leave when the reply ends (upstream `openai.runNamed`
/// `registry.add` + defer `remove`).
pub struct Registration {
    names: Vec<String>,
    entry: Arc<Entry>,
}

impl Registration {
    /// Register a fresh entry under each nonempty name in `names`.
    pub fn new(names: &[&str], owner: Option<[u8; 32]>) -> Registration {
        let entry = Entry::new(owner);
        registry().add(names, &entry);
        Registration {
            names: names
                .iter()
                .filter(|n| !n.is_empty())
                .map(|n| (*n).to_string())
                .collect(),
            entry,
        }
    }

    /// The entry the cancel route asks.
    pub fn entry(&self) -> Arc<Entry> {
        Arc::clone(&self.entry)
    }

    /// The names this registration holds.
    pub fn names(&self) -> &[String] {
        &self.names
    }
}

impl Drop for Registration {
    fn drop(&mut self) {
        let refs: Vec<&str> = self.names.iter().map(String::as_str).collect();
        registry().remove(&refs, &self.entry);
    }
}

/// The id in `route` when it is `/v1/requests/{id}/cancel` (or without
/// `/v1`), else None (upstream `cancel_ids.zig:68 match`).
pub fn match_route(route: &str) -> Option<&str> {
    for head in ["/v1/requests/", "/requests/"] {
        if let Some(rest) = route.strip_prefix(head) {
            let id = rest.strip_suffix("/cancel")?;
            if id.is_empty() || id.contains('/') {
                return None;
            }
            return Some(id);
        }
    }
    None
}

/// The route's reply body and status (upstream `cancel_ids.zig:82
/// answerWith`).
pub fn answer_with(id: &str, cancelled: bool) -> (u16, Value) {
    if cancelled {
        return (
            200,
            json!({"id": id, "object": "request.cancel", "cancelled": true}),
        );
    }
    (
        404,
        json!({
            "error": {
                "message": format!("no running or queued request has the id {id}"),
                "type": "invalid_request_error",
                "code": "request_not_found",
            }
        }),
    )
}

/// The route's answer: 200 with the id when a request had it, else 404
/// `request_not_found` (upstream `cancel_ids.zig:76 answer`).
pub fn answer(id: &str, owner: Option<[u8; 32]>) -> (u16, Value) {
    answer_with(id, registry().cancel(id, owner))
}

/// Headers a proxy adds: a keyless server's loopback peer may be a proxy
/// relaying anyone, so they refuse (upstream `relayed`).
const RELAYED: [&str; 7] = [
    "forwarded",
    "x-forwarded-for",
    "x-forwarded-host",
    "x-real-ip",
    "via",
    "cf-connecting-ip",
    "true-client-ip",
];

/// Whether `ip` is a loopback address, including IPv4-mapped IPv6.
/// Upstream `listener.peerText` writes a mapped loopback as `::ffff:7f00:1`,
/// which `loopbackAddress` accepts.
pub fn loopback_addr(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => v4.is_loopback(),
        IpAddr::V6(v6) => {
            v6.is_loopback() || v6.to_ipv4_mapped().is_some_and(|v4| v4.is_loopback())
        }
    }
}

/// Who may cancel or flush the prompt cache: with keys, an admin key;
/// without, a direct loopback peer no proxy relayed (upstream
/// `cancel_ids.zig:110 allowed`). `peer` is the socket's address, never a
/// header.
pub fn allowed(
    keyed: bool,
    key_matched: bool,
    admin: bool,
    peer: Option<IpAddr>,
    headers: &HeaderMap,
) -> bool {
    if keyed {
        return key_matched && admin;
    }
    if RELAYED.iter().any(|name| headers.contains_key(*name)) {
        return false;
    }
    peer.is_some_and(loopback_addr)
}

/// The 403 a keyless server gives a caller behind a proxy (upstream
/// `refusal`).
pub fn refusal() -> Value {
    json!({
        "error": {
            "message": "without API keys, only a direct loopback caller may cancel a request",
            "type": "permission_error",
            "code": "loopback_only",
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cancel_ids.zig` "the cancel route's path names one id".
    #[test]
    fn the_cancel_routes_path_names_one_id() {
        assert_eq!(match_route("/v1/requests/chatcmpl-abc/cancel"), Some("chatcmpl-abc"));
        assert_eq!(match_route("/requests/resp_x/cancel"), Some("resp_x"));
        for r in [
            "/v1/requests//cancel",
            "/v1/requests/a/b/cancel",
            "/v1/requests/a",
            "/v1/requests/a/cancelled",
            "/v1/chat/completions",
        ] {
            assert_eq!(match_route(r), None, "{r}");
        }
    }

    /// Mirrors `cancel_ids.zig` "a held name is cancelled once asked, dropped
    /// when its request ends, and an unknown one is not found".
    #[test]
    fn a_held_name_is_cancelled_once_asked_dropped_when_its_request_ends_and_unknown_not_found() {
        let e = Entry::new(None);
        let names = ["cmpl-test-held", "", "resp_test-held"];
        registry().add(&names, &e);
        assert!(registry().cancel("resp_test-held", None));
        assert!(e.is_asked());
        assert!(!registry().cancel("resp_test-held", Some([1; 32])));
        registry().remove(&names, &e);
        assert!(!registry().cancel("cmpl-test-held", None));
        assert!(!registry().cancel("cmpl-never", None));
    }

    #[test]
    fn cancel_allowed_refuses_relayed_headers_and_requires_a_key_when_keyed() {
        use std::net::{Ipv4Addr, Ipv6Addr};
        let mut h = HeaderMap::new();
        let loopback = Some(IpAddr::V4(Ipv4Addr::LOCALHOST));
        assert!(allowed(false, false, false, loopback, &h));
        assert!(!allowed(true, false, false, loopback, &h));
        assert!(!allowed(true, true, false, loopback, &h));
        assert!(allowed(true, true, true, None, &h));
        // no keys: non-loopback, missing peer, and mapped/non-mapped addresses
        assert!(!allowed(
            false,
            false,
            false,
            Some(IpAddr::V4(Ipv4Addr::new(10, 0, 0, 5))),
            &h
        ));
        assert!(!allowed(false, false, false, None, &h));
        assert!(allowed(
            false,
            false,
            false,
            Some(IpAddr::V6(Ipv6Addr::LOCALHOST)),
            &h
        ));
        assert!(allowed(
            false,
            false,
            false,
            Some(IpAddr::V6(Ipv4Addr::LOCALHOST.to_ipv6_mapped())),
            &h
        ));
        h.insert("x-forwarded-for", "127.0.0.1".parse().unwrap());
        assert!(!allowed(false, false, false, loopback, &h));
        let (status, body) = answer_with("req_1", false);
        assert_eq!(status, 404);
        assert_eq!(body["error"]["code"], "request_not_found");
        assert_eq!(refusal()["error"]["code"], "loopback_only");
    }

    /// Port-added: a Registration holds its names until dropped, asks the
    /// entry, and leaves other entries' names alone.
    #[test]
    fn registration_holds_names_and_drops_them_when_the_reply_ends() {
        let owner = Some([7u8; 32]);
        let reg = Registration::new(&["chatcmpl-reg-test", "", "resp_reg-test"], owner);
        assert_eq!(
            reg.names(),
            &["chatcmpl-reg-test".to_string(), "resp_reg-test".to_string()]
        );
        let entry = reg.entry();
        assert!(registry().cancel("chatcmpl-reg-test", owner));
        assert!(entry.is_asked());
        assert!(!registry().cancel("chatcmpl-reg-test", Some([8u8; 32])));
        let held = registry().held();
        assert!(held.contains(&"resp_reg-test".to_string()));
        drop(reg);
        let held = registry().held();
        assert!(!held.contains(&"chatcmpl-reg-test".to_string()));
        assert!(!held.contains(&"resp_reg-test".to_string()));
    }
}
