//! Loopback host admission and browser origins are checked before
//! authentication, bodies or routing.
//!
//! Port of `zig/src/server/request_guard.zig` (170 lines). The HTTP connection
//! layer passes the request's header name/value pairs here.

use std::net::{IpAddr, Ipv6Addr};

/// Upstream: `request_guard.zig:5  pub const Reason`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reason {
    Host,
    Origin,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Authority<'a> {
    host: &'a str,
    port: Option<u16>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Origin<'a> {
    https: bool,
    authority: Authority<'a>,
    port: u16,
}

/// Upstream: `request_guard.zig:9  pub const Policy`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Policy<'a> {
    pub loopback_bind: bool,
    pub allowed_hosts: &'a [&'a str],
    pub allowed_origins: &'a [&'a str],
    pub cors_origins: &'a [&'a str],
}

impl Default for Policy<'_> {
    fn default() -> Self {
        Policy {
            loopback_bind: true,
            allowed_hosts: &[],
            allowed_origins: &[],
            cors_origins: &[],
        }
    }
}

impl Policy<'_> {
    /// Upstream: `request_guard.zig:16  pub fn blocked`.
    pub fn blocked(&self, headers: &[(&str, &str)]) -> Option<Reason> {
        let mut host: Option<&str> = None;
        let mut origin: Option<&str> = None;
        let mut hosts = 0usize;
        let mut origins = 0usize;
        for &(name, value) in headers {
            if name.eq_ignore_ascii_case("Host") {
                host = Some(value);
                hosts += 1;
            }
            if name.eq_ignore_ascii_case("Origin") {
                origin = Some(value);
                origins += 1;
            }
        }
        if hosts != 1 {
            return Some(Reason::Host);
        }
        let Some(h) = authority(host?, true) else {
            return Some(Reason::Host);
        };
        if self.loopback_bind && !loopback(h.host) {
            let allowed = self.allowed_hosts.iter().any(|name| {
                authority(name, false).is_some_and(|a| same_host(h.host, a.host))
            });
            if !allowed {
                return Some(Reason::Host);
            }
        }
        if origins == 0 {
            return None;
        }
        if origins != 1 || hosts != 1 {
            return Some(Reason::Origin);
        }
        let Some(o) = parse_origin(origin?) else {
            return Some(Reason::Origin);
        };
        if !o.https && o.port == h.port.unwrap_or(80) && same_host(o.authority.host, h.host) {
            return None;
        }
        for names in [self.allowed_origins, self.cors_origins] {
            for name in names {
                if let Some(allowed) = parse_origin(name) {
                    if o.https == allowed.https
                        && o.port == allowed.port
                        && same_host(o.authority.host, allowed.authority.host)
                    {
                        return None;
                    }
                }
            }
        }
        Some(Reason::Origin)
    }

    /// Echo only one parsed, exactly configured origin; --allowed-origin alone
    /// never enables CORS.
    pub fn cors_origin<'a>(&self, headers: &[(&'a str, &'a str)]) -> Option<&'a str> {
        let mut value: Option<&'a str> = None;
        for &(name, v) in headers {
            if name.eq_ignore_ascii_case("Origin") {
                if value.is_some() {
                    return None;
                }
                value = Some(v);
            }
        }
        let raw = value?;
        let o = parse_origin(raw)?;
        for name in self.cors_origins {
            if let Some(allowed) = parse_origin(name) {
                if o.https == allowed.https
                    && o.port == allowed.port
                    && same_host(o.authority.host, allowed.authority.host)
                {
                    return Some(raw);
                }
            }
        }
        None
    }
}

pub fn valid_host(name: &str) -> bool {
    authority(name, false).is_some()
}

pub fn valid_origin(name: &str) -> bool {
    parse_origin(name).is_some()
}

fn authority(raw: &str, ports: bool) -> Option<Authority<'_>> {
    if raw.is_empty() || raw.len() > 300 || raw.contains('%') {
        return None;
    }
    let mut host = raw;
    let mut port: Option<&str> = None;
    if raw.starts_with('[') {
        let end = raw.find(']')?;
        host = &raw[1..end];
        let ip: Ipv6Addr = host.parse().ok()?;
        let _ = ip;
        if end + 1 < raw.len() {
            if raw.as_bytes()[end + 1] != b':' {
                return None;
            }
            port = Some(&raw[end + 2..]);
        }
    } else {
        if let Some(colon) = raw.find(':') {
            host = &raw[..colon];
            port = Some(&raw[colon + 1..]);
        }
        if host.is_empty() || host.len() > 253 {
            return None;
        }
        for label in host.split('.') {
            if label.is_empty()
                || label.len() > 63
                || label.starts_with('-')
                || label.ends_with('-')
            {
                return None;
            }
            if !label
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || c == b'-')
            {
                return None;
            }
        }
    }
    let mut out = Authority { host, port: None };
    if let Some(text) = port {
        if !ports || text.is_empty() {
            return None;
        }
        if !text.bytes().all(|c| c.is_ascii_digit()) {
            return None;
        }
        out.port = Some(text.parse::<u16>().ok()?);
    }
    Some(out)
}

fn parse_origin(raw: &str) -> Option<Origin<'_>> {
    let split = raw.find("://")?;
    let scheme = &raw[..split];
    let https = scheme.eq_ignore_ascii_case("https");
    if !https && !scheme.eq_ignore_ascii_case("http") {
        return None;
    }
    let site = authority(&raw[split + 3..], true)?;
    Some(Origin {
        https,
        authority: site,
        port: site.port.unwrap_or(if https { 443 } else { 80 }),
    })
}

fn loopback(host: &str) -> bool {
    if host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    let Ok(ip) = host.parse::<IpAddr>() else {
        return false;
    };
    match ip {
        IpAddr::V4(v4) => v4.is_loopback(),
        IpAddr::V6(v6) => v6.is_loopback() || v6.to_ipv4_mapped().is_some_and(|v4| v4.is_loopback()),
    }
}

fn same_host(a: &str, b: &str) -> bool {
    if a.eq_ignore_ascii_case(b) {
        return true;
    }
    let (Ok(x), Ok(y)) = (a.parse::<IpAddr>(), b.parse::<IpAddr>()) else {
        return false;
    };
    match (x, y) {
        (IpAddr::V4(x), IpAddr::V4(y)) => x.octets() == y.octets(),
        (IpAddr::V6(x), IpAddr::V6(y)) => x.segments() == y.segments(),
        _ => false,
    }
}

/// Upstream: `request_guard.zig:129  pub const host_message`.
pub const HOST_MESSAGE: &str =
    "Host header is not allowed on this loopback bind; use --allowed-host NAME for a trusted name";
/// Upstream: `request_guard.zig:130  pub const origin_message`.
pub const ORIGIN_MESSAGE: &str =
    "Origin header does not match this server; use --allowed-origin ORIGIN for a trusted origin";

#[cfg(test)]
mod tests {
    use super::*;

    fn expect(p: Policy<'_>, host: Option<&str>, origin: Option<&str>, wanted: Option<Reason>) {
        let mut headers: Vec<(&str, &str)> = Vec::new();
        if let Some(v) = host {
            headers.push(("Host", v));
        }
        if let Some(v) = origin {
            headers.push(("Origin", v));
        }
        assert_eq!(p.blocked(&headers), wanted);
    }

    /// Mirrors `request_guard_test.zig:18`.
    #[test]
    fn browser_policy_loopback_names_accept_any_valid_port_and_mapped_loopback_binds_stay_protected() {
        for host in [
            "localhost",
            "LOCALHOST:8000",
            "127.0.0.1:1",
            "127.0.0.2:65535",
            "[::1]",
            "[0:0:0:0:0:0:0:1]:0",
            "[::ffff:127.0.0.1]:80",
        ] {
            expect(Policy::default(), Some(host), None, None);
        }
        assert!(loopback("::ffff:127.0.0.1"));
    }

    /// Mirrors `request_guard_test.zig:26`.
    #[test]
    fn browser_policy_foreign_missing_duplicate_and_malformed_hosts_refuse_on_loopback() {
        expect(Policy::default(), None, None, Some(Reason::Host));
        for host in [
            "",
            "rebind.invalid",
            "localhost.evil.invalid",
            "127.0.0.1.evil",
            "0.0.0.0",
            "localhost:65536",
            "localhost:abc",
            "localhost@evil",
            "localhost:80/",
            "http://localhost",
            "[::1]@evil",
            "[]",
            "localhost,evil",
        ] {
            expect(Policy::default(), Some(host), None, Some(Reason::Host));
        }
        assert_eq!(
            Policy::default().blocked(&[("Host", "localhost"), ("hOsT", "localhost")]),
            Some(Reason::Host)
        );
    }

    /// Mirrors `request_guard_test.zig:35`.
    #[test]
    fn browser_policy_same_http_origins_normalize_case_default_ports_and_ipv6_spellings() {
        expect(Policy::default(), Some("localhost"), Some("HTTP://LOCALHOST:80"), None);
        expect(Policy::default(), Some("localhost:8000"), Some("http://localhost:8000"), None);
        expect(Policy::default(), Some("[::1]:80"), Some("http://[0:0:0:0:0:0:0:1]"), None);
        expect(Policy::default(), Some("127.0.0.1"), None, None);
        for origin in [
            "null",
            "",
            "https://localhost",
            "http://localhost:81",
            "http://evil.invalid",
            "http://localhost/",
            "http://localhost@evil",
            "http://localhost http://evil.invalid",
        ] {
            expect(Policy::default(), Some("localhost"), Some(origin), Some(Reason::Origin));
        }
    }

    /// Mirrors `request_guard_test.zig:48`.
    #[test]
    fn browser_policy_nonloopback_binds_skip_host_admission_but_keep_origin_validation() {
        let p = Policy { loopback_bind: false, ..Policy::default() };
        expect(p, Some("rebind.invalid"), None, None);
        expect(p, Some("public.invalid:80"), Some("http://public.invalid"), None);
        expect(p, Some("public.invalid"), Some("http://evil.invalid"), Some(Reason::Origin));
        expect(p, Some("public.invalid"), Some("null"), Some(Reason::Origin));
        expect(p, None, Some("http://public.invalid"), Some(Reason::Host));
    }

    /// Mirrors `request_guard_test.zig:57`.
    #[test]
    fn browser_policy_host_and_origin_exceptions_are_independent_and_exact() {
        let p = Policy {
            allowed_hosts: &["trusted.one", "trusted.two", "[2001:db8::1]"],
            allowed_origins: &["https://ui.one", "http://ui.two:3000"],
            ..Policy::default()
        };
        expect(p, Some("TRUSTED.ONE:9000"), None, None);
        expect(p, Some("trusted.two"), Some("http://trusted.two"), None);
        expect(p, Some("[2001:db8::1]"), Some("http://[2001:0db8::1]"), None);
        expect(p, Some("localhost"), Some("https://ui.one:443"), None);
        expect(p, Some("localhost"), Some("http://ui.two:3000"), None);
        expect(p, Some("evil.invalid"), Some("https://ui.one"), Some(Reason::Host));
        expect(p, Some("trusted.one.evil"), None, Some(Reason::Host));
        expect(p, Some("trusted.one"), Some("https://ui.one.evil"), Some(Reason::Origin));
        assert_eq!(
            p.blocked(&[
                ("Host", "localhost"),
                ("Origin", "http://localhost"),
                ("oRiGiN", "http://localhost"),
            ]),
            Some(Reason::Origin)
        );
    }

    /// Mirrors `request_guard_test.zig:80`'s malformed-authority half.
    #[test]
    fn browser_policy_malformed_authorities_and_origin_tuples_never_gain_trust() {
        for host in [
            "localhost.",
            "localhost..",
            "[::1%0]",
            "[127.0.0.1]",
            "::1",
            "localhost:",
            "localhost:+80",
            "localhost:-1",
            "localhost:80@evil",
            "localhost/",
            "localhost\\evil",
            "localhost?x",
            "localhost#x",
            "localhost%2e",
            "local host",
            "-localhost",
            "localhost-",
            "localhost..evil",
        ] {
            expect(Policy::default(), Some(host), None, Some(Reason::Host));
        }
        for origin in [
            "file://localhost",
            "data:text/plain,x",
            "http://localhost.evil",
            "http://localhost#x",
            "http://localhost?x",
            "http://localhost:80/",
            "http://localhost,evil",
            "http://localhost\r\nX: y",
        ] {
            expect(Policy::default(), Some("localhost"), Some(origin), Some(Reason::Origin));
        }
        expect(Policy::default(), Some("localhost"), Some("http://127.0.0.1"), Some(Reason::Origin));
        let p = Policy {
            allowed_hosts: &["trusted.invalid"],
            allowed_origins: &["https://ui.invalid:8443"],
            ..Policy::default()
        };
        expect(p, Some("trusted.invalid"), Some("https://ui.invalid:8444"), Some(Reason::Origin));
        expect(p, Some("trusted.invalid"), Some("http://ui.invalid:8443"), Some(Reason::Origin));
    }

    /// Port-added: mirrors the CLI validation forms for repeatable exact
    /// origins/hosts, and checks the CORS origin echo is exact.
    #[test]
    fn browser_policy_repeatable_exact_origins_validate_and_echo_only_configured_origins() {
        let p = Policy {
            cors_origins: &["https://ui.invalid", "http://other.invalid:3000"],
            ..Policy::default()
        };
        assert!(valid_origin("https://ui.invalid"));
        assert!(valid_origin("http://other.invalid:3000"));
        for v in [
            "*",
            "null",
            "https://user@ui.invalid",
            "https://ui.invalid/",
            "https://ui.invalid/path",
            "https://ui.invalid\r\nX: x",
        ] {
            assert!(!valid_origin(v), "{v}");
        }
        for host in ["", "*", "one.invalid:80", "http://one.invalid"] {
            assert!(!valid_host(host), "{host}");
        }
        assert!(valid_host("one.invalid"));
        let headers = [("Host", "localhost:8000"), ("Origin", "https://UI.invalid:443")];
        assert_eq!(p.blocked(&headers), None);
        assert_eq!(p.cors_origin(&headers), Some("https://UI.invalid:443"));
        assert_eq!(p.cors_origin(&[("Origin", "https://unlisted.invalid")]), None);
        let _ = ORIGIN_MESSAGE;
        let _ = HOST_MESSAGE;
    }
}
