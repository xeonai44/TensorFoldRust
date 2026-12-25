//! Cortheon's web reads: public addresses only, each hop's address checked
//! and pinned, bounded in bytes and time.
//!
//! Port of `zig/src/server/cortheon/web.zig` (471 lines): the address policy,
//! URL plainness, redirect resolution, same-origin credential dropping, the
//! redirect loop (`get_via`) and the timeout-race seam are ported. The live
//! TCP/TLS hop (DNS resolution pinning and the TLS client) needs a network/TLS
//! stack the server crate does not depend on: `Client::get` returns
//! `Error::Network` without an attached [`Transport`], and tests attach a
//! stand-in hop.

use std::net::IpAddr;
use std::sync::Arc;
use std::time::Instant;

pub use crate::public_address::{public_ip4, public_ip6};

/// Upstream: `web.zig:6  pub const Limits`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub max_bytes: usize,
    pub timeout_ms: i64,
    pub redirects: u8,
}

impl Default for Limits {
    fn default() -> Limits {
        Limits {
            max_bytes: 2 << 20,
            timeout_ms: 15_000,
            redirects: 5,
        }
    }
}

/// One fetched page.
///
/// Upstream: `web.zig:8  pub const Response`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Response {
    pub url: String,
    pub status: u16,
    pub content_type: String,
    pub body: Vec<u8>,
    pub truncated: bool,
}

/// Why a web read failed.
///
/// Upstream: `web.zig:10  pub const Error`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadUrl,
    NotPublic,
    Redirects,
    Timeout,
    Network,
    OutOfMemory,
    Carries,
    Ipv6Only,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadUrl => "BadUrl",
            Error::NotPublic => "NotPublic",
            Error::Redirects => "Redirects",
            Error::Timeout => "Timeout",
            Error::Network => "Network",
            Error::OutOfMemory => "OutOfMemory",
            Error::Carries => "Carries",
            Error::Ipv6Only => "Ipv6Only",
        })
    }
}
impl std::error::Error for Error {}

/// Bytes of query and fragment a page address may carry; more reads as data
/// leaving through the URL.
///
/// Upstream: `web.zig:13  pub const max_query`.
pub const MAX_QUERY: usize = 256;

/// Whether `url` can go on a request line: no spaces or control bytes, and
/// at most `query` bytes of query when given.
///
/// Upstream: `web.zig:16  pub fn plainUrl`.
///
/// # Errors
/// [`Error::BadUrl`] for whitespace/control bytes, [`Error::Carries`] past
/// the query cap.
pub fn plain_url(url: &str, query: Option<usize>) -> Result<(), Error> {
    let bytes = url.as_bytes();
    for &ch in bytes {
        if ch <= 0x20 || ch == 0x7f {
            return Err(Error::BadUrl);
        }
    }
    let Some(cap) = query else {
        return Ok(());
    };
    let Some(q) = bytes.iter().position(|&b| b == b'?' || b == b'#') else {
        return Ok(());
    };
    if url.len() - q > cap {
        return Err(Error::Carries);
    }
    Ok(())
}

fn is_public_address(ip: IpAddr) -> bool {
    crate::public_address::public_ip(ip)
}

/// The pre-connection half of `Client.hop`: scheme, no user info, a public
/// host, and an IPv4 literal/result (an IPv6 literal is refused as
/// `Ipv6Only` when public, `NotPublic` when not).
///
/// Upstream: `web.zig:218  fn hop` and `web.zig:269  fn resolve`.
pub fn check_url(url: &str) -> Result<String, Error> {
    plain_url(url, None)?;
    let Some(sep) = url.find("://") else {
        return Err(Error::BadUrl);
    };
    let scheme = &url[..sep];
    let tls = scheme.eq_ignore_ascii_case("https");
    if !tls && !scheme.eq_ignore_ascii_case("http") {
        return Err(Error::BadUrl);
    }
    let rest = &url[sep + 3..];
    let host_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..host_end];
    if authority.contains('@') {
        return Err(Error::BadUrl); // user or password
    }
    let raw_host = if authority.starts_with('[') {
        match authority.find(']') {
            Some(k) => &authority[..=k],
            None => return Err(Error::BadUrl),
        }
    } else {
        authority.split(':').next().unwrap_or("")
    };
    let host = raw_host.trim_matches(['[', ']']);
    if host.is_empty() {
        return Err(Error::BadUrl);
    }
    if !crate::public_address::public_host(host) {
        return Err(Error::NotPublic);
    }
    if let Ok(ip) = host.parse::<IpAddr>() {
        if !is_public_address(ip) {
            return Err(Error::NotPublic);
        }
        return match ip {
            IpAddr::V4(v4) => Ok(v4.to_string()),
            IpAddr::V6(_) => Err(Error::Ipv6Only),
        };
    }
    // Domain resolution and pinning need the network stack (port gap); the
    // checks above are the pre-connection refusal.
    Ok(host.to_string())
}

/// One hop's outcome: a final response, or the redirect location to follow.
///
/// Upstream: `web.zig:61  const Step`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Step {
    pub response: Option<Response>,
    pub redirect: Option<String>,
}

/// One HTTP hop seam (a real client or a test's fixture).
///
/// Upstream: `web.zig:66  fn timed`'s `via` object.
pub trait Transport: Send + Sync {
    /// Fetches one URL with `headers` and `limits`, returning either the
    /// response or a redirect target.
    ///
    /// # Errors
    /// A transport-level refusal.
    fn hop(
        &self,
        url: &str,
        headers: &[(String, String)],
        limits: Limits,
    ) -> Result<Step, Error>;
}

/// Cortheon's web client: a user agent, an optional transport, and the
/// public-address policy.
///
/// Upstream: `web.zig:27  pub const Client`.
pub struct Client {
    pub user_agent: String,
    pub transport: Option<Arc<dyn Transport>>,
}

impl Client {
    /// Upstream: `web.zig:31  pub fn init` (no transport attached).
    pub fn init(user_agent: &str) -> Client {
        Client {
            user_agent: user_agent.to_string(),
            transport: None,
        }
    }

    pub fn with_transport(user_agent: &str, transport: Arc<dyn Transport>) -> Client {
        Client {
            user_agent: user_agent.to_string(),
            transport: Some(transport),
        }
    }

    /// GET `url` through redirects on public addresses; `limits.timeout_ms`
    /// bounds the whole read. Upstream: `web.zig:41  pub fn get`.
    ///
    /// # Errors
    /// Any hop or redirect refusal; `Error::Network` when no live transport
    /// is attached (the port has no TLS client stack).
    pub fn get(
        &self,
        url: &str,
        headers: &[(String, String)],
        limits: Limits,
    ) -> Result<Response, Error> {
        let Some(transport) = self.transport.as_deref() else {
            // pre-connection checks still run so a bad/private URL refuses
            // with its own error before the missing network stack
            check_url(url)?;
            return Err(Error::Network);
        };
        self.get_via(url, headers, limits, transport)
    }

    /// GET through redirects over a caller-provided hop seam (upstream
    /// `web.zig:45  fn getVia`). Cross-origin hops drop the request headers.
    pub fn get_via(
        &self,
        url: &str,
        headers: &[(String, String)],
        limits: Limits,
        via: &dyn Transport,
    ) -> Result<Response, Error> {
        let started = Instant::now();
        let mut current = url.to_string();
        let mut kept_headers: Vec<(String, String)> = headers.to_vec();
        let mut hops: u8 = 0;
        loop {
            let mut hop_limits = limits;
            let remaining = limits.timeout_ms - elapsed_ms(started);
            if remaining <= 0 {
                return Err(Error::Timeout);
            }
            hop_limits.timeout_ms = remaining;
            let step = via.hop(&current, &kept_headers, hop_limits)?;
            let Some(next) = step.redirect.clone() else {
                return step.response.ok_or(Error::Network);
            };
            if hops >= limits.redirects {
                return Err(Error::Redirects);
            }
            if !same_origin(&current, &next) {
                kept_headers.clear();
            }
            current = next;
            hops += 1;
        }
    }
}

fn elapsed_ms(started: Instant) -> i64 {
    started.elapsed().as_millis().min(i64::MAX as u128) as i64
}

/// Which racer finished in [`race`].
///
/// Upstream: `web.zig:70  const U`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arm {
    Done,
    Timer,
}

/// A scheduler that cannot admit an arm (upstream's `error.NoTask`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unavailable;

/// The scheduling seam [`race`] drives (the runtime's `Io.Select`, or a
/// test's fake).
///
/// Upstream: `web.zig:72  sel` (`Io.Select`).
pub trait Selector {
    /// Schedules one arm; an error is a scheduler that cannot admit it.
    fn concurrent(&mut self, arm: Arm) -> Result<(), Unavailable>;
    /// Waits for the first arm; None reads as the timer (as upstream's catch).
    fn await_first(&mut self) -> Option<Arm>;
    /// Cancels the outstanding arm, returning how many were cancelled.
    fn cancel(&mut self) -> usize;
}

/// Races a hop's work against its deadline timer (upstream
/// `web.zig:79  fn race`): a scheduler that refuses either arm cancels the
/// outstanding work and returns the named refusal.
///
/// # Errors
/// `Error::Network` when the work could not be scheduled, `Error::Timeout`
/// when the timer could not be scheduled or won the race.
pub fn race<T>(
    limits: &Limits,
    sel: &mut dyn Selector,
    mut work: impl FnMut(i64) -> Result<T, Error>,
) -> Result<T, Error> {
    if sel.concurrent(Arm::Done).is_err() {
        return Err(Error::Network);
    }
    if sel.concurrent(Arm::Timer).is_err() {
        while sel.cancel() > 0 {}
        return Err(Error::Timeout);
    }
    let first = sel.await_first().unwrap_or(Arm::Timer);
    while sel.cancel() > 0 {}
    if first == Arm::Timer {
        return Err(Error::Timeout);
    }
    work(limits.timeout_ms)
}

pub(crate) fn same_origin(first: &str, next: &str) -> bool {
    let Some((from_scheme, from_host, from_port)) = origin_parts(first) else {
        return false;
    };
    let Some((to_scheme, to_host, to_port)) = origin_parts(next) else {
        return false;
    };
    if !from_scheme.eq_ignore_ascii_case(&to_scheme) {
        return false;
    }
    let default_port = |s: &str| if s.eq_ignore_ascii_case("https") { 443 } else { 80 };
    if from_port.unwrap_or_else(|| default_port(&from_scheme))
        != to_port.unwrap_or_else(|| default_port(&to_scheme))
    {
        return false;
    }
    from_host.eq_ignore_ascii_case(&to_host)
}

fn origin_parts(url: &str) -> Option<(String, String, Option<u16>)> {
    let sep = url.find("://")?;
    let scheme = url[..sep].to_string();
    let rest = &url[sep + 3..];
    let end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..end];
    let (host, port) = if authority.starts_with('[') {
        let k = authority.find(']')?;
        let host = &authority[1..k];
        let port = authority.get(k + 1..).and_then(|p| p.strip_prefix(':'));
        (host, port)
    } else {
        match authority.rfind(':') {
            Some(c) => (&authority[..c], Some(&authority[c + 1..])),
            None => (authority, None),
        }
    };
    let port = match port {
        Some(p) => Some(p.parse::<u16>().ok()?),
        None => None,
    };
    if host.is_empty() {
        return None;
    }
    Some((scheme, host.to_string(), port))
}

/// Drops the last path segment and the slash before it. An empty output
/// stays empty.
///
/// Upstream: `web.zig:317  fn popSegment`.
fn pop_segment(out: &mut Vec<u8>, floor: usize) {
    if out.len() <= floor {
        return;
    }
    if *out.last().unwrap() != b'/' {
        while out.len() > floor && *out.last().unwrap() != b'/' {
            out.pop();
        }
    }
    if out.len() > floor {
        out.pop();
    }
}

/// `url` with `.` and `..` path segments removed. Empty segments stay, so a
/// trailing slash does too.
///
/// Upstream: `web.zig:325  fn withoutDots`.
fn without_dots(url: &str) -> String {
    let b = url.as_bytes();
    let Some(scheme_end) = url.find("://") else {
        return url.to_string();
    };
    let Some(path_start_rel) = b[scheme_end + 3..]
        .iter()
        .position(|&c| c == b'/' || c == b'?' || c == b'#')
    else {
        return url.to_string();
    };
    let path_start = scheme_end + 3 + path_start_rel;
    if b[path_start] != b'/' {
        return url.to_string();
    }
    let path_end = b[path_start..]
        .iter()
        .position(|&c| c == b'?' || c == b'#')
        .map_or(url.len(), |off| path_start + off);
    let path = &b[path_start..path_end];
    let mut out: Vec<u8> = b[..path_start].to_vec();
    let floor = out.len();
    let mut i = 0usize;
    while i < path.len() {
        if path[i..].starts_with(b"../") {
            i += 3;
        } else if path[i..].starts_with(b"./") {
            i += 2;
        } else if path[i..].starts_with(b"/../") {
            pop_segment(&mut out, floor); // a dot segment never climbs above the host
            i += 3;
        } else if path[i..].starts_with(b"/..") && i + 3 == path.len() {
            pop_segment(&mut out, floor);
            out.push(b'/');
            i = path.len();
        } else if path[i..].starts_with(b"/./") {
            i += 2;
        } else if path[i..].starts_with(b"/.") && i + 2 == path.len() {
            out.push(b'/');
            i = path.len();
        } else if &path[i..] == b"." || &path[i..] == b".." {
            i = path.len();
        } else {
            let start = i;
            if path[i] == b'/' {
                i += 1;
            }
            while i < path.len() && path[i] != b'/' {
                i += 1; // an empty segment is a slash of its own
            }
            out.extend_from_slice(&path[start..i]);
        }
    }
    out.extend_from_slice(&b[path_end..]);
    String::from_utf8_lossy(&out).into_owned()
}

/// Whether `url` begins with a scheme: a letter, then letters, digits, `+`,
/// `-` or `.`, then `:`.
///
/// Upstream: `web.zig:377  fn hasScheme`.
fn has_scheme(url: &str) -> bool {
    let b = url.as_bytes();
    if b.is_empty() || !b[0].is_ascii_alphabetic() {
        return false;
    }
    for &ch in &b[1..] {
        if ch == b':' {
            return true;
        }
        if ch == b'/' || ch == b'?' || ch == b'#' {
            return false;
        }
        if !(ch.is_ascii_alphanumeric() || ch == b'+' || ch == b'-' || ch == b'.') {
            return false;
        }
    }
    false
}

/// `location` with tab and newline removed, then other whitespace trimmed
/// off the ends.
///
/// Upstream: `web.zig:389  fn cleanLocation`.
fn clean_location(location: &str) -> String {
    let mut out: Vec<u8> = Vec::new();
    for &ch in location.as_bytes() {
        if !matches!(ch, b'\t' | b'\n' | b'\r') {
            out.push(ch);
        }
    }
    let mut a = 0;
    while a < out.len() && out[a].is_ascii_whitespace() {
        a += 1;
    }
    let mut b = out.len();
    while b > a && out[b - 1].is_ascii_whitespace() {
        b -= 1;
    }
    String::from_utf8_lossy(&out[a..b]).into_owned()
}

/// `location` resolved against `base` (absolute, scheme-relative,
/// root-relative or path-relative).
///
/// Upstream: `web.zig:396  pub fn resolveUrl`.
pub fn resolve_url(base: &str, location: &str) -> String {
    let loc = clean_location(location);
    if loc.len() >= 7 && loc[..7].eq_ignore_ascii_case("http://")
        || loc.len() >= 8 && loc[..8].eq_ignore_ascii_case("https://")
    {
        return without_dots(&loc);
    }
    if has_scheme(&loc) {
        return loc.clone(); // an absolute URL of another scheme stays itself
    }
    let Some(scheme_end) = base.find("://") else {
        return loc;
    };
    if loc.starts_with("//") {
        return without_dots(&format!("{}:{}", &base[..scheme_end], loc));
    }
    let host_start = scheme_end + 3;
    let path_start = base.as_bytes()[host_start..]
        .iter()
        .position(|&c| c == b'/' || c == b'?' || c == b'#')
        .map_or(base.len(), |off| host_start + off);
    let bb = base.as_bytes();
    let find_any = |from: usize, set: &[u8]| {
        bb[from..]
            .iter()
            .position(|&c| set.contains(&c))
            .map_or(base.len(), |off| from + off)
    };
    if loc.starts_with('#') {
        // a fragment stays on this page, query included
        let cut = find_any(path_start, b"#");
        return without_dots(&format!("{}{}", &base[..cut], loc));
    }
    if loc.starts_with('?') {
        // a query replaces the old one and its fragment
        let cut = find_any(path_start, b"?#");
        return without_dots(&format!("{}{}", &base[..cut], loc));
    }
    if loc.starts_with('/') {
        return without_dots(&format!("{}{}", &base[..path_start], loc));
    }
    let query = find_any(path_start, b"?#");
    let dir_end = match bb[path_start..query].iter().rposition(|&c| c == b'/') {
        Some(s) => path_start + s + 1,
        None => path_start,
    };
    if dir_end == path_start {
        return without_dots(&format!("{}/{}", &base[..path_start], loc));
    }
    without_dots(&format!("{}{}", &base[..dir_end], loc))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn public_addresses_only() {
        // upstream web.zig:423
        for b in [
            [127, 0, 0, 1],
            [10, 1, 2, 3],
            [172, 16, 0, 1],
            [172, 31, 9, 9],
            [192, 168, 1, 1],
            [169, 254, 169, 254],
            [100, 64, 0, 1],
            [100, 127, 255, 255],
            [0, 0, 0, 0],
            [224, 0, 0, 1],
            [255, 255, 255, 255],
            [192, 0, 2, 7],
            [198, 18, 0, 1],
        ] {
            assert!(!public_ip4(b));
        }
        for b in [
            [1, 1, 1, 1],
            [8, 8, 8, 8],
            [172, 15, 0, 1],
            [172, 32, 0, 1],
            [100, 63, 0, 1],
            [104, 20, 23, 154],
        ] {
            assert!(public_ip4(b));
        }
        let loop6: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1];
        let mapped_private: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, 192, 168, 0, 1];
        let mapped_public: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, 8, 8, 8, 8];
        let ula: [u8; 16] = [0xfd, 0x12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1];
        let link: [u8; 16] = [0xfe, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1];
        let global: [u8; 16] = [0x26, 0x06, 0x47, 0x00, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x11, 0x11];
        assert!(!public_ip6(loop6) && !public_ip6(mapped_private) && !public_ip6(ula) && !public_ip6(link));
        assert!(!public_ip6(mapped_public));
        assert!(public_ip6(global));
    }

    #[test]
    fn redirect_locations_resolve_against_the_page() {
        // upstream web.zig:447
        assert_eq!(resolve_url("https://a.org/p/q", "https://b.org/x"), "https://b.org/x");
        assert_eq!(resolve_url("https://a.org/p/q", "//c.org/y"), "https://c.org/y");
        assert_eq!(resolve_url("https://a.org/p/q?z=1", "/root"), "https://a.org/root");
        assert_eq!(resolve_url("https://a.org/p/q", "sib"), "https://a.org/p/sib");
        assert_eq!(resolve_url("https://a.org", "sib"), "https://a.org/sib");
        assert_eq!(
            resolve_url("https://a.org/docs/intro", "ftp://files.example/a"),
            "ftp://files.example/a"
        );
        assert_eq!(
            resolve_url("https://a.org/docs/intro", "/login?next=https://a.org/x"),
            "https://a.org/login?next=https://a.org/x"
        );
    }

    #[test]
    fn a_link_whose_ends_are_a_newline_still_resolves() {
        // upstream web.zig:463
        assert_eq!(resolve_url("https://a.org/p/q", "\nhttps://b.org/x"), "https://b.org/x");
        assert_eq!(resolve_url("https://a.org/p/q", "https://b.org/y\r"), "https://b.org/y");
        assert_eq!(resolve_url("https://a.org/p/q", "\n/root"), "https://a.org/root");
    }

    #[test]
    fn a_tab_or_newline_wrapped_inside_a_link_is_not_part_of_it() {
        // upstream web.zig:473
        assert_eq!(resolve_url("https://a.org/p/q", "https://b.org/pa\nth"), "https://b.org/path");
        assert_eq!(resolve_url("https://a.org/p/q", "https://b.org/pa\tth"), "https://b.org/path");
        assert_eq!(resolve_url("https://a.org/p/q", "https://b.org/a b"), "https://b.org/a b");
    }

    #[test]
    fn a_link_that_only_replaces_the_query_or_the_fragment_stays_on_its_page() {
        // upstream web.zig:483
        assert_eq!(
            resolve_url("https://a.org/p/q?z=1#f", "?page=2"),
            "https://a.org/p/q?page=2"
        );
        assert_eq!(
            resolve_url("https://a.org/p/q?z=1#f", "#section"),
            "https://a.org/p/q?z=1#section"
        );
        assert_eq!(
            resolve_url("https://a.org/p/q", "#section"),
            "https://a.org/p/q#section"
        );
    }

    #[test]
    fn a_relative_links_dot_segments_resolve_against_the_page() {
        // upstream web.zig:494
        assert_eq!(resolve_url("https://a.org/docs/intro", "../api"), "https://a.org/api");
        assert_eq!(resolve_url("https://a.org/docs/intro", "./sib"), "https://a.org/docs/sib");
        assert_eq!(
            resolve_url("https://a.org/docs/intro", "../../etc/passwd"),
            "https://a.org/etc/passwd"
        );
        assert_eq!(resolve_url("https://a.org/docs/intro", "/docs/"), "https://a.org/docs/");
        assert_eq!(resolve_url("https://a.org/", "/a//b"), "https://a.org/a//b");
        assert_eq!(
            resolve_url("https://a.org/docs", "https://web.archive.org/web/2020/https://x.org/a"),
            "https://web.archive.org/web/2020/https://x.org/a"
        );
        assert_eq!(resolve_url("https://a.org/docs", "/docs/"), "https://a.org/docs/");
    }

    #[test]
    fn request_lines_stay_plain_and_urls_carry_no_more_than_an_address() {
        // upstream web.zig:506
        assert_eq!(plain_url("https://pypi.org/pypi/httpx/json", Some(MAX_QUERY)), Ok(()));
        assert_eq!(
            plain_url("https://example.org/search?q=zig+0.17#std.Io", Some(MAX_QUERY)),
            Ok(())
        );
        assert_eq!(plain_url("https://example.org/a\r\nHost: other", None), Err(Error::BadUrl));
        assert_eq!(plain_url("https://example.org/a b", None), Err(Error::BadUrl));
        let mut long = [b'x'; 400];
        long[..24].copy_from_slice(b"https://evil.example/?d=");
        let long = String::from_utf8(long.to_vec()).unwrap();
        assert_eq!(plain_url(&long, Some(MAX_QUERY)), Err(Error::Carries));
        assert_eq!(plain_url(&long, None), Ok(()));
    }

    #[test]
    fn local_and_private_names_are_refused_before_any_connection() {
        // upstream web.zig:519 (through the pre-connection checks; the live
        // TCP/TLS hop is a port gap)
        for u in [
            "http://localhost:8080/",
            "http://127.0.0.1/",
            "https://192.0.2.7/x",
            "http://198.18.0.1/latest/meta-data/",
            "http://api.localhost/",
            "ftp://example.com/",
            "http://user:pw@localhost/",
            "http://[::1]/",
            "http://[fe80::1]/",
        ] {
            let got = check_url(u);
            assert!(
                matches!(got, Err(Error::NotPublic) | Err(Error::BadUrl)),
                "{u}: {got:?}"
            );
        }
        assert_eq!(check_url("https://[2606:4700::1111]/"), Err(Error::Ipv6Only));
    }

    #[test]
    fn security_cloud_platform_virtual_addresses_are_not_public_web_targets() {
        // upstream web.zig:535
        assert!(!public_ip4([168, 63, 129, 16]));
        assert!(public_ip4([168, 63, 129, 15]));
        assert!(public_ip4([168, 63, 129, 17]));
    }

    #[test]
    fn security_request_credentials_stay_within_their_original_web_origin() {
        // upstream web.zig:543 (the redirect same-origin header drop, as
        // pure origin equality)
        let base = "https://api.example/search";
        for next in [
            "https://other.example/path",
            "http://api.example/path",
            "https://api.example:8443/path",
        ] {
            assert!(!same_origin(base, next), "{next}");
        }
        assert!(same_origin(base, "https://API.EXAMPLE:443/path"));
        // a redirect away then back does not re-send credentials (the header
        // list is cleared on the first cross-origin hop)
        assert!(!same_origin(base, "https://other.example/path"));
    }

    #[test]
    fn port_added_redirects_follow_same_origin_and_drop_headers_cross_origin() {
        use std::sync::Mutex;
        struct Recorder {
            next: Vec<String>,
            seen: Mutex<Vec<(String, usize)>>,
            calls: Mutex<usize>,
        }
        impl Transport for Recorder {
            fn hop(
                &self,
                url: &str,
                headers: &[(String, String)],
                _limits: Limits,
            ) -> Result<Step, Error> {
                let mut calls = self.calls.lock().unwrap();
                let i = *calls;
                *calls += 1;
                self.seen
                    .lock()
                    .unwrap()
                    .push((url.to_string(), headers.len()));
                if i < self.next.len() {
                    return Ok(Step {
                        response: None,
                        redirect: Some(self.next[i].clone()),
                    });
                }
                Ok(Step {
                    response: Some(Response {
                        url: url.to_string(),
                        status: 200,
                        content_type: "text/plain".into(),
                        body: b"ok".to_vec(),
                        truncated: false,
                    }),
                    redirect: None,
                })
            }
        }
        let headers = vec![("X-Subscription-Token".to_string(), "fixture-secret".to_string())];
        for (next, kept) in [
            ("https://other.example/path", false),
            ("http://api.example/path", false),
            ("https://api.example:8443/path", false),
            ("https://API.EXAMPLE:443/path", true),
        ] {
            let rec = std::sync::Arc::new(Recorder {
                next: vec![next.to_string()],
                seen: Mutex::new(Vec::new()),
                calls: Mutex::new(0),
            });
            let c = Client::with_transport("fixture", rec.clone());
            let r = c.get("https://api.example/search", &headers, Limits::default()).unwrap();
            assert_eq!(r.status, 200);
            let seen = rec.seen.lock().unwrap();
            assert_eq!(seen[0].1, 1);
            assert_eq!(seen[1].1, usize::from(kept), "{next}");
        }
        // going away then back does not resend the credentials
        let rec = std::sync::Arc::new(Recorder {
            next: vec![
                "https://other.example/path".into(),
                "https://api.example/back".into(),
            ],
            seen: Mutex::new(Vec::new()),
            calls: Mutex::new(0),
        });
        let c = Client::with_transport("fixture", rec.clone());
        c.get("https://api.example/search", &headers, Limits::default()).unwrap();
        let seen = rec.seen.lock().unwrap();
        assert_eq!(seen[1].1, 0);
        assert_eq!(seen[2].1, 0);
        // too many redirects refuse
        let rec = std::sync::Arc::new(Recorder {
            next: vec!["https://api.example/a".into(); 2],
            seen: Mutex::new(Vec::new()),
            calls: Mutex::new(0),
        });
        let c = Client::with_transport("fixture", rec);
        assert_eq!(
            c.get(
                "https://api.example/search",
                &headers,
                Limits {
                    redirects: 1,
                    ..Limits::default()
                }
            ),
            Err(Error::Redirects)
        );
    }

    #[test]
    fn port_added_an_unschedulable_fetch_or_deadline_refuses_and_leaves_no_worker() {
        // upstream web.zig:603 "security: an unschedulable fetch or deadline refuses and leaves no worker"
        struct Fake {
            fail: Arm,
            scheduled: usize,
            cancelled: usize,
        }
        impl Selector for Fake {
            fn concurrent(&mut self, arm: Arm) -> Result<(), Unavailable> {
                if arm == self.fail {
                    return Err(Unavailable);
                }
                self.scheduled += 1;
                Ok(())
            }
            fn await_first(&mut self) -> Option<Arm> {
                Some(Arm::Done)
            }
            fn cancel(&mut self) -> usize {
                self.cancelled += 1;
                0
            }
        }
        for fail in [Arm::Done, Arm::Timer] {
            let mut fake = Fake {
                fail,
                scheduled: 0,
                cancelled: 0,
            };
            let got = race(&Limits::default(), &mut fake, |_| Ok(()));
            assert_eq!(
                got,
                Err(if fail == Arm::Done {
                    Error::Network
                } else {
                    Error::Timeout
                })
            );
            assert_eq!(fake.scheduled, usize::from(fail == Arm::Timer));
            assert_eq!(fake.cancelled, usize::from(fail == Arm::Timer));
        }
    }

    /// Port-added: malformed URLs and non-https schemes fail as BadUrl.
    #[test]
    fn malformed_and_unsupported_schemes_refuse_bad_url() {
        assert_eq!(check_url("not a url"), Err(Error::BadUrl));
        assert_eq!(check_url("ftp://example.com/"), Err(Error::BadUrl));
        assert_eq!(check_url("https:///nohost"), Err(Error::BadUrl));
    }
}
