//! Pull's routes: the proxy each hub or storage host goes through (proxy
//! variables, NO_PROXY), and its timeouts.
//!
//! Port of `zig/src/cli/pull_route.zig` (326 lines). The Zig globals become
//! mutex-guarded process state; the socket layer's hooks are kept as plain
//! records for callers and tests.

use std::collections::HashMap;
use std::io::Write;
use std::net::{IpAddr, Ipv6Addr};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// An http:// proxy from one variable; `auth` (Basic credentials) is sent to
/// the proxy and never shown.
///
/// Upstream: `pull_route.zig:5  pub const Proxy`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Proxy {
    pub host: String,
    pub port: u16,
    pub auth: Option<String>,
    pub from: String,
}

impl Proxy {
    /// scheme://host:port and the variable it came from, without credentials.
    ///
    /// Upstream: `pull_route.zig:12  pub fn format`.
    pub fn format(&self, w: &mut dyn Write) -> std::io::Result<()> {
        let v6 = self.host.contains(':');
        write!(
            w,
            "http://{}{}{}:{} (from {})",
            if v6 { "[" } else { "" },
            self.host,
            if v6 { "]" } else { "" },
            self.port,
            self.from
        )
    }
}

/// Upstream: `pull_route.zig:19  pub const Settings`.
#[derive(Clone, Debug)]
pub struct Settings {
    pub http: Option<Proxy>,
    pub https: Option<Proxy>,
    pub no_proxy: String,
    pub connect_s: u32,
    pub stall_s: u32,
    /// A socks or https:// proxy pull cannot use: it connects directly, as
    /// before proxies.
    pub skipped: String,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            http: None,
            https: None,
            no_proxy: String::new(),
            connect_s: 30,
            stall_s: 60,
            skipped: String::new(),
        }
    }
}

pub const CONNECT_NAME: &str = "TENSORFOLD_PULL_CONNECT_SECONDS";
pub const STALL_NAME: &str = "TENSORFOLD_PULL_STALL_SECONDS";

/// Upstream: `pull_route.zig:33  pub var settings`.
fn settings_cell() -> &'static Mutex<Settings> {
    static CELL: OnceLock<Mutex<Settings>> = OnceLock::new();
    CELL.get_or_init(|| Mutex::new(Settings::default()))
}

/// Why `configure` refused, naming the variable only: its value may carry
/// credentials.
///
/// Upstream: `pull_route.zig:36  pub var refused`.
fn refused_cell() -> &'static Mutex<String> {
    static CELL: OnceLock<Mutex<String>> = OnceLock::new();
    CELL.get_or_init(|| Mutex::new(String::new()))
}

fn lock<T>(m: &'static Mutex<T>) -> std::sync::MutexGuard<'static, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The settings `configure` last installed.
#[must_use]
pub fn settings() -> Settings {
    lock(settings_cell()).clone()
}

/// Install settings (tests and `configure`).
pub fn set_settings(s: Settings) {
    *lock(settings_cell()) = s;
}

/// The variable a `configure` refusal names.
#[must_use]
pub fn refused() -> String {
    lock(refused_cell()).clone()
}

/// Why `from_env` or `configure` refused.
///
/// Upstream: `pull_route.zig:38  error{InvalidEnvironment, ProxyScheme, ProxyUrl}`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidEnvironment,
    ProxyScheme,
    ProxyUrl,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::InvalidEnvironment => "InvalidEnvironment",
            Error::ProxyScheme => "ProxyScheme",
            Error::ProxyUrl => "ProxyUrl",
        })
    }
}

impl std::error::Error for Error {}

pub type EnvMap = HashMap<String, String>;

/// Reads the proxy variables (lower case first, as curl does), NO_PROXY and
/// the two pull timeouts.
///
/// Upstream: `pull_route.zig:40  pub fn configure`.
///
/// # Errors
/// The same refusals as [`from_env`].
pub fn configure(env: Option<&EnvMap>) -> Result<(), Error> {
    let s = from_env(env)?;
    set_settings(s);
    Ok(())
}

fn get<'a>(env: Option<&'a EnvMap>, names: &[&'static str]) -> Option<(&'static str, &'a str)> {
    let m = env?;
    for name in names {
        if let Some(v) = m.get(*name) {
            if !v.trim_matches(|c| c == ' ' || c == '\t').is_empty() {
                return Some((name, v));
            }
        }
    }
    None
}

fn timeout(env: Option<&EnvMap>, name: &str, default: u32) -> Result<u32, Error> {
    let Some(raw) = env.and_then(|m| m.get(name)) else {
        return Ok(default);
    };
    let text = raw.trim_matches(|c| c == ' ' || c == '\t');
    if text.is_empty() {
        return Err(Error::InvalidEnvironment);
    }
    text.parse::<u32>()
        .ok()
        .filter(|&n| n >= 1)
        .ok_or(Error::InvalidEnvironment)
}

/// Upstream: `pull_route.zig:45  pub fn fromEnv`.
///
/// # Errors
/// A malformed timeout or proxy URL, or a proxy against the variable named.
pub fn from_env(env: Option<&EnvMap>) -> Result<Settings, Error> {
    *lock(refused_cell()) = String::new();
    let mut s = Settings::default();
    if let Some((from, value)) = get(env, &["https_proxy", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"]) {
        s.https = usable(&mut s, from, value)?;
    }
    if let Some((from, value)) = get(env, &["http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY"]) {
        s.http = usable(&mut s, from, value)?;
    }
    if let Some((_, value)) = get(env, &["no_proxy", "NO_PROXY"]) {
        s.no_proxy = value.to_string();
    }
    match timeout(env, CONNECT_NAME, 30) {
        Ok(v) => s.connect_s = v,
        Err(e) => {
            *lock(refused_cell()) = CONNECT_NAME.to_string();
            return Err(e);
        }
    }
    match timeout(env, STALL_NAME, 60) {
        Ok(v) => s.stall_s = v,
        Err(e) => {
            *lock(refused_cell()) = STALL_NAME.to_string();
            return Err(e);
        }
    }
    Ok(s)
}

/// Reads the process environment's proxy and timeout variables.
#[must_use]
pub fn process_env() -> EnvMap {
    let mut m = EnvMap::new();
    for name in [
        "https_proxy",
        "HTTPS_PROXY",
        "http_proxy",
        "HTTP_PROXY",
        "all_proxy",
        "ALL_PROXY",
        "no_proxy",
        "NO_PROXY",
        CONNECT_NAME,
        STALL_NAME,
    ] {
        if let Ok(v) = std::env::var(name) {
            m.insert(name.to_string(), v);
        }
    }
    m
}

/// A socks or https:// proxy is skipped, not refused: 1.3.3 and earlier
/// ignored every proxy.
fn usable(s: &mut Settings, from: &str, value: &str) -> Result<Option<Proxy>, Error> {
    match parse(from, value) {
        Ok(p) => Ok(Some(p)),
        Err(Error::ProxyScheme) => {
            *lock(refused_cell()) = String::new();
            s.skipped = from.to_string();
            Ok(None)
        }
        Err(e) => {
            *lock(refused_cell()) = from.to_string();
            Err(e)
        }
    }
}

/// http://[user[:password]@]host[:port] or host[:port]; port 80 when none is
/// given, as Python's requests does.
fn parse(from: &str, value: &str) -> Result<Proxy, Error> {
    let text = value.trim_matches(|c| c == ' ' || c == '\t' || c == '/');
    let full = if text.contains("://") {
        text.to_string()
    } else {
        format!("http://{text}")
    };
    let Some((scheme, rest)) = full.split_once("://") else {
        return Err(Error::ProxyUrl);
    };
    if !scheme.eq_ignore_ascii_case("http") {
        return Err(Error::ProxyScheme);
    }
    // Authority up to the first path/query/fragment delimiter.
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    let (userinfo, hostport) = match authority.rsplit_once('@') {
        Some((u, h)) => (Some(u), h),
        None => (None, authority),
    };
    let (host, port) = if let Some(inner) = hostport.strip_prefix('[') {
        let Some(end) = inner.find(']') else {
            return Err(Error::ProxyUrl);
        };
        let host = &inner[..end];
        let after = &inner[end + 1..];
        let port = if after.is_empty() {
            80
        } else if let Some(p) = after.strip_prefix(':') {
            p.parse::<u16>().map_err(|_| Error::ProxyUrl)?
        } else {
            return Err(Error::ProxyUrl);
        };
        (host, port)
    } else {
        match hostport.rsplit_once(':') {
            Some((h, p)) if !h.contains(':') => (
                h,
                p.parse::<u16>().map_err(|_| Error::ProxyUrl)?,
            ),
            Some(_) => return Err(Error::ProxyUrl),
            None => (hostport, 80),
        }
    };
    if host.is_empty()
        || !host
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_' | b':'))
    {
        return Err(Error::ProxyUrl);
    }
    let auth = userinfo.map(|u| {
        format!("Basic {}", base64_encode(u.as_bytes()))
    });
    Ok(Proxy {
        host: host.to_string(),
        port,
        auth,
        from: from.to_string(),
    })
}

fn base64_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] =
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for chunk in bytes.chunks(3) {
        let b = [
            chunk[0],
            *chunk.get(1).unwrap_or(&0),
            *chunk.get(2).unwrap_or(&0),
        ];
        out.push(TABLE[(b[0] >> 2) as usize] as char);
        out.push(TABLE[(((b[0] & 3) << 4) | (b[1] >> 4)) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[(((b[1] & 15) << 2) | (b[2] >> 6)) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(b[2] & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

/// The one-line explanation of a `configure` refusal; it names the variable,
/// never its value.
///
/// Upstream: `pull_route.zig:133  pub fn refusal`.
///
/// # Errors
/// The writer's error.
pub fn refusal(w: &mut dyn Write, err: Error) -> std::io::Result<()> {
    let refused = refused();
    match err {
        Error::ProxyScheme => write!(
            w,
            "{refused} names a proxy pull cannot use: only http:// proxies (an https:// or socks proxy is not supported)"
        ),
        Error::InvalidEnvironment => {
            write!(w, "{refused} must be whole seconds from 1 to 4294967295")
        }
        Error::ProxyUrl => write!(
            w,
            "{refused} is not a proxy URL pull can read (http://[user:password@]host[:port])"
        ),
    }
}

/// NO_PROXY sends `host:port` direct on "*", an exact host, a suffix
/// (.x.org, *.x.org, x.org) or any with :port.
///
/// Upstream: `pull_route.zig:142  pub fn bypass`.
#[must_use]
pub fn bypass(list: &str, host: &str, port: u16) -> bool {
    let candidate = host.strip_suffix('.').unwrap_or(host);
    for raw in list.split([',', ' ', '\t']) {
        if raw.is_empty() {
            continue;
        }
        if raw == "*" {
            return true;
        }
        let mut e = raw;
        let mut want: Option<u16> = None;
        if let Some(i) = e.rfind(':') {
            let bytes = e.as_bytes();
            let bracketed = bytes.first() == Some(&b'[') && i > 0 && bytes[i - 1] == b']';
            if bracketed || e.matches(':').count() == 1 {
                match e[i + 1..].parse::<u16>() {
                    Ok(p) => {
                        want = Some(p);
                        e = &e[..i];
                    }
                    Err(_) => continue,
                }
            }
        }
        if e.len() > 1 && e.starts_with('[') && e.ends_with(']') {
            e = &e[1..e.len() - 1];
        }
        if let Some(p) = want {
            if p != port {
                continue;
            }
        }
        if e.starts_with("*.") {
            e = &e[1..];
        }
        if let Some(rest) = e.strip_suffix('.') {
            e = &e[..rest.len()];
        }
        if e.is_empty() {
            continue;
        }
        if let Some(rest) = e.strip_prefix('.') {
            if candidate.len() >= e.len()
                && candidate[candidate.len() - e.len()..].eq_ignore_ascii_case(e)
            {
                return true;
            }
            if candidate.eq_ignore_ascii_case(rest) {
                return true;
            }
            continue;
        }
        if candidate.eq_ignore_ascii_case(e) {
            return true;
        }
        if candidate.len() > e.len()
            && candidate[candidate.len() - e.len()..].eq_ignore_ascii_case(e)
            && candidate.as_bytes()[candidate.len() - e.len() - 1] == b'.'
        {
            return true;
        }
    }
    false
}

/// The proxy a request to `scheme://host:port` takes, or None to go direct.
///
/// Upstream: `pull_route.zig:169  pub fn pick`.
#[must_use]
pub fn pick(s: &Settings, tls: bool, host: &str, port: u16) -> Option<Proxy> {
    let p = if tls { &s.https } else { &s.http }.as_ref()?;
    if bypass(&s.no_proxy, host, port) {
        None
    } else {
        Some(p.clone())
    }
}

/// One host's route and the absolute deadline shared by its lookup and every
/// TCP attempt.
#[derive(Clone, Debug)]
struct HostRoute {
    host: String,
    port: u16,
    proxy: Option<Proxy>,
    deadline: Option<Instant>,
}

struct RouteState {
    routes: Vec<HostRoute>,
    addresses: Vec<(IpAddr, u16, Instant)>,
    address_next: usize,
    failure: Failure,
}

impl Default for RouteState {
    fn default() -> Self {
        RouteState {
            routes: Vec::new(),
            addresses: Vec::new(),
            address_next: 0,
            failure: Failure::None,
        }
    }
}

fn state() -> &'static Mutex<RouteState> {
    static CELL: OnceLock<Mutex<RouteState>> = OnceLock::new();
    CELL.get_or_init(|| Mutex::new(RouteState::default()))
}

/// Records the route of `uri`'s host and port before a request to it, so each
/// redirect hop takes its own.
///
/// Upstream: `pull_route.zig:189  pub fn note`.
///
/// # Errors
/// More than 64 distinct hosts.
pub fn note(tls: bool, host: &str, port: u16) -> Result<(), TooManyHosts> {
    let s = settings();
    let proxy = pick(&s, tls, host, port);
    let deadline = Instant::now() + Duration::from_secs(u64::from(s.connect_s));
    let mut st = lock(state());
    if let Some(r) = st
        .routes
        .iter_mut()
        .find(|r| r.port == port && r.host.eq_ignore_ascii_case(host))
    {
        r.proxy = proxy;
        r.deadline = Some(deadline);
        return Ok(());
    }
    if st.routes.len() == 64 {
        return Err(TooManyHosts);
    }
    st.routes.push(HostRoute {
        host: host.to_string(),
        port,
        proxy,
        deadline: Some(deadline),
    });
    Ok(())
}

/// Upstream: `pull_route.zig:210  error{TooManyHosts}`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TooManyHosts;

impl std::fmt::Display for TooManyHosts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("TooManyHosts")
    }
}

impl std::error::Error for TooManyHosts {}

/// Upstream: `pull_route.zig:210  pub fn hostDeadline`.
#[must_use]
pub fn host_deadline(host: &str, port: u16) -> Option<Instant> {
    let st = lock(state());
    st.routes
        .iter()
        .find(|r| r.port == port && r.host.eq_ignore_ascii_case(host))
        .and_then(|r| r.deadline)
}

/// 100::/64 is a discard-only prefix (RFC 6666): no real host has these
/// addresses.
const MARKER: [u8; 12] = [0x01, 0x00, 0, 0, 0, 0, 0, 0, b't', b'f', b'p', b'r'];

/// The stand-in address a lookup of a proxied `host:port` returns, or None to
/// resolve it as usual.
///
/// Upstream: `pull_route.zig:225  pub fn standIn`.
#[must_use]
pub fn stand_in(host: &str, port: u16) -> Option<(IpAddr, u16)> {
    let st = lock(state());
    let i = st
        .routes
        .iter()
        .position(|r| r.port == port && r.host.eq_ignore_ascii_case(host))?;
    st.routes[i].proxy.as_ref()?;
    let mut bytes = [0u8; 16];
    bytes[..12].copy_from_slice(&MARKER);
    bytes[12..].copy_from_slice(&(i as u32).to_be_bytes());
    Some((IpAddr::V6(Ipv6Addr::from(bytes)), port))
}

/// The tunnel a stand-in address stands for.
#[derive(Clone, Debug)]
pub struct Tunnel {
    pub host: String,
    pub port: u16,
    pub proxy: Proxy,
    pub deadline: Option<Instant>,
}

/// Upstream: `pull_route.zig:240  pub fn tunnelOf`.
#[must_use]
pub fn tunnel_of(address: IpAddr, _port: u16) -> Option<Tunnel> {
    let IpAddr::V6(v6) = address else { return None };
    let bytes = v6.octets();
    if bytes[..12] != MARKER {
        return None;
    }
    let i = u32::from_be_bytes(bytes[12..].try_into().expect("4 bytes")) as usize;
    let st = lock(state());
    let r = st.routes.get(i)?;
    let proxy = r.proxy.clone()?;
    Some(Tunnel {
        host: r.host.clone(),
        port: r.port,
        proxy,
        deadline: r.deadline,
    })
}

/// Carries a name's deadline to each resolved address; when full, the oldest
/// goes (its connect gets a fresh deadline).
///
/// Upstream: `pull_route.zig:268  pub fn rememberAddress`.
///
/// # Errors
/// Never in the port (the table rotates); kept for the upstream signature.
pub fn remember_address(address: IpAddr, port: u16, deadline: Instant) -> Result<(), TooManyHosts> {
    let mut st = lock(state());
    if let Some(a) = st
        .addresses
        .iter_mut()
        .find(|a| a.0 == address && a.1 == port)
    {
        a.2 = deadline;
        return Ok(());
    }
    if st.addresses.len() < 64 {
        st.addresses.push((address, port, deadline));
        return Ok(());
    }
    let next = st.address_next;
    st.addresses[next] = (address, port, deadline);
    st.address_next = (next + 1) % 64;
    Ok(())
}

/// Upstream: `pull_route.zig:285  pub fn addressDeadline`.
#[must_use]
pub fn address_deadline(address: IpAddr, port: u16) -> Option<Instant> {
    let st = lock(state());
    st.addresses
        .iter()
        .find(|a| a.0 == address && a.1 == port)
        .map(|a| a.2)
}

/// Counts a socket read that saw no bytes within the stall timeout.
///
/// Upstream: `pull_route.zig:294  pub fn stalled`.
pub fn stalled() {
    static COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Upstream: `pull_route.zig:298  pub fn stalls`.
#[must_use]
pub fn stalls() -> u64 {
    static COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    COUNT.load(std::sync::atomic::Ordering::Relaxed)
}

/// What the last failed connect met, for the message pull prints instead of
/// waiting silently.
///
/// Upstream: `pull_route.zig:303  pub const Failure`.
#[derive(Clone, Debug)]
pub enum Failure {
    None,
    ConnectTimeout(Option<Proxy>),
    ProxyUnreachable { proxy: Proxy, err: String },
    ProxyStatus { proxy: Proxy, status: u16 },
    ProxySilent(Proxy),
}

/// Upstream: `pull_route.zig:311  pub fn fail`.
pub fn fail(f: Failure) {
    lock(state()).failure = f;
}

/// Upstream: `pull_route.zig:317  pub fn lastFailure`.
#[must_use]
pub fn last_failure() -> Failure {
    lock(state()).failure.clone()
}

/// Upstream: `pull_route.zig:324  pub fn reset`.
pub fn reset() {
    fail(Failure::None);
}

/// Why the hub is out of reach, from the last failed connect, else `err`;
/// never a credential.
///
/// Upstream: `pull_route.zig:329  pub fn explain`.
///
/// # Errors
/// The writer's error.
pub fn explain(w: &mut dyn Write, err: &dyn std::fmt::Display) -> std::io::Result<()> {
    let s = settings();
    match last_failure() {
        Failure::ConnectTimeout(p) => {
            if let Some(proxy) = p {
                write!(
                    w,
                    "the proxy {} did not accept a connection within {} s ({CONNECT_NAME})",
                    proxy_text(&proxy),
                    s.connect_s
                )
            } else {
                write!(
                    w,
                    "no direct connection within {} s ({CONNECT_NAME}); ",
                    s.connect_s
                )?;
                proxy_in_use(w)
            }
        }
        Failure::ProxyUnreachable { proxy, err } => write!(
            w,
            "the proxy {} is unreachable ({err})",
            proxy_text(&proxy)
        ),
        Failure::ProxyStatus { proxy, status } => {
            if status == 407 {
                write!(
                    w,
                    "the proxy {} wants credentials it did not accept (HTTP 407)",
                    proxy_text(&proxy)
                )
            } else {
                write!(
                    w,
                    "the proxy {} refused the tunnel (HTTP {status})",
                    proxy_text(&proxy)
                )
            }
        }
        Failure::ProxySilent(p) => write!(
            w,
            "the proxy {} did not answer the tunnel request within {} s ({STALL_NAME})",
            proxy_text(&p),
            s.stall_s
        ),
        Failure::None => {
            write!(w, "{err}; ")?;
            proxy_in_use(w)
        }
    }
}

fn proxy_text(p: &Proxy) -> String {
    let v6 = p.host.contains(':');
    format!(
        "http://{}{}{}:{} (from {})",
        if v6 { "[" } else { "" },
        p.host,
        if v6 { "]" } else { "" },
        p.port,
        p.from
    )
}

/// The proxy settings in use, without credentials.
///
/// Upstream: `pull_route.zig:354  pub fn proxyInUse`.
///
/// # Errors
/// The writer's error.
pub fn proxy_in_use(w: &mut dyn Write) -> std::io::Result<()> {
    let s = settings();
    if s.https.is_none() && s.http.is_none() {
        return w.write_all(b"no proxy is set (HTTPS_PROXY, HTTP_PROXY, ALL_PROXY)");
    }
    if let Some(p) = &s.https {
        write!(w, "https through {}", proxy_text(p))?;
    }
    if s.https.is_some() && s.http.is_some() {
        w.write_all(b", ")?;
    }
    if let Some(p) = &s.http {
        write!(w, "http through {}", proxy_text(p))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static SERIAL: AtomicU64 = AtomicU64::new(0);

    /// Route state is process-global, as upstream's globals are: tests that
    /// mutate it take this lock and restore the settings they found.
    struct GlobalLock {
        _guard: std::sync::MutexGuard<'static, ()>,
    }

    fn global() -> GlobalLock {
        static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
        let _ = SERIAL.fetch_add(1, Ordering::Relaxed);
        let guard = LOCK
            .get_or_init(|| Mutex::new(()))
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        GlobalLock { _guard: guard }
    }

    fn env(pairs: &[(&str, &str)]) -> EnvMap {
        pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect()
    }

    /// Upstream: `pull_route_test.zig:10  test "pull proxy: repeated configure failures name the current timeout or proxy variable"`.
    #[test]
    fn pull_proxy_repeated_configure_failures_name_the_current_timeout_or_proxy_variable() {
        let _g = global();
        for name in [
            "http_proxy",
            "HTTP_PROXY",
            "https_proxy",
            "HTTPS_PROXY",
            "all_proxy",
            "ALL_PROXY",
            STALL_NAME,
        ] {
            let first = env(&[(CONNECT_NAME, "0")]);
            assert_eq!(configure(Some(&first)), Err(Error::InvalidEnvironment));
            assert_eq!(refused(), CONNECT_NAME);
            let timeout = name == STALL_NAME;
            let second = env(&[(
                name,
                if timeout { "0" } else { "http://user:secret@[bad" },
            )]);
            assert_eq!(
                configure(Some(&second)),
                Err(if timeout {
                    Error::InvalidEnvironment
                } else {
                    Error::ProxyUrl
                })
            );
            assert!(name.eq_ignore_ascii_case(&refused()));
            let mut out = Vec::new();
            refusal(
                &mut out,
                if timeout {
                    Error::InvalidEnvironment
                } else {
                    Error::ProxyUrl
                },
            )
            .unwrap();
            let text = String::from_utf8(out).unwrap();
            assert!(text.to_ascii_lowercase().starts_with(&name.to_ascii_lowercase()));
            assert!(!text.contains("secret"));
        }
        set_settings(Settings::default());
    }

    /// Upstream: `pull_route_test.zig:33  test "pull proxy: successful configure clears a preceding refusal even without a proxy"`.
    #[test]
    fn pull_proxy_successful_configure_clears_a_preceding_refusal_even_without_a_proxy() {
        let _g = global();
        let invalid = env(&[(STALL_NAME, "bad")]);
        let empty = env(&[]);
        let skipped = env(&[("HTTPS_PROXY", "socks5://proxy.example:1080")]);
        let valid = env(&[("HTTP_PROXY", "http://proxy.example:3128")]);
        for next in [None, Some(&empty), Some(&skipped), Some(&valid)] {
            assert_eq!(configure(Some(&invalid)), Err(Error::InvalidEnvironment));
            assert_eq!(refused(), STALL_NAME);
            configure(next).unwrap();
            assert_eq!(refused(), "");
        }
        let s = settings();
        assert_eq!(s.connect_s, 30);
        assert_eq!(s.stall_s, 60);
        assert_eq!(s.http.unwrap().port, 3128);
        set_settings(Settings::default());
    }

    /// Upstream: `pull_route_test.zig:55  test "pull proxy: every proxy parse allocation failure names the variable before or after credentials"`.
    ///
    /// The port has no injectable allocator; the same malformed URLs are
    /// checked instead, including ones with credentials before the bad part.
    #[test]
    fn pull_proxy_invalid_urls_name_the_variable_before_or_after_credentials() {
        let _g = global();
        for name in [
            "http_proxy",
            "HTTP_PROXY",
            "https_proxy",
            "HTTPS_PROXY",
            "all_proxy",
            "ALL_PROXY",
        ] {
            for value in ["http://[bad", "http://user:secret@[bad", "http://user:secret@)"] {
                let first = env(&[(CONNECT_NAME, "0")]);
                assert_eq!(configure(Some(&first)), Err(Error::InvalidEnvironment));
                let second = env(&[(name, value)]);
                assert_eq!(configure(Some(&second)), Err(Error::ProxyUrl));
                assert!(name.eq_ignore_ascii_case(&refused()));
                let mut out = Vec::new();
                refusal(&mut out, Error::ProxyUrl).unwrap();
                let text = String::from_utf8(out).unwrap();
                assert!(text.to_ascii_lowercase().starts_with(&name.to_ascii_lowercase()));
                assert!(!text.contains("secret"));
            }
        }
        set_settings(Settings::default());
    }

    /// Upstream: `pull_route_test.zig:79  test "pull proxy: each scheme takes its own variable, lower case first, ALL_PROXY last"`.
    #[test]
    fn pull_proxy_each_scheme_takes_its_own_variable_lower_case_first_all_proxy_last() {
        let _g = global();
        let m = env(&[
            ("HTTPS_PROXY", "http://upper:1"),
            ("https_proxy", "lower:2"),
            ("ALL_PROXY", "all.example:3"),
        ]);
        let s = from_env(Some(&m)).unwrap();
        let https = s.https.unwrap();
        assert_eq!(https.host, "lower");
        assert_eq!(https.port, 2);
        assert_eq!(https.from, "https_proxy");
        let http = s.http.unwrap();
        assert_eq!(http.host, "all.example");
        assert_eq!(http.from, if cfg!(windows) { "all_proxy" } else { "ALL_PROXY" });
        assert_eq!(s.connect_s, 30);
        assert_eq!(s.stall_s, 60);
        let none = env(&[]);
        let plain = from_env(Some(&none)).unwrap();
        assert!(plain.http.is_none() && plain.https.is_none());
    }

    /// Upstream: `pull_route_test.zig:96  test "pull proxy: an https request picks HTTPS_PROXY and an http one HTTP_PROXY, hop by hop"`.
    #[test]
    fn pull_proxy_an_https_request_picks_https_proxy_and_an_http_one_http_proxy_hop_by_hop() {
        let m = env(&[
            ("HTTPS_PROXY", "http://secure.example:3128"),
            ("HTTP_PROXY", "http://plain.example:8080"),
            ("NO_PROXY", "localhost"),
        ]);
        let s = from_env(Some(&m)).unwrap();
        assert_eq!(pick(&s, true, "huggingface.co", 443).unwrap().host, "secure.example");
        assert_eq!(
            pick(&s, true, "cas-bridge.xethub.hf.co", 443).unwrap().host,
            "secure.example"
        );
        assert_eq!(pick(&s, false, "huggingface.co", 80).unwrap().host, "plain.example");
        assert!(pick(&s, true, "localhost", 443).is_none());
    }

    /// Upstream: `pull_route_test.zig:113  test "pull proxy: credentials go to the proxy as Basic and never into what pull prints"`.
    #[test]
    fn pull_proxy_credentials_go_to_the_proxy_as_basic_and_never_into_what_pull_prints() {
        let _g = global();
        let m = env(&[("HTTPS_PROXY", "http://ana:s3cret@proxy.example:3128/")]);
        set_settings(from_env(Some(&m)).unwrap());
        let p = settings().https.unwrap();
        assert_eq!(p.auth.as_deref(), Some("Basic YW5hOnMzY3JldA=="));
        let mut out = Vec::new();
        proxy_in_use(&mut out).unwrap();
        let name = if cfg!(windows) { "https_proxy" } else { "HTTPS_PROXY" };
        assert_eq!(
            String::from_utf8(out.clone()).unwrap(),
            format!("https through http://proxy.example:3128 (from {name})")
        );
        fail(Failure::ProxyStatus {
            proxy: p,
            status: 407,
        });
        explain(&mut out, &"AccessDenied").unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(!text.contains("s3cret") && !text.contains("ana"), "{text}");
        reset();
        set_settings(Settings::default());
    }

    /// Upstream: `pull_route_test.zig:133  test "pull proxy: an unusable proxy or timeout names its variable, never the value"`.
    #[test]
    fn pull_proxy_an_unusable_proxy_or_timeout_names_its_variable_never_the_value() {
        let _g = global();
        for (name, value, says) in [
            ("HTTP_PROXY", "http://ana:s3cret@[bad", "is not a proxy URL"),
            (STALL_NAME, "0", "whole seconds"),
        ] {
            let m = env(&[(name, value)]);
            let err = from_env(Some(&m)).unwrap_err();
            let mut out = Vec::new();
            refusal(&mut out, err).unwrap();
            let text = String::from_utf8(out).unwrap();
            assert!(text.to_ascii_lowercase().starts_with(&name.to_ascii_lowercase()));
            assert!(text.contains(says), "{text}");
            assert!(!text.contains("s3cret"));
        }
    }

    /// Upstream: `pull_route_test.zig:151  test "pull proxy: a socks or https:// proxy is skipped by name, never refused (pull connects directly, as 1.3.3 did)"`.
    #[test]
    fn pull_proxy_a_socks_or_https_proxy_is_skipped_by_name_never_refused() {
        for (name, value) in [
            ("HTTPS_PROXY", "socks5://ana:s3cret@proxy.example:1080"),
            ("ALL_PROXY", "https://proxy.example:443"),
        ] {
            let m = env(&[(name, value)]);
            let s = from_env(Some(&m)).unwrap();
            assert!(s.https.is_none());
            assert!(s.skipped.eq_ignore_ascii_case(name));
            assert!(!s.skipped.contains("s3cret"));
        }
        let both = env(&[
            ("HTTPS_PROXY", "socks5://proxy.example:1080"),
            ("HTTP_PROXY", "http://proxy.example:3128"),
        ]);
        let s = from_env(Some(&both)).unwrap();
        assert!(s.https.is_none() && s.http.is_some() && s.http.unwrap().port == 3128);
    }

    /// Upstream: `pull_route_test.zig:166  test "pull proxy: NO_PROXY matches exact hosts, suffixes, * and host:port"`.
    #[test]
    fn pull_proxy_no_proxy_matches_exact_hosts_suffixes_and_host_port() {
        let list = "localhost, .internal.example,*.corp.example  hf.example 10.0.0.7:8080,[::1]:9000";
        for (host, port) in [
            ("localhost", 443),
            ("a.internal.example", 443),
            ("internal.example", 80),
            ("b.corp.example", 443),
            ("hf.example", 443),
            ("cdn.hf.example", 443),
            ("10.0.0.7", 8080),
            ("::1", 9000),
            ("LOCALHOST", 80),
        ] {
            assert!(bypass(list, host, port), "{host}:{port}");
        }
        for (host, port) in [
            ("huggingface.co", 443),
            ("notlocalhost", 443),
            ("xhf.example", 443),
            ("10.0.0.7", 443),
            ("::1", 443),
        ] {
            assert!(!bypass(list, host, port), "{host}:{port}");
        }
        assert!(bypass("*", "huggingface.co", 443));
        assert!(!bypass("", "huggingface.co", 443));
    }

    /// Upstream: `pull_route_test.zig:181  test "pull proxy: NO_PROXY ignores one DNS root dot on candidates and entries"`.
    #[test]
    fn pull_proxy_no_proxy_ignores_one_dns_root_dot_on_candidates_and_entries() {
        let list = "ExAmPle.OrG., .Internal.:443,*.Corp.:8443,node.:9000";
        assert!(bypass(list, "EXAMPLE.ORG.", 80));
        assert!(bypass(list, "cdn.Example.Org.", 80));
        assert!(bypass(list, "branch.internal.", 443));
        assert!(bypass(list, "edge.corp.", 8443));
        assert!(bypass(list, "NODE.", 9000));
        assert!(!bypass(list, "node.", 9001));
        assert!(!bypass(list, "example.org..", 80));
    }

    /// Upstream: `pull_route_test.zig:194  test "pull proxy: the timeouts read their own variables"`.
    #[test]
    fn pull_proxy_the_timeouts_read_their_own_variables() {
        let m = env(&[(CONNECT_NAME, " 5"), (STALL_NAME, "7")]);
        let s = from_env(Some(&m)).unwrap();
        assert_eq!(s.connect_s, 5);
        assert_eq!(s.stall_s, 7);
    }

    /// Upstream: `pull_route_test.zig:203  test "pull route: more distinct addresses than the table holds never fails a pull; the newest keeps its deadline"`.
    #[test]
    fn pull_route_more_distinct_addresses_than_the_table_holds_never_fails_a_pull_the_newest_keeps_its_deadline() {
        let _g = global();
        let deadline = Instant::now();
        for i in 0..200usize {
            let address = IpAddr::from([10, 99, (i / 256) as u8, (i % 256) as u8]);
            remember_address(address, 443, deadline).unwrap();
        }
        let newest = IpAddr::from([10, 99, 0, 199]);
        assert!(address_deadline(newest, 443).is_some());
    }
}
