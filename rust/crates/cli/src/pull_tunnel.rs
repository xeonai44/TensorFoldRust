//! A CONNECT tunnel through an http:// proxy, opened below std's HTTP and TLS
//! so both run through it unchanged.
//!
//! Port of `zig/src/cli/pull_tunnel.zig` (87 lines): the request formatting
//! and reply parsing helpers the socket stack would carry, with ureq handling
//! the actual tunnel where available.

use crate::pull_route::Proxy;

/// Why a proxy handshake failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadProxyReply,
    ProxyClosed,
    Timeout,
    WriteFailed,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadProxyReply => "BadProxyReply",
            Error::ProxyClosed => "ProxyClosed",
            Error::Timeout => "Timeout",
            Error::WriteFailed => "WriteFailed",
        })
    }
}

impl std::error::Error for Error {}

impl Error {
    /// Upstream: `pull_tunnel.zig:64  fn readError`.
    #[must_use]
    pub fn read_error(timed_out: bool) -> Error {
        if timed_out {
            Error::Timeout
        } else {
            Error::ProxyClosed
        }
    }
}

/// The proxy endpoint a CONNECT line names, the IPv6 form in brackets.
///
/// Upstream: `pull_tunnel.zig:50  fn handshake`'s host formatting.
#[must_use]
pub fn authority(host: &str, port: u16) -> String {
    let v6 = host.contains(':');
    let (open, close) = if v6 { ("[", "]") } else { ("", "") };
    format!("{open}{host}{close}:{port}")
}

/// The CONNECT request handshake sends, with Proxy-Authorization when the
/// proxy URL has credentials.
///
/// Upstream: `pull_tunnel.zig:50  fn handshake`.
#[must_use]
pub fn handshake_request(host: &str, port: u16, proxy_auth: Option<&str>) -> String {
    let a = authority(host, port);
    let mut out = format!("CONNECT {a} HTTP/1.1\r\nHost: {a}\r\n");
    if let Some(v) = proxy_auth {
        out.push_str(&format!("Proxy-Authorization: {v}\r\n"));
    }
    out.push_str("\r\n");
    out
}

/// Parses the proxy's reply head: `HTTP/1.x NNN ...` then headers up to the
/// first blank line, nothing buffered past it. Returns the status.
///
/// Upstream: `pull_tunnel.zig:50  fn handshake`.
///
/// # Errors
/// [`Error::BadProxyReply`] for a malformed status line, non-HTTP reply or
/// bytes past the headers; [`Error::ProxyClosed`] for a truncated reply.
pub fn handshake_status(reply: &[u8]) -> Result<u16, Error> {
    let find = |hay: &[u8], needle: &[u8]| {
        hay.windows(needle.len()).position(|w| w == needle)
    };
    let end = find(reply, b"\r\n\r\n").ok_or(Error::ProxyClosed)?;
    if end + 4 != reply.len() {
        return Err(Error::BadProxyReply); // nothing comes before the client speaks
    }
    let head = &reply[..end];
    let first_end = find(head, b"\r\n").unwrap_or(head.len());
    let first = &head[..first_end];
    if first.len() < 12 || !first.starts_with(b"HTTP/1.") {
        return Err(Error::BadProxyReply);
    }
    let status = std::str::from_utf8(&first[9..12])
        .ok()
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or(Error::BadProxyReply)?;
    Ok(status)
}

/// The proxy a tunnel is through, from the route settings.
///
/// Upstream: `pull_tunnel.zig:11  pub fn open`'s `t.proxy`.
#[must_use]
pub fn proxy_target(t: &crate::pull_route::Tunnel) -> &Proxy {
    // Tunnel carries the proxy in the route module's shape.
    &t.proxy
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The CONNECT line names IPv6 in brackets and forwards proxy credentials.
    #[test]
    fn the_connect_request_names_ipv6_in_brackets_and_forwards_proxy_credentials() {
        assert_eq!(
            handshake_request("127.0.0.1", 8080, None),
            "CONNECT 127.0.0.1:8080 HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n\r\n"
        );
        assert_eq!(
            handshake_request("fd00::1", 443, Some("Basic abc")),
            "CONNECT [fd00::1]:443 HTTP/1.1\r\nHost: [fd00::1]:443\r\nProxy-Authorization: Basic abc\r\n\r\n"
        );
    }

    /// The reply's status parses and buffered bytes past the headers refuse.
    #[test]
    fn the_reply_status_parses_and_bytes_past_the_headers_refuse() {
        assert_eq!(
            handshake_status(b"HTTP/1.1 200 Connection established\r\n\r\n"),
            Ok(200)
        );
        assert_eq!(
            handshake_status(b"HTTP/1.0 407 Proxy Authentication Required\r\nX: y\r\n\r\n"),
            Ok(407)
        );
        assert_eq!(
            handshake_status(b"HTTP/1.1 200 OK\r\n\r\nextra"),
            Err(Error::BadProxyReply)
        );
        assert_eq!(
            handshake_status(b"garbage\r\n\r\n"),
            Err(Error::BadProxyReply)
        );
        assert_eq!(handshake_status(b"HTTP/1.1 200 OK\r\n"), Err(Error::ProxyClosed));
        assert_eq!(Error::read_error(true), Error::Timeout);
        assert_eq!(Error::read_error(false), Error::ProxyClosed);
    }
}
