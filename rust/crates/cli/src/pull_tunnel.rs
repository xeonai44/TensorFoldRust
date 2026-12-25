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

/// The most reply-head bytes a CONNECT handshake buffers (port-added).
pub const MAX_HEADER_BYTES: usize = 16 << 10;

/// The byte stream a CONNECT handshake runs over (port-added).
pub trait Stream {
    /// Writes all of `bytes`.
    ///
    /// # Errors
    /// The stream's write failure.
    fn write_all(&mut self, bytes: &[u8]) -> Result<(), Error>;
    /// Reads some bytes into `buf`; 0 means the peer closed.
    ///
    /// # Errors
    /// The stream's read failure (including a stall timeout).
    fn read(&mut self, buf: &mut [u8]) -> Result<usize, Error>;
    /// Bytes already buffered past the reply head; upstream rejects any
    /// because nothing should arrive before the client speaks TLS.
    fn buffered(&self) -> usize {
        0
    }
}

/// Sends the CONNECT request over `stream` and parses the reply status.
///
/// Port-added (the transport-independent half of `pull_tunnel.zig:50
/// fn handshake`, which Zig ties to its `std.Io` stream).
///
/// # Errors
/// [`Error::WriteFailed`] on a write failure, [`Error::Timeout`] or the
/// stream error on a read failure, [`Error::ProxyClosed`] on truncation,
/// [`Error::BadProxyReply`] on a malformed head, oversized head or bytes
/// past the headers.
pub fn open_with<S: Stream + ?Sized>(
    stream: &mut S,
    host: &str,
    port: u16,
    proxy_auth: Option<&str>,
) -> Result<u16, Error> {
    let request = handshake_request(host, port, proxy_auth);
    stream
        .write_all(request.as_bytes())
        .map_err(|_| Error::WriteFailed)?;
    let mut reply = Vec::new();
    let mut byte = [0u8; 1];
    loop {
        match stream.read(&mut byte) {
            Ok(0) => return Err(Error::ProxyClosed),
            Ok(_) => {
                reply.push(byte[0]);
                if reply.ends_with(b"\r\n\r\n") {
                    break;
                }
                if reply.len() > MAX_HEADER_BYTES {
                    return Err(Error::BadProxyReply);
                }
            }
            Err(e) => return Err(e),
        }
    }
    if stream.buffered() != 0 {
        return Err(Error::BadProxyReply);
    }
    handshake_status(&reply)
}

/// The proxy a tunnel is through, from the route settings.
///
/// Upstream: `pull_tunnel.zig:11  pub fn open`'s `t.proxy`.
#[must_use]
pub fn proxy_target(t: &crate::pull_route::Tunnel) -> &Proxy {
    // Tunnel carries the proxy in the route module's shape.
    &t.proxy
}

/// Records the route failure a failed handshake met (proxy host and reason,
/// never credentials).
///
/// Port-added: the `route.fail` calls in `pull_tunnel.zig:11  pub fn open`.
pub fn record_handshake_failure(t: &crate::pull_route::Tunnel, err: Error) {
    let failure = match err {
        Error::Timeout => crate::pull_route::Failure::ProxySilent(t.proxy.clone()),
        _ => crate::pull_route::Failure::ProxyUnreachable {
            proxy: t.proxy.clone(),
            err: err.to_string(),
        },
    };
    crate::pull_route::fail(failure);
}

/// Records a non-2xx CONNECT status on the route table; returns whether the
/// caller should treat it as `AccessDenied` (407) rather than refused.
///
/// Port-added: mirrors `pull_tunnel.zig`'s status branch.
pub fn record_status_failure(t: &crate::pull_route::Tunnel, status: u16) -> bool {
    crate::pull_route::fail(crate::pull_route::Failure::ProxyStatus {
        proxy: t.proxy.clone(),
        status,
    });
    status == 407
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

    struct FakeStream {
        written: Vec<u8>,
        reply: Vec<u8>,
        pos: usize,
        buffered: usize,
        write_error: bool,
        read_timeout: bool,
        chunk: usize,
    }

    impl FakeStream {
        fn new(reply: &[u8]) -> FakeStream {
            FakeStream {
                written: Vec::new(),
                reply: reply.to_vec(),
                pos: 0,
                buffered: 0,
                write_error: false,
                read_timeout: false,
                chunk: 1,
            }
        }
    }

    impl Stream for FakeStream {
        fn write_all(&mut self, bytes: &[u8]) -> Result<(), Error> {
            if self.write_error {
                return Err(Error::WriteFailed);
            }
            self.written.extend_from_slice(bytes);
            Ok(())
        }
        fn read(&mut self, buf: &mut [u8]) -> Result<usize, Error> {
            if self.read_timeout {
                return Err(Error::Timeout);
            }
            if self.pos >= self.reply.len() || buf.is_empty() {
                return Ok(0);
            }
            let n = self.chunk.min(buf.len()).min(self.reply.len() - self.pos);
            buf[..n].copy_from_slice(&self.reply[self.pos..self.pos + n]);
            self.pos += n;
            Ok(n)
        }
        fn buffered(&self) -> usize {
            self.buffered
        }
    }

    /// Port-added: the handshake runs over an abstract stream, forwards proxy
    /// credentials and reports status/timeout/truncation refusals.
    #[test]
    fn the_connect_handshake_runs_over_an_abstract_stream() {
        let mut ok = FakeStream::new(b"HTTP/1.1 200 Connection established\r\nX: y\r\n\r\n");
        assert_eq!(
            open_with(&mut ok, "hub.test", 443, Some("Basic YW5hOnMzY3JldA==")),
            Ok(200)
        );
        assert_eq!(
            String::from_utf8(ok.written.clone()).unwrap(),
            "CONNECT hub.test:443 HTTP/1.1\r\nHost: hub.test:443\r\nProxy-Authorization: Basic YW5hOnMzY3JldA==\r\n\r\n"
        );

        let mut auth = FakeStream::new(b"HTTP/1.1 407 Proxy Authentication Required\r\n\r\n");
        assert_eq!(open_with(&mut auth, "hub.test", 443, None), Ok(407));

        let mut closed = FakeStream::new(b"HTTP/1.1 200 OK\r\n");
        assert_eq!(open_with(&mut closed, "hub.test", 443, None), Err(Error::ProxyClosed));

        let mut extra = FakeStream::new(b"HTTP/1.1 200 OK\r\n\r\n");
        extra.buffered = 1;
        assert_eq!(open_with(&mut extra, "hub.test", 443, None), Err(Error::BadProxyReply));

        let mut garbage = FakeStream::new(b"nope\r\n\r\n");
        assert_eq!(open_with(&mut garbage, "hub.test", 443, None), Err(Error::BadProxyReply));

        let mut write_fail = FakeStream::new(b"");
        write_fail.write_error = true;
        assert_eq!(
            open_with(&mut write_fail, "hub.test", 443, None),
            Err(Error::WriteFailed)
        );

        let mut timeout = FakeStream::new(b"");
        timeout.read_timeout = true;
        assert_eq!(open_with(&mut timeout, "hub.test", 443, None), Err(Error::Timeout));

        let mut huge = FakeStream {
            reply: vec![b'A'; MAX_HEADER_BYTES + 2],
            ..FakeStream::new(b"")
        };
        huge.chunk = MAX_HEADER_BYTES + 2;
        assert_eq!(open_with(&mut huge, "h", 1, None), Err(Error::BadProxyReply));
    }
}
