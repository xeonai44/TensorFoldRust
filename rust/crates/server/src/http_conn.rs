//! One HTTP/1.1 connection as Python's BaseHTTPRequestHandler serves it:
//! bounded heads, keep-alive, error pages, the read budget, and response
//! write hooks.
//!
//! Port of `zig/src/server/http_conn.zig` (599 lines). Upstream owns a raw
//! POSIX socket (`fd`, `poll`, `recvfrom`); this port keeps the connection
//! state machine over safe hooks: [`ReadHooks`] feeds socket bytes and a
//! clock, [`WriteHooks`] receives response bytes, [`GoneHook`] answers the
//! peer-gone probe, and the concrete fd transport is the safe gap (the live
//! server is axum/tokio, ADR-004). Timeouts and header/body limits match
//! upstream byte for byte.

use crate::auth_scope::{Scopes, FULL};
use crate::confidential_output;
use crate::http_admission::Shed;
use crate::http_deadline::{Budget, Policy, Timeout};
use std::fmt;

/// Upstream: `http_conn.zig:10  pub const max_line`.
pub const MAX_LINE: usize = 65536;
/// Upstream: `http_conn.zig:11  pub const max_headers`.
pub const MAX_HEADERS: usize = 100;

/// One request header, stored as the raw bytes read.
///
/// Upstream: `Header` (http_conn.zig:13).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Header {
    pub name: Vec<u8>,
    pub value: Vec<u8>,
}

/// The connection's timeout table.
///
/// Upstream: `Timeouts` (http_conn.zig:15).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Timeouts {
    /// A kept-alive connection waiting for its next request.
    pub idle_ms: i32,
    /// A request whose next bytes stop arriving.
    pub read_ms: i32,
    /// A client that stops reading.
    pub write_ms: i32,
    pub request: Policy,
}

impl Default for Timeouts {
    fn default() -> Self {
        Timeouts {
            idle_ms: 900_000,
            read_ms: 120_000,
            write_ms: 300_000,
            request: Policy::default(),
        }
    }
}

/// Upstream: `http_conn.zig:22  pub const IoError`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IoError {
    Closed,
    Timeout,
}

impl fmt::Display for IoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            IoError::Closed => "Closed",
            IoError::Timeout => "Timeout",
        })
    }
}

impl std::error::Error for IoError {}

impl From<Timeout> for IoError {
    fn from(_: Timeout) -> IoError {
        IoError::Timeout
    }
}

/// The write path's refusal. Upstream: `error{Closed}`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Closed;

impl fmt::Display for Closed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Closed")
    }
}

impl std::error::Error for Closed {}

/// What reading a request head ended with.
///
/// Upstream: `Outcome` (http_conn.zig:25).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Ready,
    Handled,
    Closed,
}

/// Fired once per request at its first final status (>= 200), for the
/// key-labelled request counter.
///
/// Upstream: `StatusHook` (http_conn.zig:28). The connection state is
/// reachable by the implementing hook; the port passes the status code.
pub trait StatusHook: Send {
    fn call(&mut self, code: u16);
}

/// The socket read seam and its clock.
///
/// Upstream: `ReadHooks` (http_conn.zig:33).
pub trait ReadHooks: Send {
    fn now(&self) -> i64;
    fn read(&mut self, buf: &mut [u8], timeout_ms: i32) -> Result<usize, IoError>;
}

/// The response write seam.
///
/// Upstream: `write_hooks` (http_conn.zig:57).
pub trait WriteHooks: Send {
    fn write(&mut self, data: &[u8]) -> Result<(), Closed>;
}

/// A cancellation check that replaces `peerGone`'s socket probe.
///
/// Upstream: `GoneHook` (http_conn.zig:40).
pub trait GoneHook: Send {
    fn gone(&self) -> bool;
}

/// One HTTP/1.1 connection.
///
/// Upstream: `Conn` (http_conn.zig:42).
pub struct Conn {
    /// Upstream `fd`; -1 when no socket is attached (hook-driven connections).
    pub fd: i64,
    pub peer: String,
    pub timeouts: Timeouts,
    pub budget: Budget,
    pub read_hooks: Option<Box<dyn ReadHooks>>,
    /// Asked each second while no request is in progress; true gives the
    /// connection's slot up.
    pub shed: Option<Shed>,
    /// No byte of the next request has arrived yet; set by `read_request`.
    pub awaiting: bool,
    pub write_hooks: Option<Box<dyn WriteHooks>>,
    pub buf: Vec<u8>,
    pub start: usize,
    pub end: usize,
    pub out: Vec<u8>,
    /// Per request, reset by `read_request`.
    pub close: bool,
    pub response_complete: bool,
    pub version: Vec<u8>,
    pub method: Vec<u8>,
    pub path: Vec<u8>,
    pub requestline: String,
    /// The reply id once assigned (chatcmpl-, cmpl-, speech-, images-).
    pub id: Option<String>,
    pub headers: Vec<Header>,
    pub key_label: Option<String>,
    pub cors_vary: bool,
    pub cors_origin: Option<String>,
    pub key_scopes: Scopes,
    pub key_digest: Option<[u8; 32]>,
    pub auth_enabled: bool,
    pub counted: bool,
    pub hook: Option<Box<dyn StatusHook>>,
    pub broken: bool,
    pub quiet_log: bool,
    /// `--confidential`'s per-request access-due marker (the body rewrite
    /// itself rides the axum middleware in confidential_output.zig's port).
    pub hidden_access_due: bool,
    /// Answers `peer_gone` in place of the socket probe.
    pub gone_hook: Option<Box<dyn GoneHook>>,
}

impl Conn {
    /// Upstream: `Conn.init` (http_conn.zig:80).
    pub fn init(peer: &str) -> Conn {
        Conn {
            fd: -1,
            peer: peer.to_string(),
            timeouts: Timeouts::default(),
            budget: Budget::default(),
            read_hooks: None,
            shed: None,
            awaiting: false,
            write_hooks: None,
            buf: vec![0u8; 2 * MAX_LINE + 8192],
            start: 0,
            end: 0,
            out: Vec::new(),
            close: true,
            response_complete: false,
            version: b"HTTP/0.9".to_vec(),
            method: Vec::new(),
            path: Vec::new(),
            requestline: String::new(),
            id: None,
            headers: Vec::new(),
            key_label: None,
            cors_vary: false,
            cors_origin: None,
            key_scopes: FULL,
            key_digest: None,
            auth_enabled: false,
            counted: false,
            hook: None,
            broken: false,
            quiet_log: false,
            hidden_access_due: false,
            gone_hook: None,
        }
    }

    /// Reads what the socket has into the buffer, waiting up to `timeout_ms`;
    /// 0 is EOF.
    ///
    /// Upstream: `Conn.readSome` (http_conn.zig:89). Without `read_hooks` the
    /// fd path (`awaitInput`/`posix.read`) is the safe gap and reads Closed.
    pub fn read_some(&mut self, timeout_ms: i32) -> Result<usize, IoError> {
        if self.start == self.end {
            self.start = 0;
            self.end = 0;
        } else if self.end == self.buf.len() {
            self.buf.copy_within(self.start..self.end, 0);
            self.end -= self.start;
            self.start = 0;
        }
        let wait = self.budget.wait(self.now_ms(), timeout_ms)?;
        let got = match self.read_hooks.as_mut() {
            Some(h) => h.read(&mut self.buf[self.end..], wait)?,
            None => return Err(IoError::Closed),
        };
        if got > 0 {
            self.awaiting = false;
            self.budget.arrived(self.now_ms(), self.timeouts.request);
        }
        self.budget.wait(self.now_ms(), timeout_ms)?;
        self.end += got;
        Ok(got)
    }

    /// The bytes read but not yet consumed.
    ///
    /// Upstream: `Conn.pending` (http_conn.zig:105).
    pub fn pending(&self) -> &[u8] {
        &self.buf[self.start..self.end]
    }

    /// Marks the first `n` pending bytes consumed.
    ///
    /// Upstream: `Conn.consume` (http_conn.zig:110).
    pub fn consume(&mut self, n: usize) {
        assert!(n <= self.end - self.start);
        self.start += n;
    }

    /// Upstream: `Conn.nowMs` (http_conn.zig:134).
    pub fn now_ms(&self) -> i64 {
        if let Some(h) = self.read_hooks.as_ref() {
            return h.now();
        }
        system_now_ms()
    }

    /// `rfile.readline(limit)`: through the newline, `limit` bytes, or what
    /// is left before EOF.
    ///
    /// Upstream: `Conn.readLine` (http_conn.zig:141).
    pub fn read_line(&mut self, limit: usize, timeout_ms: i32) -> Result<Vec<u8>, IoError> {
        let mut line: Vec<u8> = Vec::new();
        let mut wait = timeout_ms;
        loop {
            self.budget.wait(self.now_ms(), wait)?;
            let avail = &self.buf[self.start..self.end];
            let scan_len = avail.len().min(limit - line.len());
            if let Some(i) = avail[..scan_len].iter().position(|&b| b == b'\n') {
                line.extend_from_slice(&avail[..=i]);
                self.start += i + 1;
                return Ok(line);
            }
            line.extend_from_slice(&avail[..scan_len]);
            self.start += scan_len;
            if line.len() >= limit {
                return Ok(line);
            }
            if self.read_some(wait)? == 0 {
                return Ok(line);
            }
            wait = self.timeouts.read_ms;
        }
    }

    /// `rfile.read(n)`: `n` bytes, fewer only at EOF.
    ///
    /// Upstream: `Conn.readExact` (http_conn.zig:160).
    pub fn read_exact(&mut self, list: &mut Vec<u8>, n: usize) -> Result<usize, IoError> {
        let mut want = n;
        while want > 0 {
            self.budget.wait(self.now_ms(), self.timeouts.read_ms)?;
            if self.start == self.end && self.read_some(self.timeouts.read_ms)? == 0 {
                break;
            }
            let take = want.min(self.end - self.start);
            list.extend_from_slice(&self.buf[self.start..self.start + take]);
            self.start += take;
            want -= take;
        }
        Ok(n - want)
    }

    /// Whether the peer has gone: readable with nothing to read (Python's
    /// socket_cancellation).
    ///
    /// Upstream: `Conn.peerGone` (http_conn.zig:175). Without `gone_hook` the
    /// poll/recvfrom probe is the safe gap; a broken connection is gone.
    pub fn peer_gone(&self) -> bool {
        if self.broken {
            return true;
        }
        match self.gone_hook.as_ref() {
            Some(h) => h.gone(),
            None => false,
        }
    }

    /// Writes `data` whole; a write that cannot progress for `write_ms` marks
    /// the client gone.
    ///
    /// Upstream: `Conn.writeAll` (http_conn.zig:189). Without `write_hooks`
    /// the fd path is the safe gap and fails closed.
    pub fn write_all(&mut self, data: &[u8]) -> Result<(), Closed> {
        if self.broken {
            return Err(Closed);
        }
        if let Some(h) = self.write_hooks.as_mut() {
            return h.write(data).map_err(|_| self.fail());
        }
        Err(self.fail())
    }

    fn fail(&mut self) -> Closed {
        self.broken = true;
        self.close = true;
        Closed
    }

    /// The request path as Python holds it: latin-1 text.
    ///
    /// Upstream: `Conn.requestPath` (http_conn.zig:211).
    pub fn request_path(&self) -> String {
        latin1(&self.path)
    }

    /// Python's `headers.get(name)`: the first value, any case.
    ///
    /// Upstream: `Conn.header` (http_conn.zig:216).
    pub fn header(&self, name: &[u8]) -> Option<&[u8]> {
        self.headers
            .iter()
            .find(|h| h.name.eq_ignore_ascii_case(name))
            .map(|h| h.value.as_slice())
    }

    /// Upstream: `Conn.headerCount` (http_conn.zig:221).
    pub fn header_count(&self, name: &[u8]) -> usize {
        self.headers
            .iter()
            .filter(|h| h.name.eq_ignore_ascii_case(name))
            .count()
    }

    /// Reads and parses one request head; error replies are sent here, as
    /// `parse_request` sends them.
    ///
    /// Upstream: `Conn.readRequest` (http_conn.zig:227).
    pub fn read_request(&mut self, idle: bool) -> Outcome {
        self.budget.head(
            self.now_ms(),
            idle && self.start == self.end,
            self.timeouts.request,
        );
        let out = self.read_request_after_head(idle);
        self.budget = Budget::default();
        out
    }

    fn read_request_after_head(&mut self, idle: bool) -> Outcome {
        self.awaiting = self.start == self.end;
        self.key_label = None;
        self.cors_origin = None;
        self.cors_vary = false;
        self.key_scopes = FULL;
        self.key_digest = None;
        self.id = None;
        self.counted = false;
        self.response_complete = false;
        let timeout = if idle {
            self.timeouts.idle_ms
        } else {
            self.timeouts.read_ms
        };
        let raw = match self.read_line(MAX_LINE + 1, timeout) {
            Ok(raw) => raw,
            Err(_) => {
                self.close = true;
                return Outcome::Closed;
            }
        };
        if raw.len() > MAX_LINE {
            self.requestline.clear();
            self.version.clear();
            self.method.clear();
            self.send_error(414, None, None);
            return Outcome::Handled;
        }
        if raw.is_empty() {
            self.close = true;
            return Outcome::Closed;
        }
        self.parse_request(&raw)
    }

    fn parse_request(&mut self, raw: &[u8]) -> Outcome {
        self.method.clear();
        self.version = b"HTTP/0.9".to_vec();
        self.close = true;
        self.headers.clear();
        let mut line = raw;
        while line.last().is_some_and(|b| *b == b'\r' || *b == b'\n') {
            line = &line[..line.len() - 1];
        }
        self.requestline = latin1(line);
        let words: Vec<&[u8]> = tokenize(line);
        if words.is_empty() {
            return Outcome::Closed;
        }
        if words.len() >= 3 {
            let version = words[words.len() - 1];
            let Some(number) = parse_version(version) else {
                let msg = format!("Bad request version ({})", py_repr(version));
                self.send_error(400, Some(&msg), None);
                return Outcome::Handled;
            };
            if number.0 > 1 || (number.0 == 1 && number.1 >= 1) {
                self.close = false;
            }
            if number.0 >= 2 {
                let msg = format!("Invalid HTTP version ({})", latin1(&version[5..]));
                self.send_error(505, Some(&msg), None);
                return Outcome::Handled;
            }
            self.version = version.to_vec();
        }
        if words.len() < 2 || words.len() > 3 {
            let msg = format!("Bad request syntax ({})", py_repr(line));
            self.send_error(400, Some(&msg), None);
            return Outcome::Handled;
        }
        self.method = words[0].to_vec();
        self.path = words[1].to_vec();
        if self.path.starts_with(b"//") {
            let rest: Vec<u8> = self
                .path
                .iter()
                .copied()
                .skip_while(|b| *b == b'/')
                .collect();
            self.path.clear();
            self.path.push(b'/');
            self.path.extend_from_slice(&rest);
        }
        if words.len() == 2 {
            self.close = true;
            if self.method != b"GET" {
                let msg = format!("Bad HTTP/0.9 request type ({})", py_repr(&self.method));
                self.send_error(400, Some(&msg), None);
                return Outcome::Handled;
            }
            return Outcome::Ready;
        }
        if !self.read_headers() {
            return Outcome::Handled;
        }
        let connection = self.header(b"Connection").unwrap_or(b"").to_vec();
        if connection.eq_ignore_ascii_case(b"close") {
            self.close = true;
        } else if connection.eq_ignore_ascii_case(b"keep-alive") {
            self.close = false;
        }
        Outcome::Ready
    }

    fn read_headers(&mut self) -> bool {
        let mut lines: Vec<Vec<u8>> = Vec::new();
        loop {
            let line = match self.read_line(MAX_LINE + 1, self.timeouts.read_ms) {
                Ok(line) => line,
                Err(_) => {
                    self.close = true;
                    return false;
                }
            };
            if line.len() > MAX_LINE {
                self.send_error(
                    431,
                    Some("Line too long"),
                    Some("got more than 65536 bytes when reading header line"),
                );
                return false;
            }
            if line.is_empty() || !line.ends_with(b"\r\n") {
                self.send_error(
                    400,
                    Some("Incomplete or malformed request headers"),
                    None,
                );
                return false;
            }
            if lines.len() > MAX_HEADERS {
                self.send_error(
                    431,
                    Some("Too many headers"),
                    Some("got more than 100 headers"),
                );
                return false;
            }
            lines.push(line);
            if lines.last().is_some_and(|l| l == b"\r\n") {
                break;
            }
        }
        let mut headers: Vec<Header> = Vec::new();
        for line in &lines {
            if line == b"\r\n" {
                break;
            }
            if line.first().is_some_and(|b| *b == b' ' || *b == b'\t') {
                return self.bad_head();
            }
            let Some(colon) = line.iter().position(|&b| b == b':') else {
                return self.bad_head();
            };
            let name = &line[..colon];
            let mut value = &line[colon + 1..line.len() - 2];
            while value.first().is_some_and(|b| *b == b' ' || *b == b'\t') {
                value = &value[1..];
            }
            while value.last().is_some_and(|b| *b == b' ' || *b == b'\t') {
                value = &value[..value.len() - 1];
            }
            if !header_name(name) || !header_value(value) {
                return self.bad_head();
            }
            headers.push(Header {
                name: name.to_vec(),
                value: value.to_vec(),
            });
        }
        self.headers = headers;
        true
    }

    fn bad_head(&mut self) -> bool {
        self.close = true;
        self.send_error(400, Some("Malformed HTTP headers"), None);
        false
    }

    /// Python's `send_response` head: status line, Server and Date (nothing
    /// for HTTP/0.9).
    ///
    /// Upstream: `Conn.startResponse` (http_conn.zig:324).
    pub fn start_response(&mut self, code: u16, phrase: Option<&str>) {
        self.response_complete = false;
        self.out.clear();
        self.hidden_access_due = false;
        if self.quiet_log {
            self.quiet_log = false;
        } else if confidential_output::active() {
            self.hidden_access_due = true;
        }
        // upstream log.request(c, code): the axum access-log middleware owns
        // access lines in this port (ADR-004).
        if code >= 200 && !self.counted {
            self.counted = true;
            if let Some(h) = self.hook.as_mut() {
                h.call(code);
            }
        }
        if self.version == b"HTTP/0.9" {
            return;
        }
        let said = if confidential_output::active() {
            reason(code)
        } else {
            phrase.unwrap_or_else(|| reason(code))
        };
        let date = http_date_now();
        self.out.extend_from_slice(
            format!("HTTP/1.1 {code} {said}\r\nServer: TensorFold\r\nDate: {date}\r\n").as_bytes(),
        );
        if let Some(origin) = self.cors_origin.clone() {
            self.add_header(b"Access-Control-Allow-Origin", origin.as_bytes());
        }
        if self.cors_vary || self.cors_origin.is_some() {
            self.add_header(b"Vary", b"Origin");
        }
    }

    /// Upstream: `Conn.addHeader` (http_conn.zig:344).
    pub fn add_header(&mut self, name: &[u8], value: &[u8]) {
        if name.eq_ignore_ascii_case(b"connection") {
            if value.eq_ignore_ascii_case(b"close") {
                self.close = true;
            } else if value.eq_ignore_ascii_case(b"keep-alive") {
                self.close = false;
            }
        }
        if self.version == b"HTTP/0.9" {
            return;
        }
        self.out.extend_from_slice(name);
        self.out.extend_from_slice(b": ");
        self.out.extend_from_slice(value);
        self.out.extend_from_slice(b"\r\n");
    }

    /// Ends the head and sends it with `body`.
    ///
    /// Upstream: `Conn.finish` (http_conn.zig:356). The confidential body
    /// rewrite rides the axum middleware in this port.
    pub fn finish(&mut self, body: &[u8]) -> Result<(), Closed> {
        if self.version != b"HTTP/0.9" {
            self.out.extend_from_slice(b"\r\n");
        }
        self.out.extend_from_slice(body);
        let out = std::mem::take(&mut self.out);
        self.write_all(&out)?;
        self.out.clear();
        self.response_complete = true;
        Ok(())
    }

    /// A JSON reply with Python's `_send_json` headers.
    ///
    /// Upstream: `Conn.sendJson` (http_conn.zig:372).
    pub fn send_json(&mut self, code: u16, body: &[u8]) {
        self.send_json_with(code, body, &[]);
    }

    /// `send_json` with `extra` name/value headers (`Retry-After`, say)
    /// before the body.
    ///
    /// Upstream: `Conn.sendJsonWith` (http_conn.zig:377).
    pub fn send_json_with(&mut self, code: u16, body: &[u8], extra: &[(&[u8], &[u8])]) {
        let _ = self.send_json_or(code, body, extra);
    }

    fn send_json_or(
        &mut self,
        code: u16,
        body: &[u8],
        extra: &[(&[u8], &[u8])],
    ) -> Result<(), Closed> {
        self.start_response(code, None);
        self.add_header(b"Content-Type", b"application/json");
        self.add_header(b"Content-Length", body.len().to_string().as_bytes());
        for (name, value) in extra {
            self.add_header(name, value);
        }
        if self.close {
            self.add_header(b"Connection", b"close");
        }
        self.finish(body)
    }

    /// `send_error`: an HTML page that closes the connection.
    ///
    /// Upstream: `Conn.sendError` (http_conn.zig:389).
    pub fn send_error(&mut self, code: u16, message: Option<&str>, explain: Option<&str>) {
        let msg = message.unwrap_or_else(|| reason(code));
        crate::log::line(&format!("{} code {code}, message {msg}", self.peer));
        self.start_response(code, message);
        self.add_header(b"Connection", b"close");
        let page = format!(
            "<!DOCTYPE HTML>\n<html lang=\"en\">\n    <head>\n        <meta charset=\"utf-8\">\n        <style type=\"text/css\">\n            :root {{\n                color-scheme: light dark;\n            }}\n        </style>\n        <title>Error response</title>\n    </head>\n    <body>\n        <h1>Error response</h1>\n        <p>Error code: {code}</p>\n        <p>Message: {}.</p>\n        <p>Error code explanation: {code} - {}.</p>\n    </body>\n</html>\n\n",
            html_escape(msg),
            html_escape(explain.unwrap_or_else(|| description(code))),
        );
        self.add_header(b"Content-Type", b"text/html;charset=utf-8");
        self.add_header(b"Content-Length", page.len().to_string().as_bytes());
        let body: &[u8] = if self.method == b"HEAD" {
            b""
        } else {
            page.as_bytes()
        };
        let _ = self.finish(body);
    }

    /// `Expect: 100-continue` before the body is read.
    ///
    /// Upstream: `Conn.sendContinue` (http_conn.zig:412).
    pub fn send_continue(&mut self) {
        let _ = self.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
    }
}

fn tokenize(line: &[u8]) -> Vec<&[u8]> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < line.len() {
        while i < line.len() && is_token_sep(line[i]) {
            i += 1;
        }
        let start = i;
        while i < line.len() && !is_token_sep(line[i]) {
            i += 1;
        }
        if start < i {
            out.push(&line[start..i]);
        }
    }
    out
}

fn is_token_sep(b: u8) -> bool {
    matches!(
        b,
        b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c | 0x1c..=0x1f | 0x85 | 0xa0
    )
}

fn header_name(name: &[u8]) -> bool {
    !name.is_empty()
        && name.iter().all(|&ch| {
            ch.is_ascii_alphanumeric()
                || b"!#$%&'*+-.^_`|~".contains(&ch)
        })
}

fn header_value(value: &[u8]) -> bool {
    value
        .iter()
        .all(|&ch| !((ch < 0x20 && ch != b'\t') || ch == 0x7f))
}

/// Upstream: `parseVersion` (http_conn.zig:477).
pub fn parse_version(v: &[u8]) -> Option<(u64, u64)> {
    let rest = v.strip_prefix(b"HTTP/")?;
    let mut parts = rest.split(|&b| b == b'.');
    let major = parts.next()?;
    let minor = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    let mut out = [0u64; 2];
    for (part, slot) in [major, minor].iter().zip(out.iter_mut()) {
        if part.is_empty() || part.len() > 10 {
            return None;
        }
        if !part.iter().all(u8::is_ascii_digit) {
            return None;
        }
        let mut n: u64 = 0;
        for &ch in *part {
            n = n.checked_mul(10)?.checked_add(u64::from(ch - b'0'))?;
        }
        *slot = n;
    }
    Some((out[0], out[1]))
}

/// Upstream: `reason` (http_conn.zig:499).
#[must_use]
pub fn reason(code: u16) -> &'static str {
    match code {
        100 => "Continue",
        101 => "Switching Protocols",
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        414 => "URI Too Long",
        429 => "Too Many Requests",
        422 => "Unprocessable Entity",
        426 => "Upgrade Required",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        503 => "Service Unavailable",
        505 => "HTTP Version Not Supported",
        _ => "",
    }
}

fn description(code: u16) -> &'static str {
    match code {
        400 => "Bad request syntax or unsupported method",
        404 => "Nothing matches the given URI",
        414 => "URI is too long",
        431 => "The server is unwilling to process the request because its header fields are too large",
        501 => "Server does not support this operation",
        505 => "Cannot fulfill request",
        _ => "",
    }
}

fn system_now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

/// RFC 1123 date in GMT, as `email.utils.formatdate(usegmt=True)`.
///
/// Upstream: `httpDate` (http_conn.zig:534).
#[must_use]
pub fn http_date(now_secs: i64) -> String {
    const DAYS: [&str; 7] = ["Thu", "Fri", "Sat", "Sun", "Mon", "Tue", "Wed"];
    const MONTHS: [&str; 12] = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    let now = now_secs.max(0);
    let days = now.div_euclid(86_400);
    let secs = now.rem_euclid(86_400);
    let (year, month, day) = civil_from_days(days);
    let weekday = DAYS[(days.rem_euclid(7)) as usize];
    let month_name = MONTHS[(month - 1) as usize];
    let hours = secs / 3_600;
    let minutes = (secs % 3_600) / 60;
    let seconds = secs % 60;
    format!(
        "{weekday}, {day:02} {month_name} {year} {hours:02}:{minutes:02}:{seconds:02} GMT"
    )
}

fn http_date_now() -> String {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    http_date(now)
}

/// Days since 1970-01-01 to (year, month 1..=12, day 1..=31).
fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let mut y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    if m <= 2 {
        y += 1;
    }
    (y, m, d)
}

/// Bytes read as ISO-8859-1, re-encoded as UTF-8 (Python decodes request
/// lines so).
///
/// Upstream: `latin1` (http_conn.zig:552).
#[must_use]
pub fn latin1(bytes: &[u8]) -> String {
    if bytes.iter().all(|&b| b < 0x80) {
        return String::from_utf8_lossy(bytes).into_owned();
    }
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        if b < 0x80 {
            out.push(b as char);
        } else {
            out.push(char::from(b));
        }
    }
    out
}

/// Python's `repr` of a latin-1 decoded string.
///
/// Upstream: `pyRepr` (http_conn.zig:563).
#[must_use]
pub fn py_repr(bytes: &[u8]) -> String {
    let single = bytes.contains(&b'\'');
    let double = bytes.contains(&b'"');
    let q: u8 = if single && !double { b'"' } else { b'\'' };
    let mut out = String::new();
    out.push(q as char);
    for &b in bytes {
        match b {
            b'\\' => out.push_str("\\\\"),
            b'\t' => out.push_str("\\t"),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            _ if b == q => {
                out.push('\\');
                out.push(b as char);
            }
            _ if b < 0x20 || (0x7f..=0xa0).contains(&b) || b == 0xad => {
                out.push_str(&format!("\\x{b:02x}"));
            }
            _ if b >= 0x80 => out.push(char::from(b)),
            _ => out.push(b as char),
        }
    }
    out.push(q as char);
    out
}

fn html_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            _ => out.push(ch),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `http_conn.zig:592  test "versions and repr"`.
    #[test]
    fn versions_and_repr() {
        assert_eq!(parse_version(b"HTTP/1.1"), Some((1, 1)));
        assert_eq!(parse_version(b"HTTP/1"), None);
        assert_eq!(py_repr(b"a'b"), "\"a'b\"");
        assert_eq!(py_repr(b"\x7f\xa0\xe9\t"), "'\\x7f\\xa0\u{e9}\\t'");
    }

    struct SharedSink {
        out: std::sync::Arc<std::sync::Mutex<Vec<u8>>>,
    }
    impl WriteHooks for SharedSink {
        fn write(&mut self, data: &[u8]) -> Result<(), Closed> {
            self.out.lock().unwrap().extend_from_slice(data);
            Ok(())
        }
    }
    struct SliceReader {
        data: Vec<u8>,
        at: usize,
    }
    impl ReadHooks for SliceReader {
        fn now(&self) -> i64 {
            0
        }
        fn read(&mut self, buf: &mut [u8], _timeout_ms: i32) -> Result<usize, IoError> {
            let n = (self.data.len() - self.at).min(buf.len());
            buf[..n].copy_from_slice(&self.data[self.at..self.at + n]);
            self.at += n;
            Ok(n)
        }
    }

    /// Port-added: a hook-fed request line parses into method, path, version
    /// and headers, and a JSON reply writes the Python-style response head.
    #[test]
    fn hooks_read_a_request_and_write_a_json_reply() {
        let captured = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let wire = b"GET //v1/models HTTP/1.1\r\nHost: x\r\nConnection: keep-alive\r\n\r\n";
        let mut conn = Conn::init("fixture");
        conn.version = b"HTTP/1.1".to_vec();
        conn.read_hooks = Some(Box::new(SliceReader {
            data: wire.to_vec(),
            at: 0,
        }));
        conn.write_hooks = Some(Box::new(SharedSink {
            out: std::sync::Arc::clone(&captured),
        }));
        assert_eq!(conn.read_request(false), Outcome::Ready);
        assert_eq!(conn.method, b"GET");
        assert_eq!(conn.path, b"/v1/models");
        assert_eq!(conn.version, b"HTTP/1.1");
        assert_eq!(conn.header(b"host"), Some(&b"x"[..]));
        assert!(!conn.close);
        conn.send_json_with(400, b"{}", &[(b"Retry-After", b"1")]);
        let sent = captured.lock().unwrap().clone();
        let text = String::from_utf8_lossy(&sent);
        assert!(text.starts_with("HTTP/1.1 400 Bad Request\r\nServer: TensorFold\r\nDate: "));
        assert!(text.contains("\r\nContent-Type: application/json\r\n"));
        assert!(text.contains("\r\nRetry-After: 1\r\n"));
        assert!(text.ends_with("\r\n\r\n{}"));
        assert!(conn.response_complete);
    }

    /// Port-added: an oversized request line answers 414 and closes; latin-1
    /// paths decode the way Python holds them.
    #[test]
    fn oversized_line_gets_414_and_latin1_path_is_utf8() {
        let captured = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut conn = Conn::init("fixture");
        conn.version = b"HTTP/1.1".to_vec();
        let mut long = vec![b'a'; MAX_LINE + 2];
        long.extend_from_slice(b"\r\n");
        conn.read_hooks = Some(Box::new(SliceReader { data: long, at: 0 }));
        conn.write_hooks = Some(Box::new(SharedSink {
            out: std::sync::Arc::clone(&captured),
        }));
        assert_eq!(conn.read_request(false), Outcome::Handled);
        assert!(conn.close);
        assert!(conn.response_complete);
        assert_eq!(conn.request_path(), "");
        let sent = captured.lock().unwrap().clone();
        let text = String::from_utf8_lossy(&sent);
        assert!(text.starts_with("HTTP/1.1 414 URI Too Long\r\n"));

        conn.version = b"HTTP/1.1".to_vec();
        conn.path = b"/caf\xe9".to_vec();
        assert_eq!(conn.request_path(), "/caf\u{e9}");
    }
}
