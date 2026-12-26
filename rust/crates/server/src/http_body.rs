//! Bounded request bodies, fixed-length or chunked, refused as the Python
//! server refuses them.
//!
//! Port of `zig/src/server/http_body.zig` (191 lines): the 32 MiB body
//! limit, the 64 KiB unread-body cap, Content-Length/Transfer-Encoding
//! conflict and framing rules, and the shared bounded chunk-metadata budget.
//! `readJson` rides `json_parse` and `errors::Refused`.

use crate::errors::Refused;
use crate::http_conn::Conn;
use serde_json::Value;

/// Upstream: `http_body.zig:8  pub const limit` (32 MiB).
pub const LIMIT: usize = 32 * 1024 * 1024;
/// A body no route reads is taken only to keep the connection in step, so it
/// gets a small cap of its own.
///
/// Upstream: `http_body.zig:10  pub const unread_limit`.
pub const UNREAD_LIMIT: usize = 64 * 1024;
const METADATA_LIMIT: usize = 65536;

/// A body, or the refusal a RequestError carries (the connection then closes).
///
/// Upstream: `Body` (http_body.zig:13).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Body {
    Ok(Vec<u8>),
    Refused(String),
}

fn refuse(c: &mut Conn, message: impl Into<String>) -> Body {
    // once framing is uncertain, unread bytes must not become another request
    c.close = true;
    Body::Refused(message.into())
}

fn is_space(ch: u8) -> bool {
    matches!(
        ch,
        b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c | 0x1c..=0x1f | 0x85 | 0xa0
    )
}

fn strip(s: &[u8]) -> &[u8] {
    let mut start = 0usize;
    let mut end = s.len();
    while start < end && is_space(s[start]) {
        start += 1;
    }
    while end > start && is_space(s[end - 1]) {
        end -= 1;
    }
    &s[start..end]
}

/// Reads one body without consuming the next request on the connection.
///
/// Upstream: `read` (http_body.zig:35).
pub fn read(c: &mut Conn, max: usize) -> Body {
    let too_big = if max >= 1024 * 1024 {
        format!("request body exceeds the {} MiB limit", max / (1024 * 1024))
    } else {
        format!("request body exceeds the {} KiB limit", max / 1024)
    };
    let mut transfers = false;
    let mut lengths = false;
    for h in &c.headers {
        if h.name.eq_ignore_ascii_case(b"Transfer-Encoding") {
            transfers = true;
        }
        if h.name.eq_ignore_ascii_case(b"Content-Length") {
            lengths = true;
        }
    }
    if transfers {
        if lengths {
            return refuse(c, "Content-Length and Transfer-Encoding cannot be combined");
        }
        let mut codings: usize = 0;
        let mut chunked = true;
        for h in &c.headers {
            if !h.name.eq_ignore_ascii_case(b"Transfer-Encoding") {
                continue;
            }
            for coding in h.value.split(|&b| b == b',') {
                codings += 1;
                if !strip(coding).eq_ignore_ascii_case(b"chunked") {
                    chunked = false;
                }
            }
        }
        if !chunked || codings != 1 || c.version.as_slice() != b"HTTP/1.1" {
            return refuse(
                c,
                "unsupported request Transfer-Encoding; expected chunked over HTTP/1.1",
            );
        }
        c.budget.body(c.now_ms(), c.timeouts.request);
        let out = chunks(c, max, &too_big);
        c.budget = crate::http_deadline::Budget::default();
        return out;
    }
    if !lengths {
        return Body::Ok(Vec::new());
    }
    let mut size: Option<u64> = None;
    for h in &c.headers {
        if !h.name.eq_ignore_ascii_case(b"Content-Length") {
            continue;
        }
        for raw in h.value.split(|&b| b == b',') {
            let value = strip(raw);
            if value.is_empty() || value.len() > 4300 {
                return refuse(c, "invalid Content-Length");
            }
            if !value.iter().all(u8::is_ascii_digit) {
                return refuse(c, "invalid Content-Length");
            }
            let mut n: u64 = 0;
            for &ch in value {
                n = n.saturating_mul(10).saturating_add(u64::from(ch - b'0'));
            }
            if let Some(prev) = size {
                if prev != n {
                    return refuse(c, "conflicting Content-Length values");
                }
            }
            size = Some(n);
        }
    }
    let size = size.unwrap_or(0);
    if size > max as u64 {
        return refuse(c, too_big);
    }
    c.budget.body(c.now_ms(), c.timeouts.request);
    c.budget.declared(size, c.timeouts.request);
    let mut body: Vec<u8> = Vec::new();
    let got = c.read_exact(&mut body, size as usize).unwrap_or_default();
    c.budget = crate::http_deadline::Budget::default();
    if got != size as usize {
        return refuse(c, "incomplete request body");
    }
    Body::Ok(body)
}

fn meta_line(c: &mut Conn) -> Option<Vec<u8>> {
    let data = match c.read_line(METADATA_LIMIT + 1, c.timeouts.read_ms) {
        Ok(data) => data,
        Err(_) => return None,
    };
    if data.len() > METADATA_LIMIT || !data.ends_with(b"\r\n") {
        return None;
    }
    Some(data[..data.len() - 2].to_vec())
}

fn chunks(c: &mut Conn, max: usize, too_big: &str) -> Body {
    let mut body: Vec<u8> = Vec::new();
    let mut framing: usize = 0;
    loop {
        let Some(head) = meta_line(c) else {
            return refuse(c, "invalid or oversized chunked request framing");
        };
        framing += head.len() + 2;
        if framing > METADATA_LIMIT {
            return refuse(c, "chunk metadata exceeds the request framing limit");
        }
        let semi = head.iter().position(|&b| b == b';');
        let size_text: &[u8] = match semi {
            Some(i) => {
                let mut s = &head[..i];
                while s.last().is_some_and(|b| *b == b' ' || *b == b'\t') {
                    s = &s[..s.len() - 1];
                }
                s
            }
            None => &head,
        };
        if size_text.is_empty() {
            return refuse(c, "invalid chunk size");
        }
        if !size_text.iter().all(u8::is_ascii_hexdigit) {
            return refuse(c, "invalid chunk size");
        }
        let mut size: u64 = 0;
        for &ch in size_text {
            let digit = match ch {
                b'0'..=b'9' => u64::from(ch - b'0'),
                b'a'..=b'f' => u64::from(ch - b'a') + 10,
                b'A'..=b'F' => u64::from(ch - b'A') + 10,
                _ => 0,
            };
            size = size.saturating_mul(16).saturating_add(digit);
        }
        if size > max as u64 || (body.len() as u64).saturating_add(size) > max as u64 {
            return refuse(c, too_big);
        }
        if size == 0 {
            loop {
                let Some(trailer) = meta_line(c) else {
                    return refuse(c, "invalid or oversized chunked request framing");
                };
                framing += trailer.len() + 2;
                if framing > METADATA_LIMIT
                    || (!trailer.is_empty() && !trailer_name(&trailer))
                {
                    return refuse(c, "invalid or oversized request trailers");
                }
                if trailer.is_empty() {
                    return Body::Ok(body);
                }
            }
        }
        c.budget.declared(size, c.timeouts.request);
        let got = c.read_exact(&mut body, size as usize).unwrap_or_default();
        if got != size as usize {
            return refuse(c, "incomplete request body");
        }
        framing += 2;
        if framing > METADATA_LIMIT {
            return refuse(c, "chunk metadata exceeds the request framing limit");
        }
        let mut crlf: Vec<u8> = Vec::new();
        let n = c.read_exact(&mut crlf, 2).unwrap_or_default();
        if n != 2 {
            return refuse(c, "incomplete request body");
        }
        if crlf != b"\r\n" {
            return refuse(c, "invalid chunk terminator");
        }
    }
}

/// A trailer opens with a token and a colon.
///
/// Upstream: `trailerName` (http_body.zig:157).
fn trailer_name(line: &[u8]) -> bool {
    let mut i: usize = 0;
    while i < line.len() {
        let ch = line[i];
        let token = ch.is_ascii_alphanumeric()
            || b"!#$%&'*+.^_`|~-".contains(&ch);
        if !token {
            break;
        }
        i += 1;
    }
    i > 0 && i < line.len() && line[i] == b':'
}

/// The body as JSON (an empty body reads as `{}`): a framing refusal, or the
/// decoder's message as another exception.
///
/// Upstream: `readJson` (http_body.zig:165).
///
/// # Errors
/// [`Refused`] for a framing refusal or a JSON decode error.
pub fn read_json(conn: &mut Conn) -> Result<Value, Refused> {
    read_json_max(conn, LIMIT)
}

/// `read_json` with its own limit (a route whose requests carry audio).
///
/// Upstream: `readJsonMax` (http_body.zig:170).
///
/// # Errors
/// [`Refused`] for a framing refusal or a JSON decode error.
pub fn read_json_max(conn: &mut Conn, max: usize) -> Result<Value, Refused> {
    let raw = match read(conn, max) {
        Body::Ok(b) => b,
        Body::Refused(message) => return Err(Refused::request(message)),
    };
    let input: &[u8] = if raw.is_empty() { b"{}" } else { &raw };
    crate::json_parse::parse(input).map_err(Refused::other)
}

// The live server's request-body reader is axum's extractor; this module
// keeps upstream's framing state machine host-testable over `Conn`'s hooks.

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http_conn::Header;

    /// Upstream: `http_body.zig:170  test "security: chunk size lines share a bounded framing budget"`.
    #[test]
    fn security_chunk_size_lines_share_a_bounded_framing_budget() {
        let mut wire: Vec<u8> = Vec::new();
        for _ in 0..3 {
            wire.extend(std::iter::repeat_n(b'0', 32000));
            wire.extend_from_slice(b"1\r\na\r\n");
        }
        wire.extend_from_slice(b"0\r\n\r\n");
        let mut conn = Conn::init("fixture");
        conn.version = b"HTTP/1.1".to_vec();
        conn.close = false;
        conn.headers = vec![Header {
            name: b"Transfer-Encoding".to_vec(),
            value: b"chunked".to_vec(),
        }];
        let len = wire.len();
        conn.buf[..len].copy_from_slice(&wire);
        conn.end = len;
        let body = read(&mut conn, LIMIT);
        assert!(matches!(body, Body::Refused(_)));
        assert!(conn.close);
    }

    /// Port-added: conflicting Content-Length values are refused and close
    /// the connection; a duplicate agreeing value reads once.
    #[test]
    fn conflicting_content_length_is_refused() {
        let mut conn = Conn::init("fixture");
        conn.version = b"HTTP/1.1".to_vec();
        conn.headers = vec![
            Header {
                name: b"Content-Length".to_vec(),
                value: b"5".to_vec(),
            },
            Header {
                name: b"Content-Length".to_vec(),
                value: b"6".to_vec(),
            },
        ];
        assert_eq!(
            read(&mut conn, LIMIT),
            Body::Refused("conflicting Content-Length values".into())
        );
        assert!(conn.close);

        let mut conn = Conn::init("fixture");
        conn.version = b"HTTP/1.1".to_vec();
        conn.close = false;
        conn.headers = vec![
            Header {
                name: b"Content-Length".to_vec(),
                value: b"5, 5".to_vec(),
            },
        ];
        conn.buf[..5].copy_from_slice(b"hello");
        conn.end = 5;
        assert_eq!(read(&mut conn, LIMIT), Body::Ok(b"hello".to_vec()));
    }
}
