//! The RFC 6455 opening handshake: whether a request asks for a WebSocket, and
//! the 101, 400 or 426 that answers it.
//!
//! Port of `zig/src/server/ws_upgrade.zig` (185 lines, 4 tests). The Zig
//! `Conn` becomes a plain request view: the headers and the response the
//! handshake writes.

use sha1::{Digest, Sha1};

/// Upstream: `ws_upgrade.zig:7  const guid`.
const GUID: &str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";

/// The request facts the handshake reads.
#[derive(Clone, Debug, Default)]
pub struct Request {
    pub method: String,
    pub version: String,
    pub headers: Vec<(String, String)>,
}

impl Request {
    fn header_values(&self, name: &str) -> Vec<&str> {
        self.headers
            .iter()
            .filter(|(n, _)| n.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
            .collect()
    }

    fn header_count(&self, name: &str) -> usize {
        self.headers
            .iter()
            .filter(|(n, _)| n.eq_ignore_ascii_case(name))
            .count()
    }

    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(n, _)| n.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

/// Whether the request asks to upgrade: `Upgrade` names `websocket` and
/// `Connection` names `upgrade`.
///
/// Upstream: `ws_upgrade.zig:10  pub fn requested`.
pub fn requested(req: &Request) -> bool {
    has_token(req, "Upgrade", "websocket") && has_token(req, "Connection", "upgrade")
}

/// Whether any `name` header holds `token` in its comma list, any case.
fn has_token(req: &Request, name: &str, token: &str) -> bool {
    for value in req.header_values(name) {
        for part in value.split(',') {
            if part.trim_matches([' ', '\t']).eq_ignore_ascii_case(token) {
                return true;
            }
        }
    }
    false
}

/// `Sec-WebSocket-Accept`: base64 of the SHA-1 of the client's key and the
/// RFC 6455 GUID.
///
/// Upstream: `ws_upgrade.zig:24  pub fn accept`.
pub fn accept(key: &str) -> String {
    let mut sha = Sha1::new();
    sha.update(key.as_bytes());
    sha.update(GUID.as_bytes());
    let digest = sha.finalize();
    base64(&digest)
}

fn base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] =
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b = [
            chunk[0],
            chunk.get(1).copied().unwrap_or(0),
            chunk.get(2).copied().unwrap_or(0),
        ];
        let n = (u32::from(b[0]) << 16) | (u32::from(b[1]) << 8) | u32::from(b[2]);
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((n >> 6) & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(n & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

fn valid_key(key: &str) -> bool {
    let bytes = key.as_bytes();
    if bytes.len() != 24 || !bytes.ends_with(b"==") {
        return false;
    }
    let value = |b: u8| -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    };
    for (i, &b) in bytes[..22].iter().enumerate() {
        let Some(v) = value(b) else {
            return false;
        };
        // 16 bytes fill 21 whole characters and 2 bits of the 22nd.
        if i == 21 && v & 0x0f != 0 {
            return false;
        }
    }
    true
}

/// Why the handshake is refused, or None when it is valid.
///
/// Upstream: `ws_upgrade.zig:50  fn problem`.
pub fn problem(req: &Request) -> Option<(u16, &'static str)> {
    if req.method != "GET" {
        return Some((400, "a WebSocket upgrade must use GET"));
    }
    if req.version != "HTTP/1.1" {
        return Some((400, "a WebSocket upgrade must use HTTP/1.1"));
    }
    if !requested(req) {
        return Some((400, "the request does not ask for a WebSocket upgrade"));
    }
    if req.header_count("Sec-WebSocket-Key") != 1 {
        return Some((400, "a WebSocket upgrade needs one Sec-WebSocket-Key header"));
    }
    let key = req.header("Sec-WebSocket-Key").unwrap_or("").trim_matches([' ', '\t']);
    if !valid_key(key) {
        return Some((400, "Sec-WebSocket-Key must be 16 bytes in base64"));
    }
    let Some(version) = req.header("Sec-WebSocket-Version") else {
        return Some((400, "a WebSocket upgrade needs Sec-WebSocket-Version"));
    };
    if req.header_count("Sec-WebSocket-Version") != 1
        || version.trim_matches([' ', '\t']) != "13"
    {
        return Some((426, "this server speaks WebSocket version 13 only"));
    }
    None
}

/// The reply the handshake writes: 101 when it is valid, else 400 or 426.
///
/// Upstream: `ws_upgrade.zig:37  pub fn answer`'s HTTP half.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Answer {
    pub upgraded: bool,
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: String,
}

/// Answers the handshake request.
pub fn answer(req: &Request) -> Answer {
    if let Some((status, message)) = problem(req) {
        let body = format!(
            "{{\"error\":{{\"message\":\"{message}\",\"type\":\"invalid_request_error\"}}}}"
        );
        let mut headers = vec![
            ("Content-Type".to_string(), "application/json".to_string()),
            ("Content-Length".to_string(), body.len().to_string()),
            ("Connection".to_string(), "close".to_string()),
        ];
        if status == 426 {
            headers.insert(0, ("Sec-WebSocket-Version".to_string(), "13".to_string()));
        }
        return Answer {
            upgraded: false,
            status,
            headers,
            body,
        };
    }
    let key = req.header("Sec-WebSocket-Key").unwrap_or("").trim_matches([' ', '\t']);
    Answer {
        upgraded: true,
        status: 101,
        headers: vec![
            ("Upgrade".to_string(), "websocket".to_string()),
            ("Connection".to_string(), "Upgrade".to_string()),
            ("Sec-WebSocket-Accept".to_string(), accept(key)),
        ],
        body: String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn upgrade_headers(key: &str, version: &str) -> Vec<(String, String)> {
        vec![
            ("Upgrade".into(), "WebSocket".into()),
            ("Connection".into(), "keep-alive, Upgrade".into()),
            ("Sec-WebSocket-Key".into(), key.into()),
            ("Sec-WebSocket-Version".into(), version.into()),
        ]
    }

    fn request(method: &str, headers: Vec<(String, String)>) -> Request {
        Request {
            method: method.into(),
            version: "HTTP/1.1".into(),
            headers,
        }
    }

    /// Upstream: `ws_upgrade.zig:135  test "ws_upgrade: the RFC 6455 accept example"`.
    #[test]
    fn ws_upgrade_the_rfc_6455_accept_example() {
        assert_eq!(
            accept("dGhlIHNhbXBsZSBub25jZQ=="),
            "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="
        );
    }

    /// Upstream: `ws_upgrade.zig:139  test "ws_upgrade: a valid handshake gets 101 with the accept key and no body"`.
    #[test]
    fn ws_upgrade_a_valid_handshake_gets_101_with_the_accept_key_and_no_body() {
        let req = request("GET", upgrade_headers("dGhlIHNhbXBsZSBub25jZQ==", "13"));
        let got = answer(&req);
        assert!(got.upgraded);
        assert_eq!(got.status, 101);
        assert_eq!(got.body, "");
        assert!(got
            .headers
            .contains(&("Upgrade".into(), "websocket".into())));
        assert!(got
            .headers
            .contains(&("Connection".into(), "Upgrade".into())));
        assert!(got.headers.contains(&(
            "Sec-WebSocket-Accept".into(),
            "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=".into()
        )));
        assert!(!got
            .headers
            .iter()
            .any(|(n, _)| n.eq_ignore_ascii_case("Content-Length")));
    }

    /// Upstream: `ws_upgrade.zig:151  test "ws_upgrade: requested reads token lists in any case"`.
    #[test]
    fn ws_upgrade_requested_reads_token_lists_in_any_case() {
        let mut headers = upgrade_headers("k", "13");
        let mut req = request("GET", headers.clone());
        assert!(requested(&req));
        headers[1].1 = "keep-alive".into();
        req.headers = headers.clone();
        assert!(!requested(&req));
        headers[1].1 = "upgradex, keep-alive".into();
        req.headers = headers.clone();
        assert!(!requested(&req));
        headers[1].1 = " UPGRADE ".into();
        req.headers = headers.clone();
        assert!(requested(&req));
        headers[0].1 = "h2c".into();
        req.headers = headers;
        assert!(!requested(&req));
    }

    /// Upstream: `ws_upgrade.zig:164  test "ws_upgrade: a missing or bad key and a non-GET get 400, a wrong version 426"`.
    #[test]
    fn ws_upgrade_a_missing_or_bad_key_and_a_non_get_get_400_a_wrong_version_426() {
        let key = "dGhlIHNhbXBsZSBub25jZQ==";
        let headers = upgrade_headers(key, "13");
        let got = answer(&request("POST", headers.clone()));
        assert!(!got.upgraded && got.status == 400);
        assert_eq!(got.headers.iter().find(|(n, _)| n == "Connection").unwrap().1, "close");
        assert!(got.body.ends_with("\"type\":\"invalid_request_error\"}}"));
        for bad in ["", "c2hvcnQ=", "not base64!!"] {
            let got = answer(&request("GET", upgrade_headers(bad, "13")));
            assert!(!got.upgraded && got.status == 400, "bad key {bad:?}");
        }
        let keyless: Vec<(String, String)> = headers
            .iter()
            .filter(|(n, _)| n != "Sec-WebSocket-Key")
            .cloned()
            .collect();
        let got = answer(&request("GET", keyless));
        assert!(!got.upgraded && got.status == 400);
        let got = answer(&request("GET", upgrade_headers(key, "8")));
        assert!(!got.upgraded && got.status == 426);
        assert!(got
            .headers
            .contains(&("Sec-WebSocket-Version".into(), "13".into())));
    }
}
