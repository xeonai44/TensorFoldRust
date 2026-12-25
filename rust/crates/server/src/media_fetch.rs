//! Public HTTPS images for --vision-urls as TensorFold 0.6.6 fetched them:
//! every address and redirect checked public.
//!
//! Port of `zig/src/server/media_fetch.zig` (406 lines): the URL grammar,
//! redirect resolution, one download's timeout budget, and the HTTP response
//! rules (status, media type, length, encoding, chunked framing). The transport
//! (DNS/TCP/TLS) is behind [`Via`] as upstream's `fetchVia` seam; this crate
//! has no TLS client dependency, so the host's network `Via` remains a
//! documented gap and tests drive canned responses.

/// Upstream: `Failure` (media_fetch.zig:8).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Failure {
    pub text: String,
}

/// images.py's ImageLimits: a URL's characters, the redirects followed, one
/// download's seconds and a request's.
///
/// Upstream: `max_url_chars`..`total_s` (media_fetch.zig:11).
pub const MAX_URL_CHARS: usize = 4096;
pub const MAX_REDIRECTS: usize = 3;
pub const TIMEOUT_S: i64 = 10;
pub const TOTAL_S: i64 = 30;

/// images_http.MEDIA_TYPES: the declared types an image URL may answer with.
///
/// Upstream: `image_media` (media_fetch.zig:17).
pub const IMAGE_MEDIA: &[&str] = &["image/jpeg", "image/png", "image/webp"];
/// videos.py VIDEO_MEDIA_TYPES.
///
/// Upstream: `video_media` (media_fetch.zig:19).
pub const VIDEO_MEDIA: &[&str] = &[
    "video/mp4",
    "video/webm",
    "video/quicktime",
    "video/x-matroska",
];

/// The media fetch refusal: the caller reads the words from [`Failure`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Error;

fn fail<T>(f: &mut Failure, text: &str) -> Result<T, Error> {
    f.text = text.to_string();
    Err(Error)
}

/// A URL as a request takes it: the lowercased host and the percent-quoted
/// path and query.
///
/// Upstream: `Url` (media_fetch.zig:30).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Url {
    pub host: String,
    pub target: String,
}

/// images_http._url: https, port 443, no credentials, fragment, backslash,
/// whitespace, controls, IDNA or IPv6 host.
///
/// Upstream: `parseUrl` (media_fetch.zig:34).
pub fn parse_url(value: &str, f: &mut Failure) -> Result<Url, Error> {
    let too_long = "image URL is too long or contains whitespace/control characters";
    if value.len() > MAX_URL_CHARS {
        return fail(f, too_long);
    }
    for &c in value.as_bytes() {
        if c <= 32 || c == 127 {
            return fail(f, too_long);
        }
    }
    let bad = "image URL must be HTTPS on port 443, without credentials or a fragment";
    if !value
        .get(..8)
        .is_some_and(|p| p.eq_ignore_ascii_case("https://"))
    {
        return fail(f, bad);
    }
    if value.contains('\\') || value.contains('#') {
        return fail(f, bad);
    }
    let rest = &value[8..];
    let end = rest.find(['/', '?']).unwrap_or(rest.len());
    let authority = &rest[..end];
    if authority.contains('@') || authority.starts_with('[') {
        return fail(f, bad);
    }
    let mut host = authority;
    if let Some(c) = authority.rfind(':') {
        let port = &authority[c + 1..];
        if !port.is_empty() && port != "443" {
            return fail(f, bad);
        }
        host = &authority[..c];
    }
    if host.is_empty() || host.contains('%') {
        return fail(f, bad);
    }
    if host.bytes().any(|c| c >= 128) {
        return fail(f, bad);
    }
    let lower = host.to_ascii_lowercase();
    if !crate::public_address::public_host(&lower) {
        return fail(f, "image URLs must use public internet hosts");
    }
    let mut target = String::new();
    let tail = &rest[end..];
    if tail.is_empty() || tail.starts_with('?') {
        target.push('/');
    }
    let mut in_query = false;
    let mut query_at: usize = 0;
    for &c in tail.as_bytes() {
        if c == b'?' && !in_query {
            in_query = true;
            target.push('?');
            query_at = target.len();
            continue;
        }
        let safe = c.is_ascii_alphanumeric()
            || b"/%:@!$&'()*+,;=-._~".contains(&c)
            || (in_query && c == b'?');
        if safe {
            target.push(c as char);
        } else {
            target.push_str(&format!("%{c:02X}"));
        }
    }
    if in_query && target.len() == query_at {
        target.pop();
    }
    Ok(Url { host: lower, target })
}

/// The location a redirect names, resolved against `base` (urljoin's
/// absolute, scheme-relative and relative forms).
///
/// Upstream: `join` (media_fetch.zig:75).
pub fn join(base: &str, location: &str) -> String {
    let starts = |hay: &str, needle: &str| {
        hay.get(..needle.len())
            .is_some_and(|p| p.eq_ignore_ascii_case(needle))
    };
    if starts(location, "https://") || starts(location, "http://") {
        return location.to_string();
    }
    if location.starts_with("//") {
        return format!("https:{location}");
    }
    let rest = &base["https://".len()..];
    let end = rest.find(['/', '?']).unwrap_or(rest.len());
    let origin = &base[.."https://".len() + end];
    if location.starts_with('/') {
        return format!("{origin}{location}");
    }
    let path_tail = &rest[end..];
    let path_len = path_tail.find('?').unwrap_or(path_tail.len());
    let path = &path_tail[..path_len];
    let dir = match path.rfind('/') {
        Some(s) => &path[..=s],
        None => "/",
    };
    format!("{origin}{dir}{location}")
}

/// One download's deadline: `seconds` from now, or the request's `deadline`
/// when that comes first.
///
/// Upstream: `within` (media_fetch.zig:95).
pub fn within(deadline: i128, seconds: i64) -> i128 {
    let one = crate::clock::now_ns() + i128::from(seconds) * 1_000_000_000;
    if one < deadline {
        one
    } else {
        deadline
    }
}

/// Milliseconds left until `deadline`; a passed or zero deadline refuses.
///
/// Upstream: `remaining` (media_fetch.zig:100).
pub fn remaining(deadline: i128, f: &mut Failure) -> Result<i64, Error> {
    let left = ((deadline - crate::clock::now_ns()) / 1_000_000) as i64;
    if left <= 0 {
        return fail(f, "image download timed out");
    }
    Ok(left)
}

/// A fetched body and its declared media type.
///
/// Upstream: `Body` (media_fetch.zig:108).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Body {
    pub data: Vec<u8>,
    pub media: String,
}

/// What one request gave: the body, or a redirect's location.
///
/// Upstream: `Got` (media_fetch.zig:111).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Got {
    Body(Body),
    Redirect(String),
}

/// The GET a checked URL is asked with.
///
/// Upstream: `ask` (media_fetch.zig:139).
pub fn ask(u: &Url, accept: &str) -> String {
    format!(
        "GET {} HTTP/1.1\r\nHost: {}\r\nAccept: {}\r\nAccept-Encoding: identity\r\nUser-Agent: TensorFold-native\r\nConnection: close\r\n\r\n",
        u.target, u.host, accept
    )
}

fn line_at<'a>(bytes: &'a [u8], at: &mut usize) -> Option<&'a [u8]> {
    if *at >= bytes.len() {
        return None;
    }
    let pos = bytes[*at..].iter().position(|&b| b == b'\n')? + *at;
    let line = &bytes[*at..=pos];
    *at = pos + 1;
    Some(line)
}

/// The response from `bytes`: a redirect's location, or a 200's body when its
/// encoding, declared type and length pass.
///
/// Upstream: `answer` (media_fetch.zig:150).
pub fn answer(
    bytes: &[u8],
    max_bytes: usize,
    deadline: i128,
    media_types: &[&str],
    f: &mut Failure,
) -> Result<Got, Error> {
    let broke = "image download failed or timed out";
    let too_big = "image response exceeds the encoded byte limit";
    let mut at = 0usize;
    let Some(status_line) = line_at(bytes, &mut at) else {
        return fail(f, broke);
    };
    if status_line.len() < 12 || !status_line.starts_with(b"HTTP/1.") {
        return fail(f, broke);
    }
    let status = match std::str::from_utf8(&status_line[9..12])
        .ok()
        .and_then(|s| s.parse::<u16>().ok())
    {
        Some(s) => s,
        None => return fail(f, broke),
    };
    let mut location: Option<String> = None;
    let mut media = String::new();
    let mut length: Option<usize> = None;
    let mut chunked = false;
    let mut encoded = false;
    let mut header_bytes = 0usize;
    loop {
        let Some(line) = line_at(bytes, &mut at) else {
            return fail(f, broke);
        };
        header_bytes += line.len();
        if header_bytes > 64 * 1024 {
            return fail(f, broke);
        }
        let l = String::from_utf8_lossy(line);
        let l = l.trim_end_matches(['\r', '\n']);
        if l.is_empty() {
            break;
        }
        let Some(colon) = l.find(':') else {
            continue;
        };
        let key = l[..colon].trim_matches([' ', '\t']);
        let val = l[colon + 1..].trim_matches([' ', '\t']);
        if key.eq_ignore_ascii_case("location") {
            location = Some(val.to_string());
        } else if key.eq_ignore_ascii_case("content-type") {
            let base = val.split(';').next().unwrap_or(val);
            media = base.trim_matches([' ', '\t']).to_ascii_lowercase();
        } else if key.eq_ignore_ascii_case("content-length") {
            if val.is_empty() || val.bytes().any(|c| !c.is_ascii_digit()) {
                return fail(f, too_big);
            }
            length = val.parse::<usize>().ok();
            if length.is_none() {
                return fail(f, too_big);
            }
        } else if key.eq_ignore_ascii_case("transfer-encoding") {
            chunked = val.to_ascii_lowercase().contains("chunked");
        } else if key.eq_ignore_ascii_case("content-encoding")
            && !val.eq_ignore_ascii_case("identity")
        {
            encoded = true;
        }
    }
    remaining(deadline, f)?;
    match status {
        301 | 302 | 303 | 307 | 308 => {
            return match location {
                Some(l) => Ok(Got::Redirect(l)),
                None => fail(f, "image redirect has no destination"),
            }
        }
        200 => {}
        _ => return fail(f, &format!("image download returned HTTP {status}")),
    }
    if encoded {
        return fail(f, "compressed HTTP image responses are unsupported");
    }
    if !media_types.contains(&media.as_str()) {
        if media_types == IMAGE_MEDIA {
            return fail(f, "image URL content type must be JPEG, PNG or WebP");
        }
        return fail(
            f,
            &format!(
                "media URL content type must be one of {}",
                media_types.join(", ")
            ),
        );
    }
    if let Some(n) = length {
        if n > max_bytes {
            return fail(f, too_big);
        }
    }
    let mut data: Vec<u8> = Vec::new();
    if chunked {
        loop {
            remaining(deadline, f)?;
            let Some(size_line) = line_at(bytes, &mut at) else {
                return fail(f, broke);
            };
            let size_text = String::from_utf8_lossy(size_line);
            let hex = size_text
                .split(';')
                .next()
                .unwrap_or("")
                .trim_matches([' ', '\t', '\r', '\n']);
            let Ok(n) = usize::from_str_radix(hex, 16) else {
                return fail(f, broke);
            };
            if n == 0 {
                break;
            }
            if n > max_bytes.saturating_sub(data.len()) {
                return fail(f, too_big);
            }
            if at + n > bytes.len() {
                return fail(f, broke);
            }
            data.extend_from_slice(&bytes[at..at + n]);
            at += n;
            let Some(crlf) = line_at(bytes, &mut at) else {
                return fail(f, broke);
            };
            if !crlf
                .iter()
                .all(|&b| matches!(b, b'\r' | b'\n'))
            {
                return fail(f, broke);
            }
        }
    } else if let Some(n) = length {
        if at.checked_add(n).is_none_or(|end| end > bytes.len()) {
            return fail(f, broke);
        }
        data.extend_from_slice(&bytes[at..at + n]);
    } else {
        remaining(deadline, f)?;
        let rest = bytes.len() - at;
        if rest > max_bytes.saturating_sub(data.len()) {
            return fail(f, too_big);
        }
        data.extend_from_slice(&bytes[at..]);
    }
    remaining(deadline, f)?;
    Ok(Got::Body(Body { data, media }))
}

/// The transport seam: `request` answers one already-checked URL. Upstream:
/// `via.request` in `fetchVia` (media_fetch.zig:124).
pub trait Via {
    fn request(
        &self,
        u: &Url,
        max_bytes: usize,
        deadline: i128,
        media_types: &[&str],
        f: &mut Failure,
    ) -> Result<Got, Error>;
}

/// `url`'s bytes and media type (of `media_types`), at most `max_bytes`, by
/// `deadline`, each redirect checked again.
///
/// Upstream: `fetchVia` (media_fetch.zig:124).
pub fn fetch_via(
    url_in: &str,
    max_bytes: usize,
    deadline: i128,
    media_types: &[&str],
    f: &mut Failure,
    via: &dyn Via,
) -> Result<Body, Error> {
    let mut url = url_in.to_string();
    let mut hop = 0usize;
    loop {
        let u = parse_url(&url, f)?;
        match via.request(&u, max_bytes, deadline, media_types, f)? {
            Got::Body(b) => return Ok(b),
            Got::Redirect(location) => {
                if hop == MAX_REDIRECTS {
                    return fail(f, "image download has too many redirects");
                }
                url = join(&url, &location);
            }
        }
        hop += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    /// Upstream: `media_fetch.zig:256  test "URLs as images_http._url takes
    /// them"`.
    #[test]
    fn urls_as_images_http_takes_them() {
        let mut f = Failure::default();
        let ok = parse_url(
            "https://Example.COM:443/img/c.png?x=%20&y=\u{e4}?z",
            &mut f,
        )
        .unwrap();
        assert_eq!(ok.host, "example.com");
        assert_eq!(ok.target, "/img/c.png?x=%20&y=%C3%A4?z");
        assert_eq!(
            parse_url("https://example.com", &mut f).unwrap().target,
            "/"
        );
        assert_eq!(
            parse_url("https://example.com?", &mut f).unwrap().target,
            "/"
        );
        assert_eq!(
            parse_url("https://example.com/a??", &mut f).unwrap().target,
            "/a??"
        );
        assert_eq!(
            parse_url("https://example.com/[a]\"<", &mut f)
                .unwrap()
                .target,
            "/%5Ba%5D%22%3C"
        );
        let cases: [(&str, &str); 12] = [
            (
                "https://example.com/a b.png",
                "image URL is too long or contains whitespace/control characters",
            ),
            (
                "http://example.com/x.png",
                "image URL must be HTTPS on port 443, without credentials or a fragment",
            ),
            (
                "https://user:pw@example.com/x",
                "image URL must be HTTPS on port 443, without credentials or a fragment",
            ),
            (
                "https://example.com:8443/x",
                "image URL must be HTTPS on port 443, without credentials or a fragment",
            ),
            (
                "https://example.com/x#frag",
                "image URL must be HTTPS on port 443, without credentials or a fragment",
            ),
            (
                "https://example.com\\@evil/x",
                "image URL must be HTTPS on port 443, without credentials or a fragment",
            ),
            (
                "https:///x",
                "image URL must be HTTPS on port 443, without credentials or a fragment",
            ),
            (
                "https://[::1]/x",
                "image URL must be HTTPS on port 443, without credentials or a fragment",
            ),
            ("https://localhost/x", "image URLs must use public internet hosts"),
            ("https://LOCALHOST./x", "image URLs must use public internet hosts"),
            (
                "https://metadata.google.internal/x",
                "image URLs must use public internet hosts",
            ),
            (
                "https://example.com/x",
                "image URLs must use public internet hosts",
            ),
        ];
        for (url, want) in cases {
            f = Failure::default();
            if url == "https://example.com/x" {
                assert!(parse_url(url, &mut f).is_ok());
                continue;
            }
            assert!(parse_url(url, &mut f).is_err(), "{url}");
            assert_eq!(f.text, want, "{url}");
        }
        let long = format!("https://e.com/{}", "a".repeat(MAX_URL_CHARS));
        f = Failure::default();
        assert!(parse_url(&long, &mut f).is_err());
        assert_eq!(
            f.text,
            "image URL is too long or contains whitespace/control characters"
        );
        assert_eq!(
            join("https://e.com/b/a.png?q", "c.png"),
            "https://e.com/b/c.png"
        );
        assert_eq!(join("https://e.com/b/a.png", "/z"), "https://e.com/z");
        assert_eq!(
            join("https://e.com/b/a.png", "//cdn.e.com/z"),
            "https://cdn.e.com/z"
        );
        assert_eq!(join("https://e.com/b", "http://e.com/z"), "http://e.com/z");
    }

    struct Fixtures<'a> {
        pages: &'a [(&'a str, &'a [u8])],
        asked: RefCell<String>,
    }

    impl Via for Fixtures<'_> {
        fn request(
            &self,
            u: &Url,
            max_bytes: usize,
            deadline: i128,
            media_types: &[&str],
            f: &mut Failure,
        ) -> Result<Got, Error> {
            let accept = media_types.join(", ");
            *self.asked.borrow_mut() += &ask(u, &accept);
            let key = format!("{}{}", u.host, u.target);
            for (page_key, page) in self.pages {
                if *page_key == key {
                    return answer(page, max_bytes, deadline, media_types, f);
                }
            }
            fail(f, "image host could not be resolved")
        }
    }

    fn far() -> i128 {
        crate::clock::now_ns() + 60 * 1_000_000_000
    }

    /// Upstream: `media_fetch.zig:322  test "responses as
    /// images_http._request reads them: redirects, types, lengths,
    /// encodings"`.
    #[test]
    fn responses_as_images_http_request_reads_them() {
        let png: &[u8] =
            b"HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: 5\r\n\r\n\x89PNG!";
        let pages: [(&str, &[u8]); 20] = [
            ("e.com/a.png", png),
            (
                "e.com/chunked",
                b"HTTP/1.1 200 OK\r\ncontent-type: Image/JPEG; q=1\r\nTransfer-Encoding: chunked\r\n\r\n3;x\r\n\xff\xd8\xff\r\n2\r\nab\r\n0\r\n\r\n",
            ),
            (
                "e.com/eof",
                b"HTTP/1.0 200 OK\r\nContent-Type: image/jpeg\r\n\r\n\xff\xd8\xffxyz",
            ),
            ("e.com/r1", b"HTTP/1.1 302 Found\r\nLocation: /r2\r\n\r\n"),
            (
                "e.com/r2",
                b"HTTP/1.1 301 Moved\r\nLocation: https://cdn.e.com/b/x\r\n\r\n",
            ),
            (
                "cdn.e.com/b/x",
                b"HTTP/1.1 307 Temporary\r\nLocation: y.png\r\n\r\n",
            ),
            ("cdn.e.com/b/y.png", png),
            ("e.com/loop", b"HTTP/1.1 302 Found\r\nLocation: /loop\r\n\r\n"),
            (
                "e.com/plain",
                b"HTTP/1.1 302 Found\r\nLocation: http://e.com/a.png\r\n\r\n",
            ),
            (
                "e.com/inner",
                b"HTTP/1.1 302 Found\r\nLocation: https://localhost/a.png\r\n\r\n",
            ),
            ("e.com/nowhere", b"HTTP/1.1 302 Found\r\n\r\n"),
            (
                "e.com/404",
                b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n",
            ),
            (
                "e.com/gz",
                b"HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Encoding: gzip\r\nContent-Length: 1\r\n\r\nx",
            ),
            (
                "e.com/html",
                b"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nContent-Length: 1\r\n\r\nx",
            ),
            (
                "e.com/big",
                b"HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: 11\r\n\r\n01234567890",
            ),
            (
                "e.com/bigchunk",
                b"HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nTransfer-Encoding: chunked\r\n\r\n6\r\n012345\r\n6\r\n678901\r\n0\r\n\r\n",
            ),
            (
                "e.com/bigeof",
                b"HTTP/1.1 200 OK\r\nContent-Type: image/png\r\n\r\n01234567890",
            ),
            (
                "e.com/badlen",
                b"HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: +5\r\n\r\n12345",
            ),
            (
                "e.com/short",
                b"HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: 9\r\n\r\n12345",
            ),
            ("e.com/junk", b"SSH-2.0-OpenSSH\r\n\r\n"),
        ];
        let via = Fixtures {
            pages: &pages,
            asked: RefCell::new(String::new()),
        };
        let mut f = Failure::default();
        let one = fetch_via("https://e.com/a.png", 10, far(), IMAGE_MEDIA, &mut f, &via).unwrap();
        assert_eq!(one.data, b"\x89PNG!");
        assert_eq!(one.media, "image/png");
        assert_eq!(
            *via.asked.borrow(),
            "GET /a.png HTTP/1.1\r\nHost: e.com\r\nAccept: image/jpeg, image/png, image/webp\r\nAccept-Encoding: identity\r\nUser-Agent: TensorFold-native\r\nConnection: close\r\n\r\n"
        );
        let ch = fetch_via("https://e.com/chunked", 10, far(), IMAGE_MEDIA, &mut f, &via).unwrap();
        assert_eq!(ch.data, b"\xff\xd8\xffab");
        assert_eq!(ch.media, "image/jpeg");
        assert_eq!(
            fetch_via("https://e.com/eof", 10, far(), IMAGE_MEDIA, &mut f, &via)
                .unwrap()
                .data,
            b"\xff\xd8\xffxyz"
        );
        via.asked.borrow_mut().clear();
        assert_eq!(
            fetch_via("https://e.com/r1", 10, far(), IMAGE_MEDIA, &mut f, &via)
                .unwrap()
                .data,
            b"\x89PNG!"
        );
        assert_eq!(via.asked.borrow().matches("GET ").count(), 4);
        assert!(via
            .asked
            .borrow()
            .contains("GET /b/y.png HTTP/1.1\r\nHost: cdn.e.com\r\n"));
        let refusals: [(&str, &str); 13] = [
            ("https://e.com/loop", "image download has too many redirects"),
            (
                "https://e.com/plain",
                "image URL must be HTTPS on port 443, without credentials or a fragment",
            ),
            ("https://e.com/inner", "image URLs must use public internet hosts"),
            ("https://e.com/nowhere", "image redirect has no destination"),
            ("https://e.com/404", "image download returned HTTP 404"),
            (
                "https://e.com/gz",
                "compressed HTTP image responses are unsupported",
            ),
            (
                "https://e.com/html",
                "image URL content type must be JPEG, PNG or WebP",
            ),
            (
                "https://e.com/big",
                "image response exceeds the encoded byte limit",
            ),
            (
                "https://e.com/bigchunk",
                "image response exceeds the encoded byte limit",
            ),
            (
                "https://e.com/bigeof",
                "image response exceeds the encoded byte limit",
            ),
            (
                "https://e.com/badlen",
                "image response exceeds the encoded byte limit",
            ),
            ("https://e.com/short", "image download failed or timed out"),
            ("https://e.com/junk", "image download failed or timed out"),
        ];
        for (url, want) in refusals {
            f = Failure::default();
            assert!(
                fetch_via(url, 10, far(), IMAGE_MEDIA, &mut f, &via).is_err(),
                "{url}"
            );
            assert_eq!(f.text, want, "{url}");
        }
        f = Failure::default();
        assert!(fetch_via(
            "https://e.com/a.png",
            10,
            crate::clock::now_ns(),
            IMAGE_MEDIA,
            &mut f,
            &via
        )
        .is_err());
        assert_eq!(f.text, "image download timed out");
    }
}
