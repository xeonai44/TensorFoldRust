//! RFC 7578 multipart/form-data over a body already read: parts as slices of
//! the body, no copies of part bodies.
//!
//! Port of `zig/src/server/multipart.zig` (208 lines).

use std::borrow::Cow;

/// The most parts one body may hold; one more is malformed.
///
/// Upstream: `multipart.zig:6  pub const max_parts`.
pub const MAX_PARTS: usize = 256;

/// The most header bytes one part may carry, its blank line included.
///
/// Upstream: `multipart.zig:8  pub const max_header_bytes`.
pub const MAX_HEADER_BYTES: usize = 8 * 1024;

/// One form part, sliced from the body.
///
/// Upstream: `multipart.zig:10  pub const Part`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Part<'a> {
    /// The `name` parameter of `Content-Disposition: form-data`.
    pub name: Cow<'a, [u8]>,
    /// The `filename` parameter, or none when the part sends none
    /// (`filename*=` is ignored).
    pub filename: Option<Cow<'a, [u8]>>,
    /// The `Content-Type` header value exactly as sent, trimmed.
    pub content_type: Option<&'a [u8]>,
    /// The lower-cased type/subtype without parameters; none when the header
    /// is absent or empty.
    pub media: Option<Cow<'a, [u8]>>,
    pub body: &'a [u8],
}

impl<'a> Part<'a> {
    fn empty() -> Part<'a> {
        Part {
            name: Cow::Borrowed(b""),
            filename: None,
            content_type: None,
            media: None,
            body: b"",
        }
    }
}

/// A malformed multipart body.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Malformed;

impl std::fmt::Display for Malformed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("malformed multipart body")
    }
}

impl std::error::Error for Malformed {}

fn index_of(text: &[u8], from: usize, needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return None;
    }
    text.get(from..)?
        .windows(needle.len())
        .position(|w| w == needle)
        .map(|off| from + off)
}

fn index_of_scalar(text: &[u8], from: usize, byte: u8) -> Option<usize> {
    text.get(from..)?
        .iter()
        .position(|&b| b == byte)
        .map(|off| from + off)
}

fn trim_start<'a>(s: &'a [u8], set: &[u8]) -> &'a [u8] {
    let mut i = 0;
    while i < s.len() && set.contains(&s[i]) {
        i += 1;
    }
    &s[i..]
}

fn trim_end<'a>(s: &'a [u8], set: &[u8]) -> &'a [u8] {
    let mut j = s.len();
    while j > 0 && set.contains(&s[j - 1]) {
        j -= 1;
    }
    &s[..j]
}

fn trim<'a>(s: &'a [u8], set: &[u8]) -> &'a [u8] {
    trim_end(trim_start(s, set), set)
}

/// The `boundary` parameter of a Content-Type header (quoted or token, 1..70
/// characters), or none.
///
/// Upstream: `multipart.zig:23  pub fn boundary`.
pub fn boundary(content_type: &[u8]) -> Option<&[u8]> {
    let semi = index_of_scalar(content_type, 0, b';')?;
    let mut it = Params {
        text: &content_type[semi..],
        pos: 0,
    };
    while let Ok(Some(p)) = it.next() {
        if !p.key.eq_ignore_ascii_case(b"boundary") {
            continue;
        }
        if p.value.is_empty() || p.value.len() > 70 || p.value[p.value.len() - 1] == b' ' {
            return None;
        }
        for &ch in p.value {
            if !boundary_char(ch) || (ch == b' ' && !p.quoted) {
                return None;
            }
        }
        return Some(p.value);
    }
    None
}

/// RFC 2046 bchars: a quoted boundary may also hold spaces, but not as its
/// last character.
fn boundary_char(ch: u8) -> bool {
    ch.is_ascii_alphanumeric() || b"'()+_,-./:=? ".contains(&ch)
}

/// The parts of `body` in order; names and media borrow the body unless they
/// need unescaping or lower-casing.
///
/// Upstream: `multipart.zig:41  pub fn parse`.
///
/// # Errors
/// [`Malformed`] for an empty boundary or a body that is not multipart.
pub fn parse<'a>(body: &'a [u8], bound: &[u8]) -> Result<Vec<Part<'a>>, Malformed> {
    if bound.is_empty() {
        return Err(Malformed);
    }
    let mut parts = Vec::new();
    let mut d = delimiter(body, 0, bound).ok_or(Malformed)?;
    while !d.close {
        if parts.len() == MAX_PARTS {
            return Err(Malformed);
        }
        let mut head = headers(body, d.next)?;
        let next = delimiter(body, head.start, bound).ok_or(Malformed)?;
        head.part.body = &body[head.start..body_end(body, head.start, next.line)];
        parts.push(head.part);
        d = next;
    }
    Ok(parts)
}

struct Delimiter {
    /// Where the `--boundary` line starts.
    line: usize,
    /// Where the next part's headers start (after the line break).
    next: usize,
    /// Whether this is the close delimiter `--boundary--`.
    close: bool,
}

/// The first `--boundary` line start, `--` if it closes, then blanks and a
/// CRLF, LF or (to close) the end; else none.
fn delimiter(body: &[u8], from: usize, bound: &[u8]) -> Option<Delimiter> {
    let mut pos = from + 2;
    while let Some(at) = index_of(body, pos, bound) {
        let line = at - 2;
        if &body[line..at] != b"--" || (line != 0 && body[line - 1] != b'\n') {
            pos = at + 1;
            continue;
        }
        let mut i = at + bound.len();
        let close = body[i..].starts_with(b"--");
        if close {
            i += 2;
        }
        while i < body.len() && (body[i] == b' ' || body[i] == b'\t') {
            i += 1;
        }
        if close && i == body.len() {
            return Some(Delimiter {
                line,
                next: i,
                close: true,
            });
        }
        if body[i..].starts_with(b"\r\n") {
            return Some(Delimiter {
                line,
                next: i + 2,
                close,
            });
        }
        if body[i..].starts_with(b"\n") {
            return Some(Delimiter {
                line,
                next: i + 1,
                close,
            });
        }
        pos = at + 1;
    }
    None
}

/// Where a part body that starts at `start` ends, given the next delimiter
/// line: before its CRLF or LF.
fn body_end(body: &[u8], start: usize, line: usize) -> usize {
    // The blank line after the headers was the delimiter's own line break.
    if line <= start {
        return start;
    }
    let mut end = line - 1;
    if end > start && body[end - 1] == b'\r' {
        end -= 1;
    }
    end
}

struct Head<'a> {
    part: Part<'a>,
    start: usize,
}

/// One part's headers from `at`: the part without its body, and where its
/// body starts.
fn headers(body: &[u8], at: usize) -> Result<Head<'_>, Malformed> {
    let mut part = Part::empty();
    let mut disposition = false;
    let mut typed = false;
    let mut pos = at;
    loop {
        let window = &body[..body.len().min(at + MAX_HEADER_BYTES)];
        let nl = index_of_scalar(window, pos, b'\n').ok_or(Malformed)?;
        let line = trim_end(&body[pos..nl], b"\r");
        pos = nl + 1;
        if line.is_empty() {
            break;
        }
        // No obsolete header folding.
        if line[0] == b' ' || line[0] == b'\t' {
            return Err(Malformed);
        }
        let colon = index_of_scalar(line, 0, b':').ok_or(Malformed)?;
        let name = &line[..colon];
        let value = trim(&line[colon + 1..], b" \t");
        if name.eq_ignore_ascii_case(b"Content-Disposition") {
            if disposition {
                return Err(Malformed);
            }
            disposition = true;
            form_data(value, &mut part)?;
        } else if name.eq_ignore_ascii_case(b"Content-Type") {
            if typed {
                return Err(Malformed);
            }
            typed = true;
            part.content_type = Some(value);
            part.media = media(value);
        }
    }
    if !disposition {
        return Err(Malformed);
    }
    Ok(Head { part, start: pos })
}

/// The `name` and `filename` of a `form-data` disposition into `part`.
fn form_data<'a>(value: &'a [u8], part: &mut Part<'a>) -> Result<(), Malformed> {
    let semi = index_of_scalar(value, 0, b';').unwrap_or(value.len());
    if !trim(&value[..semi], b" \t").eq_ignore_ascii_case(b"form-data") {
        return Err(Malformed);
    }
    let mut named = false;
    let mut it = Params {
        text: &value[semi..],
        pos: 0,
    };
    while let Some(p) = it.next()? {
        if p.key.eq_ignore_ascii_case(b"name") {
            if named {
                return Err(Malformed);
            }
            named = true;
            part.name = unescape(p);
        } else if p.key.eq_ignore_ascii_case(b"filename") {
            if part.filename.is_some() {
                return Err(Malformed);
            }
            part.filename = Some(unescape(p));
        }
    }
    if !named {
        return Err(Malformed);
    }
    Ok(())
}

/// The lower-cased type/subtype of a Content-Type value, or none when it is
/// empty.
fn media(value: &[u8]) -> Option<Cow<'_, [u8]>> {
    let semi = index_of_scalar(value, 0, b';').unwrap_or(value.len());
    let kind = trim(&value[..semi], b" \t");
    if kind.is_empty() {
        return None;
    }
    if kind.iter().any(u8::is_ascii_uppercase) {
        return Some(Cow::Owned(kind.to_ascii_lowercase()));
    }
    Some(Cow::Borrowed(kind))
}

/// A quoted value with `\"` and `\\` decoded; other backslashes stay, as
/// Windows paths arrive unescaped.
fn unescape(p: Param<'_>) -> Cow<'_, [u8]> {
    if !p.quoted || !p.value.contains(&b'\\') {
        return Cow::Borrowed(p.value);
    }
    let mut out = Vec::with_capacity(p.value.len());
    let mut i: usize = 0;
    while i < p.value.len() {
        let ch = p.value[i];
        if ch == b'\\'
            && i + 1 < p.value.len()
            && (p.value[i + 1] == b'"' || p.value[i + 1] == b'\\')
        {
            i += 1;
        }
        out.push(p.value[i]);
        i += 1;
    }
    Cow::Owned(out)
}

struct Param<'a> {
    key: &'a [u8],
    value: &'a [u8],
    quoted: bool,
}

/// `; key=value` parameters, values as tokens or quoted strings (still
/// escaped).
struct Params<'a> {
    text: &'a [u8],
    pos: usize,
}

impl<'a> Params<'a> {
    fn skip(&mut self) {
        while self.pos < self.text.len()
            && (self.text[self.pos] == b' ' || self.text[self.pos] == b'\t')
        {
            self.pos += 1;
        }
    }

    fn next(&mut self) -> Result<Option<Param<'a>>, Malformed> {
        self.skip();
        while self.pos < self.text.len() && self.text[self.pos] == b';' {
            self.pos += 1;
            self.skip();
        }
        if self.pos == self.text.len() {
            return Ok(None);
        }
        let key_start = self.pos;
        while self.pos < self.text.len() && !b"=; \t".contains(&self.text[self.pos]) {
            self.pos += 1;
        }
        let key = &self.text[key_start..self.pos];
        self.skip();
        if key.is_empty() || self.pos == self.text.len() || self.text[self.pos] != b'=' {
            return Err(Malformed);
        }
        self.pos += 1;
        self.skip();
        if self.pos < self.text.len() && self.text[self.pos] == b'"' {
            let start = self.pos + 1;
            let mut i = start;
            while i < self.text.len() && self.text[i] != b'"' {
                if self.text[i] == b'\\' && i + 1 < self.text.len() {
                    i += 1;
                }
                i += 1;
            }
            if i == self.text.len() {
                return Err(Malformed);
            }
            self.pos = i + 1;
            self.skip();
            if self.pos < self.text.len() && self.text[self.pos] != b';' {
                return Err(Malformed);
            }
            return Ok(Some(Param {
                key,
                value: &self.text[start..i],
                quoted: true,
            }));
        }
        let start = self.pos;
        while self.pos < self.text.len() && self.text[self.pos] != b';' {
            self.pos += 1;
        }
        let value = trim_end(&self.text[start..self.pos], b" \t");
        if value.is_empty() {
            return Err(Malformed);
        }
        Ok(Some(Param {
            key,
            value,
            quoted: false,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk; the port pins a two-part body keeping slices
    /// and unescaping names.
    #[test]
    fn a_two_part_body_keeps_slices_and_unescapes_names() {
        let body = b"--XyZ\r\nContent-Disposition: form-data; name=\"a\"; filename=\"c:\\\\tmp\\\\f.bin\"\r\nContent-Type: image/PNG\r\n\r\nhello\r\n--XyZ\r\nContent-Disposition: form-data; name=b\r\n\r\nworld\r\n--XyZ--\r\n";
        let bound = boundary(b"multipart/form-data; boundary=XyZ").expect("boundary");
        assert_eq!(bound, b"XyZ");
        let parts = parse(body, bound).expect("parts");
        assert_eq!(parts.len(), 2);
        assert_eq!(&*parts[0].name, b"a");
        assert_eq!(parts[0].filename.as_deref(), Some(&b"c:\\tmp\\f.bin"[..]));
        assert_eq!(parts[0].content_type, Some(&b"image/PNG"[..]));
        assert_eq!(parts[0].media.as_deref(), Some(&b"image/png"[..]));
        assert_eq!(parts[0].body, b"hello");
        assert_eq!(&*parts[1].name, b"b");
        assert_eq!(parts[1].filename, None);
        assert_eq!(parts[1].body, b"world");
    }

    /// Upstream has no walk; the port pins the boundary parameter's rules.
    #[test]
    fn the_boundary_is_the_valid_parameter() {
        assert_eq!(
            boundary(b"multipart/form-data; boundary=XyZ"),
            Some(&b"XyZ"[..])
        );
        assert_eq!(
            boundary(b"multipart/form-data; boundary=\"a b\""),
            Some(&b"a b"[..])
        );
        assert_eq!(boundary(b"multipart/form-data"), None);
        assert_eq!(boundary(b"multipart/form-data; boundary="), None);
        assert_eq!(boundary(b"multipart/form-data; boundary=\"abc \""), None);
        let mut long = b"multipart/form-data; boundary=".to_vec();
        long.extend_from_slice(&[b'a'; 71]);
        assert_eq!(boundary(&long), None);
        assert_eq!(boundary(b"multipart/form-data; boundary=a*b"), None);
    }

    /// Upstream has no walk; the port pins the malformed refusals.
    #[test]
    fn malformed_bodies_are_refused() {
        assert_eq!(parse(b"", b"X").err(), Some(Malformed));
        assert_eq!(
            parse(
                b"--X\r\nContent-Disposition: form-data; name=a\r\n\r\nbody",
                b"X"
            )
            .err(),
            Some(Malformed)
        );
        assert_eq!(
            parse(
                b"--X\r\nContent-Type: text/plain\r\n\r\nbody\r\n--X--\r\n",
                b"X"
            )
            .err(),
            Some(Malformed)
        );
        assert_eq!(
            parse(
                b"--X\r\nContent-Disposition: form-data;\r\n name=a\r\n\r\nbody\r\n--X--\r\n",
                b"X"
            )
            .err(),
            Some(Malformed)
        );
        assert_eq!(
            parse(
                b"--X\r\nContent-Disposition: form-data; name=a; name=b\r\n\r\nbody\r\n--X--\r\n",
                b"X"
            )
            .err(),
            Some(Malformed)
        );
    }
}
