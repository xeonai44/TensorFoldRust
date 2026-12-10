//! Query parameters of a request path, decoded as form fields are (`+` is a
//! space, `%XX` a byte).
//!
//! Port of `zig/src/server/query.zig` (66 lines).

use std::borrow::Cow;

/// What a query read refuses: a bad `%` escape in the value, or the name
/// sent more than once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Malformed,
    Repeated,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::Malformed => "Malformed",
            Error::Repeated => "Repeated",
        })
    }
}

impl std::error::Error for Error {}

/// The value of `name` after the `?` (empty without `=`), or none; a name
/// sent twice is [`Error::Repeated`] (query.zig:8).
///
/// # Errors
/// A repeated name, or a malformed escape in the value.
pub fn get<'a>(raw_path: &'a str, name: &str) -> Result<Option<Cow<'a, [u8]>>, Error> {
    let Some(q) = raw_path.find('?') else {
        return Ok(None);
    };
    let mut value: Option<&str> = None;
    for field in raw_path[q + 1..].split('&') {
        let eq = field.find('=').unwrap_or(field.len());
        if !named(&field.as_bytes()[..eq], name.as_bytes()) {
            continue;
        }
        if value.is_some() {
            return Err(Error::Repeated);
        }
        value = Some(if eq == field.len() {
            ""
        } else {
            &field[eq + 1..]
        });
    }
    match value {
        Some(v) => decode(v.as_bytes()).map(Some),
        None => Ok(None),
    }
}

/// A query word as pydantic reads a boolean (`true/t/yes/y/on/1` and
/// `false/f/no/n/off/0`, any case), else none (query.zig:24).
pub fn boolean(text: &[u8]) -> Option<bool> {
    for word in [b"true".as_slice(), b"t", b"yes", b"y", b"on", b"1"] {
        if text.eq_ignore_ascii_case(word) {
            return Some(true);
        }
    }
    for word in [b"false".as_slice(), b"f", b"no", b"n", b"off", b"0"] {
        if text.eq_ignore_ascii_case(word) {
            return Some(false);
        }
    }
    None
}

/// Whether an encoded key decodes to `name`, without allocating; a key with a
/// malformed escape never matches (query.zig:32).
fn named(key: &[u8], name: &[u8]) -> bool {
    let mut i: usize = 0;
    let mut n: usize = 0;
    while i < key.len() {
        let Ok(ch) = byte(key, &mut i) else {
            return false;
        };
        if n == name.len() || name[n] != ch {
            return false;
        }
        n += 1;
    }
    n == name.len()
}

/// The byte at `i`, decoded, with `i` moved past it (query.zig:41).
fn byte(text: &[u8], i: &mut usize) -> Result<u8, Error> {
    let ch = text[*i];
    if ch == b'+' {
        *i += 1;
        return Ok(b' ');
    }
    if ch != b'%' {
        *i += 1;
        return Ok(ch);
    }
    if *i + 2 >= text.len() {
        return Err(Error::Malformed);
    }
    let digit = |b: u8| (b as char).to_digit(16).map(|d| d as u8);
    let hi = digit(text[*i + 1]).ok_or(Error::Malformed)?;
    let lo = digit(text[*i + 2]).ok_or(Error::Malformed)?;
    *i += 3;
    Ok(hi * 16 + lo)
}

/// The decoded value: the text itself when nothing is escaped, else a copy
/// (query.zig:59).
fn decode(text: &[u8]) -> Result<Cow<'_, [u8]>, Error> {
    if !text.iter().any(|b| *b == b'+' || *b == b'%') {
        return Ok(Cow::Borrowed(text));
    }
    let mut out = Vec::with_capacity(text.len());
    let mut i: usize = 0;
    while i < text.len() {
        out.push(byte(text, &mut i)?);
    }
    Ok(Cow::Owned(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A field's value decodes (`+` a space, `%XX` a byte), an empty one
    /// without `=`, and a repeated name refuses (query.zig:8).
    #[test]
    fn the_query_value_decodes_and_a_repeat_refuses() {
        assert_eq!(
            get("/x?a=1&b=2", "a").unwrap().as_deref(),
            Some(b"1".as_slice())
        );
        assert_eq!(get("/x?a", "a").unwrap().as_deref(), Some(b"".as_slice()));
        assert_eq!(
            get("/x?a+b=1", "a b").unwrap().as_deref(),
            Some(b"1".as_slice())
        );
        assert_eq!(
            get("/x?a=%41", "a").unwrap().as_deref(),
            Some(b"A".as_slice())
        );
        assert_eq!(get("/x?a=1&a=2", "a").err(), Some(Error::Repeated));
        assert_eq!(get("/x?a=%4", "a").err(), Some(Error::Malformed));
        assert_eq!(get("/x?a=%zz", "a").err(), Some(Error::Malformed));
        assert_eq!(get("/x", "a").unwrap(), None);
        assert_eq!(get("/x?b=1", "a").unwrap(), None);
    }

    /// The pydantic boolean words, any case, and anything else none
    /// (query.zig:24).
    #[test]
    fn the_boolean_words() {
        for word in ["true", "T", "yes", "Y", "on", "1"] {
            assert_eq!(boolean(word.as_bytes()), Some(true), "{word}");
        }
        for word in ["false", "F", "no", "N", "off", "0"] {
            assert_eq!(boolean(word.as_bytes()), Some(false), "{word}");
        }
        assert_eq!(boolean(b"maybe"), None);
    }
}
