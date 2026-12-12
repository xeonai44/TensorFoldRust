//! A strict subset of TOML 1.0 for flat settings files: top-level `key =
//! value` lines, the rest refused by line.
//!
//! Port of `zig/src/server/toml_flat.zig` (235 lines). Upstream's `problem`
//! out-parameter is the error value here, and its arena slices are owned.

/// A number keeps its text, ready to be a flag's value: no `_`, and no
/// leading `+` on an integer.
///
/// Upstream: `toml_flat.zig:6  pub const Scalar`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Scalar {
    String(Vec<u8>),
    Integer(Vec<u8>),
    Float(Vec<u8>),
    Boolean(bool),
}

/// A setting's value.
///
/// Upstream: `toml_flat.zig:7  pub const Value`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Value {
    Scalar(Scalar),
    Array(Vec<Vec<u8>>),
}

/// One top-level setting.
///
/// Upstream: `toml_flat.zig:8  pub const Entry`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub key: Vec<u8>,
    pub line: u32,
    pub value: Value,
}

/// Why a text was refused and on which line (1-based).
///
/// Upstream: `toml_flat.zig:11  pub const Problem`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Problem {
    pub line: u32,
    pub message: &'static str,
}

impl std::fmt::Display for Problem {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "line {}: {}", self.line, self.message)
    }
}

impl std::error::Error for Problem {}

/// Top-level `key = value` lines in file order; every text this accepts is
/// valid TOML 1.0 with the same meaning.
///
/// Upstream: `toml_flat.zig:16  pub fn parse`.
///
/// # Errors
/// The [`Problem`] naming the line and reason.
pub fn parse(text: &[u8]) -> Result<Vec<Entry>, Problem> {
    let mut r = Reader {
        text,
        at: 0,
        line: 1,
    };
    if text.starts_with(b"\xef\xbb\xbf") {
        return Err(r.fail("a byte order mark is not TOML 1.0: save the file without one"));
    }
    if std::str::from_utf8(text).is_err() {
        // A line feed is never inside a multi-byte sequence.
        for l in text.split(|&b| b == b'\n') {
            if std::str::from_utf8(l).is_err() {
                break;
            }
            r.line += 1;
        }
        return Err(r.fail("invalid UTF-8"));
    }
    let mut out: Vec<Entry> = Vec::new();
    loop {
        r.blanks();
        if r.done() {
            break;
        }
        if r.line_end()? {
            continue;
        }
        if r.peek() == b'#' {
            r.comment()?;
            continue;
        }
        if r.peek() == b'[' {
            return Err(r.fail("tables are not read: every key is a top-level setting"));
        }
        let line = r.line;
        let key = r.key()?;
        if out.iter().any(|e| e.key == key) {
            return Err(r.fail("key defined twice"));
        }
        r.blanks();
        if r.peek() == b'.' {
            return Err(r.fail("dotted keys are not read: every key is a top-level setting"));
        }
        if r.peek() != b'=' {
            return Err(r.fail("expected '=' after the key"));
        }
        r.at += 1;
        r.blanks();
        let value = r.value()?;
        r.blanks();
        if r.peek() == b'#' {
            r.comment()?;
        }
        if !r.done() && !r.line_end()? {
            return Err(r.fail("unexpected text after the value"));
        }
        out.push(Entry { key, line, value });
    }
    Ok(out)
}

struct Reader<'a> {
    text: &'a [u8],
    at: usize,
    line: u32,
}

impl Reader<'_> {
    fn fail(&self, message: &'static str) -> Problem {
        Problem {
            line: self.line,
            message,
        }
    }

    fn done(&self) -> bool {
        self.at >= self.text.len()
    }

    /// The byte at the cursor, or 0 at the end of the text (a NUL in the text
    /// is refused wherever it can occur).
    fn peek(&self) -> u8 {
        if self.at < self.text.len() {
            self.text[self.at]
        } else {
            0
        }
    }

    fn blanks(&mut self) {
        while self.peek() == b' ' || self.peek() == b'\t' {
            self.at += 1;
        }
    }

    /// Consumes a line end (LF or CRLF) at the cursor; a CR alone is refused.
    fn line_end(&mut self) -> Result<bool, Problem> {
        if self.peek() == b'\r' {
            if self.at + 1 >= self.text.len() || self.text[self.at + 1] != b'\n' {
                return Err(self.fail("a carriage return without a line feed"));
            }
            self.at += 1;
        }
        if self.peek() != b'\n' || self.done() {
            return Ok(false);
        }
        self.at += 1;
        self.line += 1;
        Ok(true)
    }

    fn control(c: u8) -> bool {
        (c < 0x20 && c != b'\t') || c == 0x7f
    }

    /// From `#` to the line end, which stays unread.
    fn comment(&mut self) -> Result<(), Problem> {
        while !self.done()
            && self.peek() != b'\n'
            && !(self.peek() == b'\r'
                && self.at + 1 < self.text.len()
                && self.text[self.at + 1] == b'\n')
        {
            if Self::control(self.peek()) {
                return Err(self.fail("a control character in a comment"));
            }
            self.at += 1;
        }
        Ok(())
    }

    fn key(&mut self) -> Result<Vec<u8>, Problem> {
        if self.peek() == b'"' || self.peek() == b'\'' {
            return self.string();
        }
        let start = self.at;
        while self.peek().is_ascii_alphanumeric() || self.peek() == b'_' || self.peek() == b'-' {
            self.at += 1;
        }
        if self.at == start {
            return Err(self.fail("expected a key"));
        }
        Ok(self.text[start..self.at].to_vec())
    }

    fn value(&mut self) -> Result<Value, Problem> {
        if self.peek() == b'{' {
            return Err(self.fail("inline tables are not read"));
        }
        if self.peek() != b'[' {
            return Ok(Value::Scalar(self.scalar()?));
        }
        self.at += 1;
        let mut items: Vec<Vec<u8>> = Vec::new();
        loop {
            self.gap()?;
            if self.done() {
                return Err(self.fail("unterminated array"));
            }
            if self.peek() == b']' {
                break;
            }
            if self.peek() == b'[' || self.peek() == b'{' {
                return Err(self.fail("nested arrays and inline tables are not read"));
            }
            if self.peek() != b'"' && self.peek() != b'\'' {
                return Err(self.fail("an array holds strings only: quote each item"));
            }
            items.push(self.string()?);
            self.gap()?;
            if self.peek() == b',' {
                self.at += 1;
            } else if self.peek() != b']' {
                return Err(self.fail(if self.done() {
                    "unterminated array"
                } else {
                    "expected ',' or ']' in the array"
                }));
            }
        }
        self.at += 1;
        Ok(Value::Array(items))
    }

    /// Blanks, line ends and comments between an array's items.
    fn gap(&mut self) -> Result<(), Problem> {
        loop {
            self.blanks();
            if self.peek() == b'#' {
                self.comment()?;
            } else if !self.line_end()? {
                return Ok(());
            }
        }
    }

    fn scalar(&mut self) -> Result<Scalar, Problem> {
        if self.peek() == b'"' || self.peek() == b'\'' {
            return Ok(Scalar::String(self.string()?));
        }
        let start = self.at;
        while !self.done() && !b" \t\r\n,]#".contains(&self.peek()) {
            self.at += 1;
        }
        let token = &self.text[start..self.at];
        if token.is_empty() {
            return Err(self.fail("expected a value"));
        }
        if token == b"true" {
            return Ok(Scalar::Boolean(true));
        }
        if token == b"false" {
            return Ok(Scalar::Boolean(false));
        }
        let Some(kind) = number(token) else {
            return Err(self.fail(
                "not a string, a decimal number, true or false (dates, times and 0x, 0o and 0b integers are not read)",
            ));
        };
        let body = if kind == Number::Integer && token[0] == b'+' {
            &token[1..]
        } else {
            token
        };
        let clean: Vec<u8> = body.iter().copied().filter(|&c| c != b'_').collect();
        Ok(if kind == Number::Integer {
            Scalar::Integer(clean)
        } else {
            Scalar::Float(clean)
        })
    }

    /// A basic (`"`) or literal (`'`) string on one line, decoded.
    fn string(&mut self) -> Result<Vec<u8>, Problem> {
        let quote = self.peek();
        let triple: &[u8] = if quote == b'"' { b"\"\"\"" } else { b"'''" };
        if self.text[self.at..].starts_with(triple) {
            return Err(self.fail("multi-line strings are not read"));
        }
        self.at += 1;
        let mut out: Vec<u8> = Vec::new();
        loop {
            if self.done() || self.peek() == b'\n' || self.peek() == b'\r' {
                return Err(self.fail("unterminated string"));
            }
            let c = self.peek();
            if c == quote {
                break;
            }
            if Self::control(c) {
                return Err(self.fail("a control character in a string: write it as an escape"));
            }
            if c != b'\\' || quote == b'\'' {
                out.push(c);
                self.at += 1;
                continue;
            }
            self.at += 1;
            let simple: Option<u8> = match self.peek() {
                b'b' => Some(0x08),
                b't' => Some(b'\t'),
                b'n' => Some(b'\n'),
                b'f' => Some(0x0c),
                b'r' => Some(b'\r'),
                b'"' => Some(b'"'),
                b'\\' => Some(b'\\'),
                _ => None,
            };
            if let Some(s) = simple {
                out.push(s);
                self.at += 1;
                continue;
            }
            let width: usize = match self.peek() {
                b'u' => 4,
                b'U' => 8,
                _ => {
                    return Err(self.fail(
                        "unknown escape in a string (TOML has \\b \\t \\n \\f \\r \\\" \\\\ \\uXXXX \\UXXXXXXXX)",
                    ));
                }
            };
            if self.at + width >= self.text.len() {
                return Err(self.fail("unterminated string"));
            }
            let hex = &self.text[self.at + 1..self.at + 1 + width];
            if !hex.iter().all(u8::is_ascii_hexdigit) {
                return Err(self.fail(BAD_ESCAPE));
            }
            let Ok(text) = std::str::from_utf8(hex) else {
                return Err(self.fail(BAD_ESCAPE));
            };
            let Ok(code) = u32::from_str_radix(text, 16) else {
                return Err(self.fail(BAD_ESCAPE));
            };
            let Some(ch) = char::from_u32(code) else {
                return Err(self.fail(BAD_ESCAPE));
            };
            let mut buf = [0u8; 4];
            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
            // Past the u/U, the hex digits and (as Zig's loop increment did) one more.
            self.at += width + 1;
        }
        self.at += 1;
        Ok(out)
    }
}

const BAD_ESCAPE: &str =
    "a \\u or \\U escape needs 4 or 8 hexadecimal digits of a Unicode scalar value";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Number {
    Integer,
    Float,
}

/// TOML 1.0's decimal integer or float, or none: a sign, digits with `_`
/// only between two, fraction, exponent.
fn number(token: &[u8]) -> Option<Number> {
    let mut s = token;
    if !s.is_empty() && (s[0] == b'+' || s[0] == b'-') {
        s = &s[1..];
    }
    if s == b"inf" || s == b"nan" {
        return Some(Number::Float);
    }
    let whole_end = s
        .iter()
        .position(|&c| b".eE".contains(&c))
        .unwrap_or(s.len());
    let whole = &s[..whole_end];
    if !digits(whole) || (whole.len() > 1 && whole[0] == b'0') {
        return None;
    }
    let mut rest = &s[whole_end..];
    if rest.is_empty() {
        return Some(Number::Integer);
    }
    if rest[0] == b'.' {
        let frac_end = rest
            .iter()
            .position(|&c| b"eE".contains(&c))
            .unwrap_or(rest.len());
        if !digits(&rest[1..frac_end]) {
            return None;
        }
        rest = &rest[frac_end..];
        if rest.is_empty() {
            return Some(Number::Float);
        }
    }
    // Past the e.
    rest = &rest[1..];
    if !rest.is_empty() && (rest[0] == b'+' || rest[0] == b'-') {
        rest = &rest[1..];
    }
    if digits(rest) {
        Some(Number::Float)
    } else {
        None
    }
}

/// One or more digits, with single underscores only between two digits.
fn digits(s: &[u8]) -> bool {
    if s.is_empty() {
        return false;
    }
    for (i, &c) in s.iter().enumerate() {
        if c.is_ascii_digit() {
            continue;
        }
        if c != b'_'
            || i == 0
            || i + 1 == s.len()
            || !s[i - 1].is_ascii_digit()
            || !s[i + 1].is_ascii_digit()
        {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk; the port pins the flat settings, the comments and
    /// the numbers' cleaned text.
    #[test]
    fn flat_settings_parse_in_order() {
        let text = b"# a comment\nmodel = \"qwen\" # trailing\ngpu_layers = 12\nratio = 1.5\nturbo = true\nlist = [\n  \"a\", # one\n  'b',\n]\n";
        let entries = parse(text).expect("entries");
        assert_eq!(entries.len(), 5);
        assert_eq!(entries[0].key, b"model");
        assert_eq!(entries[0].line, 2);
        assert_eq!(
            entries[0].value,
            Value::Scalar(Scalar::String(b"qwen".to_vec()))
        );
        assert_eq!(
            entries[1].value,
            Value::Scalar(Scalar::Integer(b"12".to_vec()))
        );
        assert_eq!(
            entries[2].value,
            Value::Scalar(Scalar::Float(b"1.5".to_vec()))
        );
        assert_eq!(entries[3].value, Value::Scalar(Scalar::Boolean(true)));
        assert_eq!(
            entries[4].value,
            Value::Array(vec![b"a".to_vec(), b"b".to_vec()])
        );
    }

    /// Upstream has no walk; the port pins the escape decoding and the cleaned
    /// numeric text.
    #[test]
    fn strings_decode_and_numbers_clean() {
        let entries = parse(b"s = \"a\\tn\\u00e9\"\nn = +1_000\nf = -2.5e3\n").expect("entries");
        assert_eq!(
            entries[0].value,
            Value::Scalar(Scalar::String("a\tné".as_bytes().to_vec()))
        );
        assert_eq!(
            entries[1].value,
            Value::Scalar(Scalar::Integer(b"1000".to_vec()))
        );
        assert_eq!(
            entries[2].value,
            Value::Scalar(Scalar::Float(b"-2.5e3".to_vec()))
        );
    }

    /// Upstream has no walk; the port pins the refusals and their line numbers.
    #[test]
    fn refusals_name_the_line_and_reason() {
        let cases: &[(&[u8], u32, &str)] = &[
            (
                b"\xef\xbb\xbfa = 1",
                1,
                "a byte order mark is not TOML 1.0: save the file without one",
            ),
            (b"a = 1\na = 2", 2, "key defined twice"),
            (b"a = 1\nb = ", 2, "expected a value"),
            (
                b"[table]",
                1,
                "tables are not read: every key is a top-level setting",
            ),
            (
                b"a.b = 1",
                1,
                "dotted keys are not read: every key is a top-level setting",
            ),
            (b"a = \"x\n", 1, "unterminated string"),
            (b"a = [\"x\"", 1, "unterminated array"),
            (
                b"a = [\"x\", 2]",
                1,
                "an array holds strings only: quote each item",
            ),
            (
                b"a = \"\\q\"",
                1,
                "unknown escape in a string (TOML has \\b \\t \\n \\f \\r \\\" \\\\ \\uXXXX \\UXXXXXXXX)",
            ),
            (b"a = \"\\u00zz\"", 1, BAD_ESCAPE),
            (b"a = 1\rb = 2", 1, "a carriage return without a line feed"),
            (b"a = 1 b", 1, "unexpected text after the value"),
            (
                b"a = 0x10",
                1,
                "not a string, a decimal number, true or false (dates, times and 0x, 0o and 0b integers are not read)",
            ),
            (
                b"a = 01",
                1,
                "not a string, a decimal number, true or false (dates, times and 0x, 0o and 0b integers are not read)",
            ),
            (
                b"a = 1__0",
                1,
                "not a string, a decimal number, true or false (dates, times and 0x, 0o and 0b integers are not read)",
            ),
        ];
        for &(text, line, message) in cases {
            let problem = parse(text).expect_err(std::str::from_utf8(text).unwrap());
            assert_eq!(
                problem,
                Problem { line, message },
                "{:?}",
                std::str::from_utf8(text)
            );
        }
    }

    /// Upstream has no walk; the port pins the UTF-8 gate.
    #[test]
    fn invalid_utf8_is_refused() {
        let problem = parse(b"a = 1\nb = \xff").expect_err("invalid utf-8");
        assert_eq!(
            problem,
            Problem {
                line: 2,
                message: "invalid UTF-8"
            }
        );
    }
}
