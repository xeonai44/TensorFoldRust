//! Jinja2 tokenizer with Hugging Face's settings: trim_blocks, lstrip_blocks
//! and no trailing newline.
//!
//! Port of `zig/src/core/template/lexer.zig` (380 lines).

use super::unicode as uni;
use std::borrow::Cow;

/// A punctuation operator.
///
/// Upstream: `lexer.zig:6  pub const Op`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Op {
    #[default]
    Add,
    Sub,
    Div,
    Floordiv,
    Mul,
    Mod,
    Pow,
    Tilde,
    Lbracket,
    Rbracket,
    Lparen,
    Rparen,
    Lbrace,
    Rbrace,
    Eq,
    Ne,
    Gt,
    Gteq,
    Lt,
    Lteq,
    Assign,
    Dot,
    Colon,
    Pipe,
    Comma,
    Semicolon,
}

/// A token's kind.
///
/// Upstream: `lexer.zig:8  pub const Tag`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Tag {
    #[default]
    Data,
    VarBegin,
    VarEnd,
    BlockBegin,
    BlockEnd,
    Name,
    String,
    Integer,
    Float,
    Op,
    Eof,
}

/// One token; `text` borrows the source or an unescaped string.
///
/// Upstream: `lexer.zig:10  pub const Token`.
#[derive(Clone, Debug, PartialEq)]
pub struct Token<'a> {
    pub tag: Tag,
    pub text: Cow<'a, [u8]>,
    pub op: Op,
    pub int: i64,
    pub float: f64,
    pub line: u32,
}

impl Default for Token<'_> {
    fn default() -> Token<'static> {
        Token {
            tag: Tag::Data,
            text: Cow::Borrowed(b""),
            op: Op::Add,
            int: 0,
            float: 0.0,
            line: 1,
        }
    }
}

/// A lexing failure; [`Lexer::msg`] says where and why.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SyntaxError;

impl std::fmt::Display for SyntaxError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("template syntax error")
    }
}

impl std::error::Error for SyntaxError {}

const OPS: [(&[u8], Op); 26] = [
    (b"//", Op::Floordiv),
    (b"**", Op::Pow),
    (b"==", Op::Eq),
    (b"!=", Op::Ne),
    (b">=", Op::Gteq),
    (b"<=", Op::Lteq),
    (b"+", Op::Add),
    (b"-", Op::Sub),
    (b"/", Op::Div),
    (b"*", Op::Mul),
    (b"%", Op::Mod),
    (b"~", Op::Tilde),
    (b"[", Op::Lbracket),
    (b"]", Op::Rbracket),
    (b"(", Op::Lparen),
    (b")", Op::Rparen),
    (b"{", Op::Lbrace),
    (b"}", Op::Rbrace),
    (b">", Op::Gt),
    (b"<", Op::Lt),
    (b"=", Op::Assign),
    (b".", Op::Dot),
    (b":", Op::Colon),
    (b"|", Op::Pipe),
    (b",", Op::Comma),
    (b";", Op::Semicolon),
];

fn index_of(hay: &[u8], from: usize, needle: u8) -> Option<usize> {
    hay.get(from..)?
        .iter()
        .position(|&b| b == needle)
        .map(|off| from + off)
}

/// The Jinja2 lexer over one source.
///
/// Upstream: `lexer.zig:29  pub const Lexer`.
pub struct Lexer<'a> {
    s: &'a [u8],
    pos: usize,
    line: u32,
    line_starting: bool,
    tokens: Vec<Token<'a>>,
    /// The last failure's words.
    pub msg: String,
}

impl<'a> Lexer<'a> {
    /// A lexer at the source's start.
    pub fn new(s: &'a [u8]) -> Lexer<'a> {
        Lexer {
            s,
            pos: 0,
            line: 1,
            line_starting: true,
            tokens: Vec::new(),
            msg: String::new(),
        }
    }

    fn fail(&mut self, message: String) -> SyntaxError {
        self.msg = format!("line {}: {message}", self.line);
        SyntaxError
    }

    fn emit(&mut self, t: Token<'a>) {
        let mut tok = t;
        tok.line = self.line;
        self.tokens.push(tok);
    }

    /// Consumes `n` bytes; like Jinja2, a match ending in a newline starts a
    /// line for lstrip_blocks.
    fn skip(&mut self, n: usize) {
        if n == 0 {
            return;
        }
        let s = self.s;
        self.line += s[self.pos..][..n].iter().filter(|&&b| b == b'\n').count() as u32;
        self.line_starting = s[self.pos + n - 1] == b'\n';
        self.pos += n;
    }

    /// The length of the Unicode whitespace run (Python's `\s`) at `from`.
    fn spaces(&self, from: usize) -> usize {
        let mut i = from;
        while i < self.s.len() {
            let mut j = i;
            if !uni::is_space(uni::next(self.s, &mut j)) {
                break;
            }
            i = j;
        }
        i - from
    }

    fn rstripped(text: &[u8]) -> &[u8] {
        let mut end = text.len();
        while end > 0 {
            let mut start = end - 1;
            while start > 0 && text[start] & 0xC0 == 0x80 {
                start -= 1;
            }
            let mut j = start;
            if !uni::is_space(uni::next(text, &mut j)) {
                break;
            }
            end = start;
        }
        &text[..end]
    }

    fn all_space(text: &[u8]) -> bool {
        let mut i: usize = 0;
        while i < text.len() {
            if !uni::is_space(uni::next(text, &mut i)) {
                return false;
            }
        }
        !text.is_empty()
    }

    /// Text before a tag: `-` strips all trailing whitespace; lstrip_blocks
    /// drops a line's indent before `{%` and `{#`.
    fn data(&self, text: &'a [u8], sign: u8, variable: bool) -> &'a [u8] {
        if sign == b'-' {
            return Self::rstripped(text);
        }
        if sign != b'+' && !variable {
            let from = match text.iter().rposition(|&b| b == b'\n') {
                Some(nl) => nl + 1,
                None => 0,
            };
            if (from > 0 || self.line_starting) && Self::all_space(&text[from..]) {
                return &text[..from];
            }
        }
        text
    }

    fn sign_at(&self, at: usize) -> u8 {
        if at < self.s.len() && (self.s[at] == b'-' || self.s[at] == b'+') {
            self.s[at]
        } else {
            0
        }
    }

    fn root(&mut self) -> Result<(), SyntaxError> {
        while self.pos < self.s.len() {
            let s = self.s;
            let mut at = self.pos;
            let mut kind: u8 = 0;
            while let Some(brace) = index_of(s, at, b'{') {
                if brace + 1 < s.len() && b"{%#".contains(&s[brace + 1]) {
                    at = brace;
                    kind = s[brace + 1];
                    break;
                }
                at = brace + 1;
            }
            if kind == 0 {
                self.emit(Token {
                    tag: Tag::Data,
                    text: Cow::Borrowed(&s[self.pos..]),
                    ..Token::default()
                });
                self.skip(s.len() - self.pos);
                return Ok(());
            }
            let sign = self.sign_at(at + 2);
            let text = self.data(&s[self.pos..at], sign, kind == b'{');
            if !text.is_empty() {
                self.emit(Token {
                    tag: Tag::Data,
                    text: Cow::Borrowed(text),
                    ..Token::default()
                });
            }
            let begin = at + 2 + usize::from(sign != 0);
            if kind == b'%' && self.raw(begin)? {
                continue;
            }
            self.skip(begin - self.pos);
            match kind {
                b'#' => self.comment()?,
                b'%' => {
                    self.emit(Token {
                        tag: Tag::BlockBegin,
                        ..Token::default()
                    });
                    self.inside(false)?;
                }
                _ => {
                    self.emit(Token {
                        tag: Tag::VarBegin,
                        ..Token::default()
                    });
                    self.inside(true)?;
                }
            }
        }
        Ok(())
    }

    /// `{% raw %}...{% endraw %}` emits its body as data; the raw tag itself
    /// never trims a newline.
    fn raw(&mut self, begin: usize) -> Result<bool, SyntaxError> {
        let s = self.s;
        let mut i = begin + self.spaces(begin);
        if !s[i..].starts_with(b"raw") {
            return Ok(false);
        }
        i += 3;
        i += self.spaces(i);
        if s[i..].starts_with(b"-%}") {
            i += 3 + self.spaces(i + 3);
        } else if s[i..].starts_with(b"%}") {
            i += 2;
        } else {
            return Ok(false);
        }
        self.skip(i - self.pos);
        let mut k = self.pos;
        while let Some(at) = index_of(s, k, b'{') {
            // Only `{%` starts an endraw tag.
            if at + 1 >= s.len() || s[at + 1] != b'%' {
                k = at + 1;
                continue;
            }
            let sign = self.sign_at(at + 2);
            let mut m = at + 2 + usize::from(sign != 0);
            m += self.spaces(m);
            if !s[m..].starts_with(b"endraw") {
                k = at + 1;
                continue;
            }
            m += 6;
            m += self.spaces(m);
            let Some(close) = self.block_end(m) else {
                k = at + 1;
                continue;
            };
            let body = self.data(&s[self.pos..at], sign, false);
            if !body.is_empty() {
                self.emit(Token {
                    tag: Tag::Data,
                    text: Cow::Borrowed(body),
                    ..Token::default()
                });
            }
            self.skip(close - self.pos);
            return Ok(true);
        }
        Err(self.fail("Missing end of raw directive".to_string()))
    }

    /// End of a block tag at `at` (`+%}`, `-%}` with following whitespace, or
    /// `%}` and one trimmed newline).
    fn block_end(&self, at: usize) -> Option<usize> {
        let rest = &self.s[at..];
        if rest.starts_with(b"+%}") {
            return Some(at + 3);
        }
        if rest.starts_with(b"-%}") {
            return Some(at + 3 + self.spaces(at + 3));
        }
        if rest.starts_with(b"%}") {
            return Some(at + 2 + usize::from(rest.len() > 2 && rest[2] == b'\n'));
        }
        None
    }

    fn comment(&mut self) -> Result<(), SyntaxError> {
        let s = self.s;
        let Some(at) = s[self.pos..]
            .windows(2)
            .position(|w| w == b"#}")
            .map(|off| self.pos + off)
        else {
            return Err(self.fail("Missing end of comment tag".to_string()));
        };
        let sign: u8 = if at > self.pos {
            self.sign_at(at - 1)
        } else {
            0
        };
        let end = at + 2;
        let stop = match sign {
            b'+' => end,
            b'-' => end + self.spaces(end),
            _ => end + usize::from(end < s.len() && s[end] == b'\n'),
        };
        self.skip(stop - self.pos);
        Ok(())
    }

    fn inside(&mut self, variable: bool) -> Result<(), SyntaxError> {
        let mut depth: usize = 0;
        loop {
            if self.pos >= self.s.len() {
                return Err(self.fail("unexpected end of template".to_string()));
            }
            let s = self.s;
            let rest = &s[self.pos..];
            if depth == 0 {
                let close: Option<usize> = if !variable {
                    self.block_end(self.pos)
                } else if rest.starts_with(b"-}}") {
                    Some(self.pos + 3 + self.spaces(self.pos + 3))
                } else if rest.starts_with(b"}}") {
                    Some(self.pos + 2)
                } else {
                    None
                };
                if let Some(end) = close {
                    self.emit(Token {
                        tag: if variable { Tag::VarEnd } else { Tag::BlockEnd },
                        ..Token::default()
                    });
                    self.skip(end - self.pos);
                    return Ok(());
                }
            }
            let ws = self.spaces(self.pos);
            if ws > 0 {
                self.skip(ws);
                continue;
            }
            if self.number()? {
                continue;
            }
            let c = rest[0];
            if c.is_ascii_alphabetic() || c == b'_' {
                let mut n: usize = 1;
                while n < rest.len() && (rest[n].is_ascii_alphanumeric() || rest[n] == b'_') {
                    n += 1;
                }
                self.emit(Token {
                    tag: Tag::Name,
                    text: Cow::Borrowed(&rest[..n]),
                    ..Token::default()
                });
                self.skip(n);
                continue;
            }
            if c == b'\'' || c == b'"' {
                let mut n: usize = 1;
                while n < rest.len() && rest[n] != c {
                    n += if rest[n] == b'\\' && n + 1 < rest.len() {
                        2
                    } else {
                        1
                    };
                }
                if n >= rest.len() {
                    return Err(self.fail(format!("unexpected char '{}'", c as char)));
                }
                let text = self.unescape(&rest[1..n])?;
                self.emit(Token {
                    tag: Tag::String,
                    text,
                    ..Token::default()
                });
                self.skip(n + 1);
                continue;
            }
            let Some(op) = OPS.iter().find(|o| rest.starts_with(o.0)) else {
                return Err(self.fail(format!("unexpected char '{}'", c as char)));
            };
            let op = *op;
            match op.1 {
                Op::Lbrace | Op::Lparen | Op::Lbracket => depth += 1,
                Op::Rbrace | Op::Rparen | Op::Rbracket => {
                    if depth == 0 {
                        return Err(self.fail(format!("unexpected '{}'", c as char)));
                    }
                    depth -= 1;
                }
                _ => {}
            }
            self.emit(Token {
                tag: Tag::Op,
                op: op.1,
                ..Token::default()
            });
            self.skip(op.0.len());
        }
    }

    /// End of a run of `base` digits from `from`, with single underscores
    /// between digits.
    fn digits(s: &[u8], from: usize, base: u8) -> usize {
        let mut i = from;
        while i < s.len() {
            let under = s[i] == b'_';
            let d = if under {
                if i + 1 < s.len() { s[i + 1] } else { break }
            } else {
                s[i]
            };
            if (d as char).to_digit(u32::from(base)).is_none() {
                break;
            }
            i += if under { 2 } else { 1 };
        }
        i
    }

    /// float_re is tried before integer_re, and a float may not follow a dot.
    fn number(&mut self) -> Result<bool, SyntaxError> {
        let s = self.s;
        let p = self.pos;
        if !s[p].is_ascii_digit() {
            return Ok(false);
        }
        if p == 0 || s[p - 1] != b'.' {
            let mut i = Self::digits(s, p, 10);
            let mut is_float = false;
            if i + 1 < s.len() && s[i] == b'.' && s[i + 1].is_ascii_digit() {
                i = Self::digits(s, i + 1, 10);
                is_float = true;
            }
            if i < s.len() && (s[i] == b'e' || s[i] == b'E') {
                let mut k = i + 1;
                if k < s.len() && (s[k] == b'+' || s[k] == b'-') {
                    k += 1;
                }
                if k < s.len() && s[k].is_ascii_digit() {
                    i = Self::digits(s, k, 10);
                    is_float = true;
                }
            }
            if is_float {
                let clean: Vec<u8> = s[p..i].iter().copied().filter(|&b| b != b'_').collect();
                let text = std::str::from_utf8(&clean)
                    .map_err(|_| self.fail("invalid float".to_string()))?;
                let value = text
                    .parse::<f64>()
                    .map_err(|_| self.fail("invalid float".to_string()))?;
                self.emit(Token {
                    tag: Tag::Float,
                    float: value,
                    ..Token::default()
                });
                self.skip(i - p);
                return Ok(true);
            }
        }
        let mut base: u8 = 10;
        let mut start = p;
        let mut i = p + 1;
        if s[p] == b'0' && p + 1 < s.len() {
            let prefixed: u8 = match s[p + 1].to_ascii_lowercase() {
                b'b' => 2,
                b'o' => 8,
                b'x' => 16,
                _ => 0,
            };
            if prefixed != 0 && Self::digits(s, p + 2, prefixed) > p + 2 {
                base = prefixed;
                start = p + 2;
                i = Self::digits(s, start, base);
            } else {
                while i < s.len()
                    && (s[i] == b'0' || (s[i] == b'_' && i + 1 < s.len() && s[i + 1] == b'0'))
                {
                    i += if s[i] == b'_' { 2 } else { 1 };
                }
            }
        } else {
            i = Self::digits(s, p, 10);
        }
        let clean: Vec<u8> = s[start..i].iter().copied().filter(|&b| b != b'_').collect();
        match std::str::from_utf8(&clean)
            .ok()
            .and_then(|t| i64::from_str_radix(t, u32::from(base)).ok())
        {
            Some(n) => self.emit(Token {
                tag: Tag::Integer,
                int: n,
                ..Token::default()
            }),
            None => {
                if base != 10 {
                    return Err(self.fail("non-decimal integer literal out of range".to_string()));
                }
                self.emit(Token {
                    tag: Tag::Integer,
                    text: Cow::Owned(clean),
                    ..Token::default()
                });
            }
        }
        self.skip(i - p);
        Ok(true)
    }

    /// Python's unicode-escape decoding of a literal after backslashreplace,
    /// as Jinja2 does.
    fn unescape(&mut self, text: &'a [u8]) -> Result<Cow<'a, [u8]>, SyntaxError> {
        if !text.contains(&b'\\') {
            return Ok(Cow::Borrowed(text));
        }
        let mut out: Vec<u8> = Vec::new();
        let mut i: usize = 0;
        while i < text.len() {
            if text[i] != b'\\' {
                out.push(text[i]);
                i += 1;
                continue;
            }
            if i + 1 >= text.len() {
                return Err(self.fail("\\ at end of string".to_string()));
            }
            let e = text[i + 1];
            i += 2;
            match e {
                b'\n' => {}
                b'\\' | b'\'' | b'"' => out.push(e),
                b'a' => out.push(7),
                b'b' => out.push(8),
                b'f' => out.push(12),
                b'n' => out.push(b'\n'),
                b'r' => out.push(b'\r'),
                b't' => out.push(b'\t'),
                b'v' => out.push(11),
                b'0'..=b'7' => {
                    let mut v: u32 = u32::from(e - b'0');
                    let mut n: usize = 1;
                    while n < 3 && i < text.len() && (b'0'..=b'7').contains(&text[i]) {
                        v = v * 8 + u32::from(text[i] - b'0');
                        i += 1;
                        n += 1;
                    }
                    uni::encode(&mut out, v);
                }
                b'x' | b'u' | b'U' => {
                    let n: usize = match e {
                        b'x' => 2,
                        b'u' => 4,
                        _ => 8,
                    };
                    if i + n > text.len() {
                        return Err(self.fail(format!("truncated \\{} escape", e as char)));
                    }
                    let hex = std::str::from_utf8(&text[i..][..n])
                        .ok()
                        .and_then(|t| u32::from_str_radix(t, 16).ok());
                    let Some(v) = hex else {
                        return Err(self.fail(format!("truncated \\{} escape", e as char)));
                    };
                    if v > 0x10FFFF || (0xD800..=0xDFFF).contains(&v) {
                        return Err(self.fail("illegal Unicode character".to_string()));
                    }
                    uni::encode(&mut out, v);
                    i += n;
                }
                b'N' => return Err(self.fail("\\N{...} escapes are not supported".to_string())),
                _ => {
                    if e < 0x80 {
                        out.push(b'\\');
                        out.push(e);
                    } else {
                        let mut k = i - 1;
                        let cp = uni::next(text, &mut k);
                        i = k;
                        if cp < 0x100 {
                            out.extend_from_slice(format!("\\x{cp:02x}").as_bytes());
                        } else if cp < 0x10000 {
                            out.extend_from_slice(format!("\\u{cp:04x}").as_bytes());
                        } else {
                            out.extend_from_slice(format!("\\U{cp:08x}").as_bytes());
                        }
                    }
                }
            }
        }
        Ok(Cow::Owned(out))
    }
}

/// Jinja2 turns `\r\n` and `\r` into `\n` and drops one trailing newline
/// before lexing.
///
/// Upstream: `lexer.zig:362  pub fn normalize`.
pub fn normalize(source: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(source.len());
    let mut i: usize = 0;
    while i < source.len() {
        if source[i] == b'\r' {
            out.push(b'\n');
            if i + 1 < source.len() && source[i + 1] == b'\n' {
                i += 1;
            }
        } else {
            out.push(source[i]);
        }
        i += 1;
    }
    if out.last() == Some(&b'\n') {
        out.pop();
    }
    out
}

/// Tokenizes the whole source, ending with an end-of-file token.
///
/// Upstream: `lexer.zig:376  pub fn tokenize`.
///
/// # Errors
/// [`SyntaxError`] with the reason in [`Lexer::msg`].
pub fn tokenize<'a>(l: &mut Lexer<'a>) -> Result<Vec<Token<'a>>, SyntaxError> {
    l.root()?;
    l.emit(Token {
        tag: Tag::Eof,
        ..Token::default()
    });
    Ok(std::mem::take(&mut l.tokens))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tags(l: &[Token<'_>]) -> Vec<Tag> {
        l.iter().map(|t| t.tag).collect()
    }

    /// Upstream has no walk; the port pins the line normalization and a small
    /// variable template.
    #[test]
    fn normalizes_lines_and_tokenizes_a_variable() {
        assert_eq!(normalize(b"a\r\nb\rc\n"), b"a\nb\nc");
        assert_eq!(normalize(b"a\n"), b"a");
        assert_eq!(normalize(b""), b"");

        let mut l = Lexer::new(b"Hello {{ name }}!");
        let toks = tokenize(&mut l).expect("tokens");
        assert_eq!(
            tags(&toks),
            [
                Tag::Data,
                Tag::VarBegin,
                Tag::Name,
                Tag::VarEnd,
                Tag::Data,
                Tag::Eof
            ]
        );
        assert_eq!(&*toks[0].text, b"Hello ");
        assert_eq!(&*toks[2].text, b"name");
        assert_eq!(&*toks[4].text, b"!");
    }

    /// Upstream has no walk; the port pins a block tag, a string escape and a
    /// raw body.
    #[test]
    fn tokenizes_blocks_strings_and_raw() {
        let mut l = Lexer::new(b"{%- if x -%}y{% endif %}");
        let toks = tokenize(&mut l).expect("tokens");
        assert_eq!(
            tags(&toks),
            [
                Tag::BlockBegin,
                Tag::Name,
                Tag::Name,
                Tag::BlockEnd,
                Tag::Data,
                Tag::BlockBegin,
                Tag::Name,
                Tag::BlockEnd,
                Tag::Eof
            ]
        );
        // `-%}` eats the newline-free whitespace and `{%`'s line indentation.
        assert_eq!(&*toks[4].text, b"y");

        let mut l = Lexer::new(b"{{ \"a\\n\" }}");
        let toks = tokenize(&mut l).expect("tokens");
        assert_eq!(toks[1].tag, Tag::String);
        assert_eq!(&*toks[1].text, b"a\n");

        let mut l = Lexer::new(b"A{% raw %}{{ x }}{% endraw %}B");
        let toks = tokenize(&mut l).expect("tokens");
        let data: Vec<&[u8]> = toks
            .iter()
            .filter(|t| t.tag == Tag::Data)
            .map(|t| &*t.text)
            .collect();
        assert_eq!(data, [&b"A"[..], b"{{ x }}", b"B"]);

        let mut l = Lexer::new(b"{# c #}x");
        let toks = tokenize(&mut l).expect("tokens");
        assert_eq!(tags(&toks), [Tag::Data, Tag::Eof]);
        assert_eq!(&*toks[0].text, b"x");
    }

    /// Upstream has no walk; the port pins the numeric forms and the refusals.
    #[test]
    fn tokenizes_numbers_and_refuses_bad_input() {
        let mut l = Lexer::new(b"{{ 1_000 + 0x10 + 1.5e2 }}");
        let toks = tokenize(&mut l).expect("tokens");
        let ints: Vec<i64> = toks
            .iter()
            .filter(|t| t.tag == Tag::Integer)
            .map(|t| t.int)
            .collect();
        assert_eq!(ints, [1000, 16]);
        let floats: Vec<f64> = toks
            .iter()
            .filter(|t| t.tag == Tag::Float)
            .map(|t| t.float)
            .collect();
        assert_eq!(floats, [150.0]);

        let mut l = Lexer::new(b"{{ @ }}");
        assert_eq!(tokenize(&mut l), Err(SyntaxError));
        assert!(l.msg.starts_with("line 1: unexpected char"));
        let mut l = Lexer::new(b"{{ x ");
        assert_eq!(tokenize(&mut l), Err(SyntaxError));
        assert!(l.msg.contains("unexpected end of template"));
    }
}
