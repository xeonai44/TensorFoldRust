//! GLM-OCR's OCR reader: the model card's text prompt, and the page as one
//! block with tables and math normalized.
//!
//! Port of `zig/src/families/glm_ocr/ocr.zig` (206 lines).

use tensorfold_core::ocr_html;

use crate::config as c;
use crate::processor;

/// The model card's text recognition prompt.
pub const PROMPT: &str = "Text Recognition:";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Page,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OcrBlock {
    pub content: String,
    pub quad: Option<()>,
    pub kind: Kind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Size {
    pub width: usize,
    pub height: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PreparedImage<'a> {
    pub pixels: &'a [f32],
    pub gh: u32,
    pub gw: u32,
    pub tokens: u32,
    pub hash: u64,
    pub frame: Size,
}

/// The prepared image the tower reads, with its frame: the resized size,
/// one patch a grid cell.
///
/// Upstream: `ocr.zig  pub fn prepared`.
#[must_use]
pub fn prepared(p: &processor::Prepared) -> PreparedImage<'_> {
    let gh = (p.geometry.h / c::PATCH) as u32;
    let gw = (p.geometry.w / c::PATCH) as u32;
    PreparedImage {
        pixels: &p.pixels,
        gh,
        gw,
        tokens: p.geometry.tokens() as u32,
        hash: p.hash,
        frame: Size {
            width: gw as usize * c::PATCH,
            height: gh as usize * c::PATCH,
        },
    }
}

/// The page as one `.page` block (no geometry); empty text is an empty page.
///
/// Upstream: `ocr.zig  pub fn parse`.
#[must_use]
pub fn parse(text: &str) -> Vec<OcrBlock> {
    let page = text.trim_matches(|ch: char| ch.is_ascii_whitespace());
    if page.is_empty() {
        return Vec::new();
    }
    vec![OcrBlock {
        content: String::from_utf8(markdown(page.as_bytes())).expect("UTF-8 in, UTF-8 out"),
        quad: None,
        kind: Kind::Page,
    }]
}

const MAX_TICK: usize = 64;

fn trim_ws(text: &[u8]) -> &[u8] {
    let mut a = 0;
    let mut b = text.len();
    while a < b && text[a].is_ascii_whitespace() {
        a += 1;
    }
    while b > a && text[b - 1].is_ascii_whitespace() {
        b -= 1;
    }
    &text[a..b]
}

fn trim_end_ws(text: &[u8]) -> &[u8] {
    let mut b = text.len();
    while b > 0 && text[b - 1].is_ascii_whitespace() {
        b -= 1;
    }
    &text[..b]
}

fn trim_start_ws(text: &[u8]) -> &[u8] {
    let mut a = 0;
    while a < text.len() && text[a].is_ascii_whitespace() {
        a += 1;
    }
    &text[a..]
}

fn markdown(page: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    split(&mut out, page, true, &mut prose);
    out
}

fn split(
    out: &mut Vec<u8>,
    text: &[u8],
    tables: bool,
    each: &mut dyn FnMut(&mut Vec<u8>, &[u8]),
) {
    let mut scanner = Scanner {
        page: text,
        failed: [false; MAX_TICK],
        paragraph: 0,
        unclosed_table: !tables,
    };
    let mut start = 0usize;
    let mut i = 0usize;
    while i < text.len() {
        let s = scanner.at(i);
        if s.code {
            each(out, &text[start..i]);
            out.extend_from_slice(&text[i..s.end]);
            start = s.end;
        }
        i = s.end;
    }
    each(out, &text[start..]);
}

struct Span {
    end: usize,
    code: bool,
}

struct Scanner<'a> {
    page: &'a [u8],
    failed: [bool; MAX_TICK],
    paragraph: usize,
    unclosed_table: bool,
}

impl Scanner<'_> {
    fn at(&mut self, i: usize) -> Span {
        let page = self.page;
        if i == 0 || page[i - 1] == b'\n' {
            if let Some(end) = fence(page, i) {
                return Span { end, code: true };
            }
        }
        if page[i] == b'<' && !self.unclosed_table && page[i..].starts_with(b"<table") {
            if let Some(pos) = find(page, i, b"</table>") {
                return Span {
                    end: pos + b"</table>".len(),
                    code: false,
                };
            }
            self.unclosed_table = true;
        }
        if page[i] != b'`' {
            return Span {
                end: i + 1,
                code: false,
            };
        }
        let k = run(page, i, b'`');
        if i >= self.paragraph {
            self.paragraph = paragraph_end(page, i);
            self.failed = [false; MAX_TICK];
        }
        if k < MAX_TICK && !self.failed[k] {
            let within = &page[..self.paragraph];
            let mut j = i + k;
            while let Some(closer) = find(within, j, b"`") {
                let r = run(within, closer, b'`');
                if r == k {
                    return Span {
                        end: closer + r,
                        code: true,
                    };
                }
                j = closer + r;
            }
            self.failed[k] = true;
        }
        Span {
            end: i + k,
            code: false,
        }
    }
}

fn find(text: &[u8], from: usize, needle: &[u8]) -> Option<usize> {
    if from > text.len() {
        return None;
    }
    text[from..]
        .windows(needle.len())
        .position(|w| w == needle)
        .map(|p| p + from)
}

fn find_byte(text: &[u8], from: usize, ch: u8) -> Option<usize> {
    if from >= text.len() {
        return None;
    }
    text[from..].iter().position(|&b| b == ch).map(|p| p + from)
}

fn paragraph_end(page: &[u8], i: usize) -> usize {
    let mut at = i;
    while let Some(nl) = find_byte(page, at, b'\n') {
        let next = nl + 1;
        let line_end = find_byte(page, next, b'\n').unwrap_or(page.len());
        let line = &page[next..line_end];
        if trim_ws(line).is_empty() || opens(page, next).is_some() {
            return next;
        }
        at = line_end;
    }
    page.len()
}

struct Fence {
    ch: u8,
    n: usize,
    at: usize,
}

fn opens(page: &[u8], i: usize) -> Option<Fence> {
    let mut j = i;
    while j < page.len() && j - i < 3 && page[j] == b' ' {
        j += 1;
    }
    if j >= page.len() || (page[j] != b'`' && page[j] != b'~') {
        return None;
    }
    let n = run(page, j, page[j]);
    if n >= 3 {
        Some(Fence {
            ch: page[j],
            n,
            at: j,
        })
    } else {
        None
    }
}

fn fence(page: &[u8], i: usize) -> Option<usize> {
    let f = opens(page, i)?;
    let Some(mut at) = find_byte(page, f.at, b'\n') else {
        return Some(page.len());
    };
    loop {
        let line_end = find_byte(page, at + 1, b'\n').unwrap_or(page.len());
        let line = &page[at + 1..line_end];
        let indent = run(&line[..line.len().min(3)], 0, b' ');
        let r = run(line, indent, f.ch);
        if r >= f.n && trim_ws(&line[indent + r..]).is_empty() {
            return Some(line_end);
        }
        if line_end == page.len() {
            return Some(page.len());
        }
        at = line_end;
    }
}

fn run(text: &[u8], i: usize, ch: u8) -> usize {
    let mut j = i;
    while j < text.len() && text[j] == ch {
        j += 1;
    }
    j - i
}

fn prose(out: &mut Vec<u8>, text: &[u8]) {
    let mut rest = text;
    while let Some(open) = find(rest, 0, b"<table") {
        let Some(close) = find(rest, open, b"</table>") else {
            break;
        };
        let end = close + b"</table>".len();
        let mut html = Vec::new();
        split(&mut html, &rest[open..end], false, &mut math);
        match ocr_html::parse(&html) {
            Ok(t) => {
                math(out, &rest[..open]);
                if !out.is_empty() {
                    separate(out);
                }
                if t.spanned {
                    out.extend_from_slice(&ocr_html::normalized(&t));
                } else {
                    out.extend_from_slice(&ocr_html::pipe(&t));
                }
                rest = &rest[end..];
                if !trim_ws(rest).is_empty() {
                    separate(out);
                    rest = trim_start_ws(rest);
                }
            }
            Err(_) => {
                math(out, &rest[..open]);
                out.extend_from_slice(&html);
                rest = &rest[end..];
            }
        }
    }
    math(out, rest);
}

fn separate(out: &mut Vec<u8>) {
    let n = trim_end_ws(out).len();
    out.truncate(n);
    if !out.is_empty() {
        out.extend_from_slice(b"\n\n");
    }
}

fn math(out: &mut Vec<u8>, text: &[u8]) {
    let mut open_paren = true;
    let mut open_bracket = true;
    let mut i = 0usize;
    while i < text.len() {
        if text[i] == b'\\' && i + 1 < text.len() && (text[i + 1] == b'[' || text[i + 1] == b'(') {
            let display = text[i + 1] == b'[';
            let searching = if display {
                &mut open_bracket
            } else {
                &mut open_paren
            };
            if *searching {
                if let Some(end) = find(text, i + 2, if display { b"\\]" } else { b"\\)" }) {
                    let delimiter = if display { &b"$$"[..] } else { b"$" };
                    out.extend_from_slice(delimiter);
                    out.extend_from_slice(&text[i + 2..end]);
                    out.extend_from_slice(delimiter);
                    i = end + 2;
                    continue;
                }
                *searching = false;
            }
        }
        out.push(text[i]);
        i += 1;
    }
}

