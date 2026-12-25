//! A block's normalized Markdown as plain-text lines, and its tables' byte
//! ranges (docs/api.md OCR: Estimates).
//!
//! Port of `zig/src/server/ocr/markdown.zig` (560 lines). The allocator
//! arguments become owned `Vec`s; the byte-range scanner keeps upstream's
//! one-pass bounds.

use tensorfold_core::ocr_html::{self, Cell, ParseError, Table};

/// The byte range of one table in the content; `html`: an HTML `<table>`,
/// else a GFM pipe table.
///
/// Upstream: `markdown.zig:8  pub const Found`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Found {
    pub start: usize,
    pub end: usize,
    pub html: bool,
}

/// The content's plain-text lines: markup gone, blank lines dropped.
///
/// Upstream: `markdown.zig:11  pub fn plainLines`.
pub fn plain_lines(content: &[u8]) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    let mut sc = Scanner::new(content);
    while let Some(item) = sc.next() {
        match item {
            Item::Text(line) => keep(&mut out, &text_line(line), true),
            Item::Verbatim(line) => keep(&mut out, line, false),
            Item::Table(f) => {
                if f.html {
                    html_rows(&mut out, &content[f.start..f.end]);
                } else {
                    pipe_rows(&mut out, &content[f.start..f.end]);
                }
            }
        }
    }
    out
}

/// Every table in the content in order, found by the scanner `plainLines`
/// uses (none inside code or math).
///
/// Upstream: `markdown.zig:24  pub fn tables`.
pub fn tables(content: &[u8]) -> Vec<Found> {
    let mut out = Vec::new();
    let mut sc = Scanner::new(content);
    while let Some(item) = sc.next() {
        if let Item::Table(f) = item {
            out.push(f);
        }
    }
    out
}

/// A GFM pipe table (a `Found` range that is not HTML) as an `ocr_html`
/// table: the header row first, cells cleaned.
///
/// Upstream: `markdown.zig:37  pub fn pipeTable`.
///
/// # Errors
/// [`ParseError::Malformed`] for an empty table or one past the grid limits.
pub fn pipe_table(table: &[u8]) -> Result<Table, ParseError> {
    let mut rows: Vec<&[u8]> = Vec::new();
    for (n, raw) in table.split(|&b| b == b'\n').enumerate() {
        if n != 1 {
            rows.push(trim(raw));
        }
    }
    let cols = if rows.is_empty() {
        0
    } else {
        Cells::count(rows[0])
    };
    if cols == 0 || cols > ocr_html::MAX_COLS as usize || rows.len() > ocr_html::MAX_ROWS as usize
    {
        return Err(ParseError::Malformed);
    }
    let mut cells = Vec::with_capacity(rows.len() * cols);
    for (r, row) in rows.iter().enumerate() {
        let mut cs = Cells::init(row);
        for c in 0..cols {
            let text = match cs.next() {
                Some(cell) => cell_text(cell, true),
                None => Vec::new(),
            };
            cells.push(Cell {
                text,
                row: r as u32,
                col: c as u32,
                rows: 1,
                cols: 1,
                head: r == 0,
            });
        }
    }
    Ok(Table {
        rows: rows.len() as u32,
        cols: cols as u32,
        cells,
        spanned: false,
    })
}

fn keep(out: &mut Vec<Vec<u8>>, line: &[u8], trimmed: bool) {
    let t = trim_st(line, b" \t");
    if t.is_empty() {
        return;
    }
    out.push(if trimmed { t.to_vec() } else { line.to_vec() });
}

/// One ordinary line: heading markers dropped, a list marker kept, the rest
/// through the inline cleaner.
///
/// Upstream: `markdown.zig:69  fn textLine`.
fn text_line(raw: &[u8]) -> Vec<u8> {
    let mut t = trim(raw);
    if let Some(rest) = heading(t) {
        t = rest;
    }
    let marker = list_marker(t);
    let body = clean(&t[marker.len()..], 0, false);
    let mut out = Vec::with_capacity(marker.len() + body.len());
    out.extend_from_slice(marker);
    out.extend_from_slice(&body);
    out
}

/// The heading text after 1-6 `#` and a space, its closing `#` run removed;
/// None when the line is no ATX heading.
///
/// Upstream: `markdown.zig:81  fn heading`.
fn heading(t: &[u8]) -> Option<&[u8]> {
    let mut n = 0;
    while n < t.len() && t[n] == b'#' {
        n += 1;
    }
    if n == 0 || n > 6 || (n < t.len() && t[n] != b' ' && t[n] != b'\t') {
        return None;
    }
    let mut rest = trim(&t[n..]);
    let close = trim_end(rest, b"#");
    if close.is_empty() {
        return Some(b"");
    }
    if close.len() < rest.len()
        && (close[close.len() - 1] == b' ' || close[close.len() - 1] == b'\t')
    {
        rest = trim(close);
    }
    Some(rest)
}

/// A leading `-`, `*`, `+` or `1.`/`1)` list marker with its space (kept:
/// it is on the page), or "".
///
/// Upstream: `markdown.zig:91  fn listMarker`.
fn list_marker(t: &[u8]) -> &[u8] {
    if t.len() >= 2 && b"-*+".contains(&t[0]) && (t[1] == b' ' || t[1] == b'\t') {
        return &t[..2];
    }
    let mut n = 0;
    while n < t.len() && n < 9 && t[n].is_ascii_digit() {
        n += 1;
    }
    if n > 0
        && n + 1 < t.len()
        && (t[n] == b'.' || t[n] == b')')
        && (t[n + 1] == b' ' || t[n + 1] == b'\t')
    {
        return &t[..n + 2];
    }
    b""
}

fn pipe_rows(out: &mut Vec<Vec<u8>>, table: &[u8]) {
    for (row, raw) in table.split(|&b| b == b'\n').enumerate() {
        if row == 1 {
            continue;
        }
        let mut line = Vec::new();
        let mut cells = Cells::init(trim(raw));
        let mut first = true;
        while let Some(cell) = cells.next() {
            if !first {
                line.push(b'\t');
            }
            first = false;
            line.extend_from_slice(&cell_text(cell, false));
        }
        keep(out, &line, false);
    }
}

/// An HTML table's rows through `ocr_html`; one it cannot parse is read as
/// ordinary lines instead.
///
/// Upstream: `markdown.zig:121  fn htmlRows`.
fn html_rows(out: &mut Vec<Vec<u8>>, table: &[u8]) {
    match ocr_html::parse(table) {
        Ok(mut parsed) => {
            // per cell, before the cells join: a `$` never pairs across
            // cells, as in a pipe row
            for c in &mut parsed.cells {
                c.text = without_math(&c.text);
            }
            for row in ocr_html::rows_text(&parsed) {
                keep(out, &row, false);
            }
        }
        Err(ParseError::Malformed) => {
            for line in table.split(|&b| b == b'\n') {
                keep(out, &text_line(line), true);
            }
        }
    }
}

/// HTML cell text as line replies carry it: literal (no Markdown escapes),
/// only math losing its `$`/`$$`.
///
/// Upstream: `markdown.zig:143  fn withoutMath`.
fn without_math(text: &[u8]) -> Vec<u8> {
    if !text.contains(&b'$') {
        return text.to_vec();
    }
    let mut out = Vec::new();
    let mut no_close = false;
    let mut i = 0;
    while i < text.len() {
        if text[i] != b'$' {
            out.push(text[i]);
            i += 1;
            continue;
        }
        let span = math_span(text, i, &mut no_close);
        out.extend_from_slice(span.body);
        i = span.end;
    }
    out
}

/// The cells of one pipe-table row, its outer pipes dropped; as cmark-gfm,
/// a `|` right after a `\` is escaped.
///
/// Upstream: `markdown.zig:170  const Cells`.
struct Cells<'a> {
    rest: Option<&'a [u8]>,
}

impl<'a> Cells<'a> {
    fn init(row: &'a [u8]) -> Cells<'a> {
        let mut r = row;
        if r.first() == Some(&b'|') {
            r = &r[1..];
        }
        if !r.is_empty() && r[r.len() - 1] == b'|' && !pipe_escaped(r, r.len() - 1) {
            r = &r[..r.len() - 1];
        }
        Cells { rest: Some(r) }
    }

    fn next(&mut self) -> Option<&'a [u8]> {
        let r = self.rest?;
        for i in 0..r.len() {
            if r[i] == b'|' && !pipe_escaped(r, i) {
                self.rest = Some(&r[i + 1..]);
                return Some(&r[..i]);
            }
        }
        self.rest = None;
        Some(r)
    }

    fn count(row: &'a [u8]) -> usize {
        let mut c = Cells::init(row);
        let mut n = 0;
        while c.next().is_some() {
            n += 1;
        }
        n
    }
}

/// One pipe-table cell's text: GFM drops the backslash before each `|` (in
/// code and math too), then inline rules.
///
/// Upstream: `markdown.zig:200  fn cellText`.
fn cell_text(cell: &[u8], keep_math: bool) -> Vec<u8> {
    let t = trim(cell);
    let mut bare = Vec::with_capacity(t.len());
    for (i, &ch) in t.iter().enumerate() {
        if ch == b'\\' && i + 1 < t.len() && t[i + 1] == b'|' {
            continue;
        }
        bare.push(ch);
    }
    clean(&bare, 0, keep_math)
}

/// GFM's table rule (cmark-gfm `escaped_char = [\\][|]`): the `|` at
/// `s[i]` is escaped when `\` is right before it.
///
/// Upstream: `markdown.zig:214  fn pipeEscaped`.
fn pipe_escaped(s: &[u8], i: usize) -> bool {
    i > 0 && s[i - 1] == b'\\'
}

/// Whether `s[i]` follows an odd run of backslashes.
///
/// Upstream: `markdown.zig:219  fn escaped`.
fn escaped(s: &[u8], i: usize) -> bool {
    let mut n = 0;
    while n < i && s[i - 1 - n] == b'\\' {
        n += 1;
    }
    n % 2 == 1
}

/// Upstream: `markdown.zig:225  fn trim`.
fn trim(s: &[u8]) -> &[u8] {
    trim_end(trim_start(s, b" \t\r"), b" \t\r")
}

/// Upstream: `markdown.zig:229  fn trimStart` (inlined from `std.mem.trim`).
fn trim_start<'a>(s: &'a [u8], set: &[u8]) -> &'a [u8] {
    let mut i = 0;
    while i < s.len() && set.contains(&s[i]) {
        i += 1;
    }
    &s[i..]
}

/// Upstream: `markdown.zig:229  fn trimEnd` (inlined from `std.mem.trim`).
fn trim_end<'a>(s: &'a [u8], set: &[u8]) -> &'a [u8] {
    let mut j = s.len();
    while j > 0 && set.contains(&s[j - 1]) {
        j -= 1;
    }
    &s[..j]
}

fn trim_st<'a>(s: &'a [u8], set: &[u8]) -> &'a [u8] {
    trim_end(trim_start(s, set), set)
}

/// What the scanner yields: an ordinary line, a code or math line kept as
/// written, or a table's byte range.
///
/// Upstream: `markdown.zig:233  const Item`.
enum Item<'a> {
    Text(&'a [u8]),
    Verbatim(&'a [u8]),
    Table(Found),
}

/// A line scanner over docs/api.md OCR: Reader Markdown: fenced code, `$$`
/// blocks, HTML and pipe tables, other lines.
///
/// Upstream: `markdown.zig:236  const Scanner`.
struct Scanner<'a> {
    src: &'a [u8],
    pos: usize,
    fence: Option<(u8, usize)>,
    math: bool,
    no_table_close: bool,
}

struct Line<'a> {
    text: &'a [u8],
    next: usize,
}

impl<'a> Scanner<'a> {
    fn new(src: &'a [u8]) -> Scanner<'a> {
        Scanner {
            src,
            pos: 0,
            fence: None,
            math: false,
            no_table_close: false,
        }
    }

    fn line_at(&self, pos: usize) -> Line<'a> {
        let end = self.src[pos..]
            .iter()
            .position(|&b| b == b'\n')
            .map_or(self.src.len(), |off| pos + off);
        let text = trim_end(&self.src[pos..end], b"\r");
        Line {
            text,
            next: (end + 1).min(self.src.len()),
        }
    }

    /// Where a slice of the source starts in it.
    fn offset(&self, part: &[u8]) -> usize {
        part.as_ptr() as usize - self.src.as_ptr() as usize
    }

    fn next(&mut self) -> Option<Item<'a>> {
        while self.pos < self.src.len() {
            let l = self.line_at(self.pos);
            let t = trim(l.text);
            self.pos = l.next;
            if let Some((ch, len)) = self.fence {
                if t.len() >= len && t.iter().all(|&b| b == ch) {
                    self.fence = None;
                    continue;
                }
                return Some(Item::Verbatim(l.text));
            }
            if self.math {
                if let Some(inner) = t.strip_suffix(b"$$") {
                    self.math = false;
                    let inner = trim(inner);
                    if !inner.is_empty() {
                        return Some(Item::Verbatim(inner));
                    }
                    continue;
                }
                return Some(Item::Verbatim(t));
            }
            if let Some(f) = fence_open(t) {
                self.fence = Some((t[0], f));
                continue;
            }
            if let Some(rest) = t.strip_prefix(b"$$") {
                if let Some(inner) = rest.strip_suffix(b"$$") {
                    return Some(Item::Verbatim(trim(inner)));
                }
                self.math = true;
                return Some(Item::Verbatim(trim(rest)));
            }
            if starts_html_table(t) && !self.no_table_close {
                let start = self.offset(t);
                if let Some(close) = index_of_ignore_case(self.src, start, b"</table>") {
                    self.pos = close + b"</table>".len();
                    return Some(Item::Table(Found {
                        start,
                        end: self.pos,
                        html: true,
                    }));
                }
                self.no_table_close = true;
            }
            if t.contains(&b'|') && l.next < self.src.len() {
                let d = self.line_at(l.next);
                if delimiter_row(trim(d.text), Cells::count(t)) {
                    let mut end = d.next;
                    let dt = trim(d.text);
                    let mut last = self.offset(dt) + dt.len();
                    while end < self.src.len() {
                        let r = self.line_at(end);
                        let rt = trim(r.text);
                        if rt.is_empty() || !rt.contains(&b'|') {
                            break;
                        }
                        last = self.offset(rt) + rt.len();
                        end = r.next;
                    }
                    self.pos = end;
                    return Some(Item::Table(Found {
                        start: self.offset(t),
                        end: last,
                        html: false,
                    }));
                }
            }
            return Some(Item::Text(l.text));
        }
        None
    }
}

/// The fence length when `t` opens a fenced code block (3+ backticks or
/// tildes; a backtick fence's info has none).
///
/// Upstream: `markdown.zig:326  fn fenceOpen`.
fn fence_open(t: &[u8]) -> Option<usize> {
    if t.len() < 3 || (t[0] != b'`' && t[0] != b'~') {
        return None;
    }
    let mut n = 0;
    while n < t.len() && t[n] == t[0] {
        n += 1;
    }
    if n < 3 || (t[0] == b'`' && t[n..].contains(&b'`')) {
        return None;
    }
    Some(n)
}

/// Upstream: `markdown.zig:334  fn startsHtmlTable`.
fn starts_html_table(t: &[u8]) -> bool {
    if t.len() < 6 || !t[..6].eq_ignore_ascii_case(b"<table") {
        return false;
    }
    t.len() == 6 || t[6] == b'>' || t[6] == b'/' || t[6].is_ascii_whitespace()
}

/// Upstream: `markdown.zig:339  fn indexOfIgnoreCase`.
fn index_of_ignore_case(s: &[u8], start: usize, needle: &[u8]) -> Option<usize> {
    if start > s.len() || needle.len() > s.len() - start {
        return None;
    }
    (start..=s.len() - needle.len()).find(|&i| s[i..i + needle.len()].eq_ignore_ascii_case(needle))
}

/// Whether `t` is a GFM delimiter row (`:?-+:?` cells, a pipe somewhere)
/// with `cells` cells.
///
/// Upstream: `markdown.zig:347  fn delimiterRow`.
fn delimiter_row(t: &[u8], cells: usize) -> bool {
    if !t.contains(&b'|') {
        return false;
    }
    let mut it = Cells::init(t);
    let mut n = 0;
    while let Some(raw) = it.next() {
        n += 1;
        let mut c = trim(raw);
        if c.first() == Some(&b':') {
            c = &c[1..];
        }
        if c.last() == Some(&b':') {
            c = &c[..c.len() - 1];
        }
        if c.is_empty() || !c.iter().all(|&b| b == b'-') {
            return false;
        }
    }
    n == cells
}

/// The deepest link-in-link the cleaner unwraps; a deeper `[` stays literal.
///
/// Upstream: `markdown.zig:362  const max_depth`.
const MAX_DEPTH: u8 = 4;

/// One emphasis delimiter run in the output: where it sits, its length,
/// what it may do and how much a match removed.
///
/// Upstream: `markdown.zig:365  const Run`.
struct Run {
    at: usize,
    len: usize,
    ch: u8,
    open: bool,
    close: bool,
    left: usize,
    remove: usize,
}

/// Inline markup removed: emphasis, code ticks, math dollars (unless
/// `keep_math`), link syntax, escapes, entities.
///
/// Upstream: `markdown.zig:368  fn clean`.
fn clean(s: &[u8], depth: u8, keep_math: bool) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::new();
    let mut runs: Vec<Run> = Vec::new();
    let mut no_dollar_close = false;
    let pairs = Pairs::init(s);
    let mut i = 0;
    while i < s.len() {
        let ch = s[i];
        if ch == b'\\' && i + 1 < s.len() && is_punct(s[i + 1]) {
            out.push(s[i + 1]);
            i += 2;
        } else if ch == b'`' {
            let span = code_span(s, i);
            out.extend_from_slice(span.body);
            i = span.end;
        } else if ch == b'$' {
            let span = math_span(s, i, &mut no_dollar_close);
            if keep_math {
                out.extend_from_slice(&s[i..span.end]);
            } else {
                out.extend_from_slice(span.body);
            }
            i = span.end;
        } else if (ch == b'[' || (ch == b'!' && i + 1 < s.len() && s[i + 1] == b'['))
            && depth < MAX_DEPTH
        {
            let open = if ch == b'!' { i + 1 } else { i };
            if let Some(l) = link(s, &pairs, open) {
                let text = clean(l.text, depth + 1, keep_math);
                out.extend_from_slice(&text);
                i = l.end;
            } else {
                out.push(ch);
                i += 1;
            }
        } else if ch == b'*' || ch == b'_' {
            let mut n = 1;
            while i + n < s.len() && s[i + n] == ch {
                n += 1;
            }
            let prev = if i > 0 { s[i - 1] } else { b' ' };
            let next = if i + n < s.len() { s[i + n] } else { b' ' };
            let left =
                !is_space(next) && (!is_punct(next) || is_space(prev) || is_punct(prev));
            let right =
                !is_space(prev) && (!is_punct(prev) || is_space(next) || is_punct(next));
            let open = if ch == b'*' {
                left
            } else {
                left && (!right || is_punct(prev))
            };
            let close = if ch == b'*' {
                right
            } else {
                right && (!left || is_punct(next))
            };
            runs.push(Run {
                at: out.len(),
                len: n,
                ch,
                open,
                close,
                left: n,
                remove: 0,
            });
            out.extend_from_slice(&s[i..i + n]);
            i += n;
        } else if ch == b'&' {
            if let Some(e) = entity(s, i) {
                out.extend_from_slice(&e.text[..e.len]);
                i = e.end;
            } else {
                out.push(ch);
                i += 1;
            }
        } else {
            out.push(ch);
            i += 1;
        }
    }
    match_runs(&mut runs);
    let mut res = Vec::new();
    let mut from = 0;
    for r in &runs {
        res.extend_from_slice(&out[from..r.at]);
        res.extend_from_slice(&out[r.at + r.remove..r.at + r.len]);
        from = r.at + r.len;
    }
    res.extend_from_slice(&out[from..]);
    res
}

/// Pairs closers with the nearest open run of the same character, as
/// CommonMark does without its rule of three.
///
/// Upstream: `markdown.zig:432  fn match`.
fn match_runs(runs: &mut [Run]) {
    let mut stack: Vec<usize> = Vec::new();
    let mut bottom = [0usize; 2];
    for i in 0..runs.len() {
        let b_idx = usize::from(runs[i].ch == b'_');
        while runs[i].close && runs[i].left > 0 {
            let mut k = stack.len();
            while k > bottom[b_idx] && runs[stack[k - 1]].ch != runs[i].ch {
                k -= 1;
            }
            if k == bottom[b_idx] {
                bottom[b_idx] = stack.len();
                break;
            }
            let o = stack[k - 1];
            let n = runs[o].left.min(runs[i].left);
            runs[o].left -= n;
            runs[i].left -= n;
            runs[o].remove += n;
            runs[i].remove += n;
            if runs[o].left > 0 {
                stack.truncate(k);
            } else {
                stack.truncate(k - 1);
            }
            for x in &mut bottom {
                *x = (*x).min(stack.len());
            }
        }
        if runs[i].open && runs[i].left > 0 {
            stack.push(i);
        }
    }
}

struct Span<'a> {
    body: &'a [u8],
    end: usize,
}

/// A code span's body (one padding space trimmed each side), or the
/// backtick run itself when it never closes.
///
/// Upstream: `markdown.zig:458  fn codeSpan`.
fn code_span(s: &[u8], i: usize) -> Span<'_> {
    let mut n = 0;
    while i + n < s.len() && s[i + n] == b'`' {
        n += 1;
    }
    let mut j = i + n;
    while j < s.len() {
        if s[j] != b'`' {
            j += 1;
            continue;
        }
        let mut m = 0;
        while j + m < s.len() && s[j + m] == b'`' {
            m += 1;
        }
        if m == n {
            let mut body = &s[i + n..j];
            if body.len() >= 2
                && body[0] == b' '
                && body[body.len() - 1] == b' '
                && !body.iter().all(|&b| b == b' ')
            {
                body = &body[1..body.len() - 1];
            }
            return Span {
                body,
                end: j + m,
            };
        }
        j += m;
    }
    Span {
        body: &s[i..i + n],
        end: i + n,
    }
}

/// Inline `$$...$$` or `$...$` math's LaTeX, or a literal `$` when it opens
/// nothing (`$` before a space, `$5`-style text).
///
/// Upstream: `markdown.zig:481  fn mathSpan`.
fn math_span<'a>(s: &'a [u8], i: usize, no_close: &mut bool) -> Span<'a> {
    if i + 1 < s.len() && s[i + 1] == b'$' {
        if let Some(rel) = s[i + 2..].windows(2).position(|w| w == b"$$") {
            let j = i + 2 + rel;
            return Span {
                body: trim(&s[i + 2..j]),
                end: j + 2,
            };
        }
        return Span {
            body: &s[i..i + 2],
            end: i + 2,
        };
    }
    if i + 1 < s.len() && !is_space(s[i + 1]) && !*no_close {
        let mut j = i + 2;
        while j < s.len() {
            if s[j] != b'$' || is_space(s[j - 1]) || escaped(s, j) {
                j += 1;
                continue;
            }
            if j + 1 < s.len() && s[j + 1].is_ascii_digit() {
                j += 1;
                continue;
            }
            return Span {
                body: &s[i + 1..j],
                end: j + 1,
            };
        }
        *no_close = true;
    }
    Span {
        body: &s[i..i + 1],
        end: i + 1,
    }
}

struct Link<'a> {
    text: &'a [u8],
    end: usize,
}

/// `[text](target)` at `s[i]` (the `[`): its text and the index after the
/// `)`.
///
/// Upstream: `markdown.zig:502  fn link`.
fn link<'a>(s: &'a [u8], pairs: &Pairs, i: usize) -> Option<Link<'a>> {
    let close = pairs.of(i)?;
    if close + 1 >= s.len() || s[close + 1] != b'(' {
        return None;
    }
    let end = pairs.of(close + 1)?;
    Some(Link {
        text: &s[i + 1..close],
        end: end + 1,
    })
}

/// Each `[` and `(` with the bracket that closes it, nesting counted and
/// escaped brackets skipped, in one pass.
///
/// Upstream: `markdown.zig:511  const Pairs`.
struct Pairs {
    close: Vec<usize>,
}

const NONE: usize = usize::MAX;

impl Pairs {
    fn init(s: &[u8]) -> Pairs {
        if !s.contains(&b'[') {
            return Pairs { close: Vec::new() };
        }
        let mut close = vec![NONE; s.len()];
        let mut brackets: Vec<usize> = Vec::new();
        let mut parens: Vec<usize> = Vec::new();
        let mut j = 0;
        while j < s.len() {
            match s[j] {
                b'\\' => j += 1,
                b'[' => brackets.push(j),
                b'(' => parens.push(j),
                b']' => {
                    if let Some(o) = brackets.pop() {
                        close[o] = j;
                    }
                }
                b')' => {
                    if let Some(o) = parens.pop() {
                        close[o] = j;
                    }
                }
                _ => {}
            }
            j += 1;
        }
        Pairs { close }
    }

    fn of(&self, i: usize) -> Option<usize> {
        let c = *self.close.get(i)?;
        if c == NONE { None } else { Some(c) }
    }
}

struct Entity {
    text: [u8; 4],
    len: usize,
    end: usize,
}

/// A character reference at `s[i]`: the five XML names or a numeric one, as
/// UTF-8 in `buf`.
///
/// Upstream: `markdown.zig:547  fn entity`.
fn entity(s: &[u8], i: usize) -> Option<Entity> {
    // a name past 9 bytes is no reference: never scan further
    let window = &s[i + 1..s.len().min(i + 11)];
    let semi_rel = window.iter().position(|&b| b == b';')?;
    let semi = i + 1 + semi_rel;
    let name = &s[i + 1..semi];
    for (n, c) in [
        (&b"lt"[..], b'<'),
        (b"gt", b'>'),
        (b"amp", b'&'),
        (b"quot", b'"'),
        (b"apos", b'\''),
    ] {
        if name == n {
            let mut text = [0u8; 4];
            text[0] = c;
            return Some(Entity {
                text,
                len: 1,
                end: semi + 1,
            });
        }
    }
    if name.len() < 2 || name[0] != b'#' {
        return None;
    }
    let hex = name[1] == b'x' || name[1] == b'X';
    let digits = if hex { &name[2..] } else { &name[1..] };
    let text_digits = std::str::from_utf8(digits).ok()?;
    let cp = u32::from_str_radix(text_digits, if hex { 16 } else { 10 }).ok()?;
    if cp == 0 {
        return None;
    }
    let ch = char::from_u32(cp)?;
    let mut text = [0u8; 4];
    let len = ch.encode_utf8(&mut text).len();
    Some(Entity {
        text,
        len,
        end: semi + 1,
    })
}

fn is_space(c: u8) -> bool {
    c == b' ' || c == b'\t' || c == b'\n' || c == b'\r'
}

fn is_punct(c: u8) -> bool {
    c < 0x80 && c.is_ascii_graphic() && !c.is_ascii_alphanumeric()
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_core::ocr_html::{self, Cell, Table};

    fn expect_lines(content: &[u8], want: &[&str]) {
        let got = plain_lines(content);
        assert_eq!(got.len(), want.len(), "want {want:?}, got {got:?}");
        for (w, g) in want.iter().zip(got.iter()) {
            assert_eq!(*w, String::from_utf8_lossy(g));
        }
    }

    #[test]
    fn heading_markers_are_removed() {
        // upstream markdown_test.zig:12
        expect_lines(b"# Title", &["Title"]);
        expect_lines(b"## Section two ##", &["Section two"]);
        expect_lines(b"###### Six", &["Six"]);
        expect_lines(b"####### seven is text", &["####### seven is text"]);
        expect_lines(b"#hashtag and C#", &["#hashtag and C#"]);
        expect_lines(b"## **Bold** heading", &["Bold heading"]);
    }

    #[test]
    fn emphasis_markers_are_removed_literal_stars_and_underscores_kept() {
        // upstream markdown_test.zig:21
        expect_lines(
            b"**bold** and *it* and _u_ and __s__ and ***both***",
            &["bold and it and u and s and both"],
        );
        expect_lines(b"snake_case_name stays", &["snake_case_name stays"]);
        expect_lines(b"5 * 3 = 15", &["5 * 3 = 15"]);
        expect_lines(b"an *unclosed star", &["an *unclosed star"]);
        expect_lines(
            b"a **nested *inner* run** ends",
            &["a nested inner run ends"],
        );
        expect_lines(
            b"escaped \\*not emphasis\\*",
            &["escaped *not emphasis*"],
        );
    }

    #[test]
    fn inline_code_keeps_its_text_without_ticks() {
        // upstream markdown_test.zig:31
        expect_lines(b"use `a*b_c` here", &["use a*b_c here"]);
        expect_lines(b"double `` a ` b `` ticks", &["double a ` b ticks"]);
        expect_lines(b"an `unclosed tick", &["an `unclosed tick"]);
    }

    #[test]
    fn links_and_images_keep_their_text() {
        // upstream markdown_test.zig:37
        expect_lines(
            b"see [the *docs*](http://x/y_(z)) now",
            &["see the docs now"],
        );
        expect_lines(b"![alt text](img.png)", &["alt text"]);
        expect_lines(
            b"a [1] reference and [x] (y) stay",
            &["a [1] reference and [x] (y) stay"],
        );
        expect_lines(b"a &lt;b&gt; &amp; &#233;&#x20AC;", &["a <b> & \u{e9}\u{20ac}"]);
    }

    #[test]
    fn list_markers_are_kept() {
        // upstream markdown_test.zig:45
        expect_lines(
            b"- item **one**\n* star\n+ plus\n1. first\n12) twelfth",
            &["- item one", "* star", "+ plus", "1. first", "12) twelfth"],
        );
        expect_lines(b"  - indented", &["- indented"]);
    }

    #[test]
    fn fenced_code_keeps_its_lines_verbatim() {
        // upstream markdown_test.zig:51
        expect_lines(
            b"before\n```zig\nconst x = *y_z*;\n\n  indented `tick`\n```\nafter",
            &[
                "before",
                "const x = *y_z*;",
                "  indented `tick`",
                "after",
            ],
        );
        expect_lines(
            b"~~~~\n| not | a |\n|---|---|\n~~~~",
            &["| not | a |", "|---|---|"],
        );
        expect_lines(b"```inline code``` stays text", &["inline code stays text"]);
    }

    #[test]
    fn math_keeps_its_latex_without_dollars() {
        // upstream markdown_test.zig:60
        expect_lines(
            b"$$\nE = mc^2\n\\frac{a}{b}\n$$",
            &["E = mc^2", "\\frac{a}{b}"],
        );
        expect_lines(b"$$x^2 + y_1$$", &["x^2 + y_1"]);
        expect_lines(b"$$ a_1\nb_2 $$", &["a_1", "b_2"]);
        expect_lines(
            b"area $\\pi r^2$ and $$\\sum_i x_i$$ here",
            &["area \\pi r^2 and \\sum_i x_i here"],
        );
        expect_lines(b"costs $5 and $10 today", &["costs $5 and $10 today"]);
    }

    #[test]
    fn a_pipe_table_is_one_line_a_row_cells_joined_by_tabs() {
        // upstream markdown_test.zig:69
        expect_lines(
            b"| A | B |\n| --- | :-: |\n| 1 | **2** |\n|  | x \\| y |",
            &["A\tB", "1\t2", "\tx | y"],
        );
        expect_lines(
            b"Name | Qty\n-|-\napple | 3\n\nafter",
            &["Name\tQty", "apple\t3", "after"],
        );
        expect_lines(b"| a &lt;b | c |\n| --- | --- |", &["a <b\tc"]);
        // a delimiter row with the wrong cell count is not a table
        expect_lines(b"| a | b |\n| --- |", &["| a | b |", "| --- |"]);
    }

    #[test]
    fn an_html_table_is_one_line_a_row_a_spanned_cell_once() {
        // upstream markdown_test.zig:83
        expect_lines(
            b"<table><tr><th colspan=\"2\">Head</th></tr>\n<tr><td>a</td><td>b &amp; c</td></tr></table>",
            &["Head\t", "a\tb & c"],
        );
        expect_lines(
            b"<TABLE>\n<tr><td rowspan=\"2\">x</td><td>1</td></tr><tr><td>2</td></tr>\n</TABLE> tail",
            &["x\t1", "\t2", "tail"],
        );
    }

    #[test]
    fn lines_empty_after_trimming_are_dropped() {
        // upstream markdown_test.zig:93
        expect_lines(b"a\n\n   \n\t\nb\r\n  \t  \n", &["a", "b"]);
        expect_lines(b"", &[]);
        expect_lines(b"# \n- ", &["-"]);
    }

    #[test]
    fn tables_are_found_as_byte_ranges_none_inside_code() {
        // upstream markdown_test.zig:101
        let pipe_table = b"| A | B |\n|---|---|\n| 1 | 2 |";
        let html_table = b"<table><tr><td>x</td></tr></table>";
        let content = [
            b"Intro\n\n  ".as_slice(),
            pipe_table,
            b"\n\nMiddle\n",
            html_table,
            b"\n```\n| c | d |\n|---|---|\n```\n$$\n|x|\n|-|\n$$\nEnd",
        ]
        .concat();
        let found = tables(&content);
        assert_eq!(found.len(), 2);
        assert_eq!(&content[found[0].start..found[0].end], pipe_table);
        assert!(!found[0].html);
        assert_eq!(&content[found[1].start..found[1].end], html_table);
        assert!(found[1].html);
        assert_eq!(tables(b"no tables | here\njust text").len(), 0);
    }

    #[test]
    fn an_html_table_that_does_not_parse_is_read_as_text() {
        // upstream markdown_test.zig:123
        expect_lines(b"<table>\n</table>\nafter", &["<table>", "</table>", "after"]);
    }

    #[test]
    fn many_unclosed_dollars_and_tables_stay_literal_in_one_pass() {
        // upstream markdown_test.zig:128
        let mut line: Vec<u8> = Vec::new();
        for _ in 0..40_000 {
            line.extend_from_slice(b"$x <b ");
        }
        let got = plain_lines(&line);
        assert_eq!(got.len(), 1);
        assert_eq!(String::from_utf8_lossy(&got[0]), String::from_utf8_lossy(trim(&line)));
        let mut tab: Vec<u8> = Vec::new();
        for _ in 0..40_000 {
            tab.extend_from_slice(b"<table>\n");
        }
        assert_eq!(tables(&tab).len(), 0);
    }

    #[test]
    fn many_unmatched_brackets_and_ampersands_stay_literal_in_one_pass() {
        // upstream markdown_test.zig:144
        let units = [&b"["[..], b"[a](", b"&", b"&amp x"];
        let mut content: Vec<u8> = Vec::new();
        for unit in units {
            for _ in 0..100_000 {
                content.extend_from_slice(unit);
            }
            content.push(b'\n');
        }
        let got = plain_lines(&content);
        assert_eq!(got.len(), units.len());
        for (line, g) in content.split(|&b| b == b'\n').take(got.len()).zip(got.iter()) {
            assert_eq!(
                String::from_utf8_lossy(trim(line)),
                String::from_utf8_lossy(g)
            );
        }
        expect_lines(
            b"[a [b](c) d](e) \\[x](y) [p](q(r)s)",
            &["a b d [x](y) p"],
        );
        expect_lines(b"&#x1F600; &amp;&lt; &abcdefghij;", &["\u{1f600} &< &abcdefghij;"]);
    }

    #[test]
    fn table_cell_text_survives_the_pipe_form_as_lines_and_read_back_as_html() {
        // upstream markdown_test.zig:170
        let texts: [&[u8]; 9] = [
            b"[x](y)",
            b"a\\|b",
            b"*not bold*",
            b"`tick`",
            b"back\\slash",
            b"snake_case _x_",
            b"$x_{1}|y$ and $$a*b$$",
            b"costs $5",
            b"a<b &lt;",
        ];
        let cells: Vec<Cell> = texts
            .iter()
            .enumerate()
            .map(|(k, text)| Cell {
                text: text.to_vec(),
                row: 0,
                col: k as u32,
                rows: 1,
                cols: 1,
                head: true,
            })
            .collect();
        let table = Table {
            rows: 1,
            cols: texts.len() as u32,
            cells,
            spanned: false,
        };
        let md_table = ocr_html::pipe(&table);
        let lines = plain_lines(&md_table);
        assert_eq!(lines.len(), 1);
        assert_eq!(
            String::from_utf8_lossy(&lines[0]),
            "[x](y)\ta\\|b\t*not bold*\t`tick`\tback\\slash\tsnake_case _x_\tx_{1}|y and a*b\tcosts $5\ta<b &lt;"
        );
        let back = pipe_table(&md_table).unwrap();
        for (c, text) in back.cells.iter().zip(texts.iter()) {
            assert_eq!(c.text, *text);
        }
        assert_eq!(ocr_html::normalized(&table), ocr_html::normalized(&back));
    }

    #[test]
    fn backslash_runs_before_a_pipe_keep_the_columns_and_the_cell_text_in_math_and_out() {
        // upstream markdown_test.zig:204
        let cases: [(&[u8], &str); 8] = [
            (b"$a|b$", "a|b"),
            (b"$a\\|b$", "a\\|b"),
            (b"$a\\\\|b$", "a\\\\|b"),
            (b"$a\\\\\\|b$", "a\\\\\\|b"),
            (b"$$a\\|b\\\\|c$$", "a\\|b\\\\|c"),
            (b"a\\|b", "a\\|b"),
            (b"a\\\\|b", "a\\\\|b"),
            (b"a\\\\\\|b", "a\\\\\\|b"),
        ];
        for (text, line) in cases {
            let cells = vec![
                Cell {
                    text: b"h".to_vec(),
                    row: 0,
                    col: 0,
                    rows: 1,
                    cols: 1,
                    head: true,
                },
                Cell {
                    text: b"k".to_vec(),
                    row: 0,
                    col: 1,
                    rows: 1,
                    cols: 1,
                    head: true,
                },
                Cell {
                    text: text.to_vec(),
                    row: 1,
                    col: 0,
                    rows: 1,
                    cols: 1,
                    head: false,
                },
                Cell {
                    text: b"z".to_vec(),
                    row: 1,
                    col: 1,
                    rows: 1,
                    cols: 1,
                    head: false,
                },
            ];
            let table = Table {
                rows: 2,
                cols: 2,
                cells,
                spanned: false,
            };
            let md_table = ocr_html::pipe(&table);
            let lines = plain_lines(&md_table);
            assert_eq!(lines.len(), 2);
            assert_eq!(
                String::from_utf8_lossy(&lines[1]),
                format!("{line}\tz")
            );
            let back = pipe_table(&md_table).unwrap();
            assert_eq!(back.cols, 2);
            assert_eq!(back.cells[2].text, text);
            assert_eq!(back.cells[3].text, b"z");
            assert_eq!(ocr_html::normalized(&table), ocr_html::normalized(&back));
        }
    }

    #[test]
    fn a_raw_pipe_table_reads_as_gfm_renders_it_a_pipe_right_after_a_backslash_is_escaped() {
        // upstream markdown_test.zig:245
        let cases: [(&str, &str, &str); 2] = [
            ("$a\\\\\\|b$", "a\\\\|b", "$a\\\\|b$"),
            ("$\\|x\\|$", "|x|", "$|x|$"),
        ];
        for (cell, line, text) in cases {
            let table = format!("| h | k |\n| --- | --- |\n| {cell} | z |");
            let lines = plain_lines(table.as_bytes());
            assert_eq!(lines.len(), 2);
            assert_eq!(String::from_utf8_lossy(&lines[1]), format!("{line}\tz"));
            let back = pipe_table(table.as_bytes()).unwrap();
            assert_eq!(back.cols, 2);
            assert_eq!(back.cells[2].text, text.as_bytes());
            assert_eq!(back.cells[3].text, b"z");
        }
    }

    #[test]
    fn a_spanned_html_table_and_a_pipe_table_with_the_same_cells_give_the_same_lines_math_without_dollars() {
        // upstream markdown_test.zig:265
        let texts: [&[u8]; 5] = [
            b"$x_1$",
            b"$$a$$",
            b"costs $5",
            b"a\\*b",
            b"$p$ | $q",
        ];
        let body: Vec<Cell> = texts
            .iter()
            .enumerate()
            .map(|(k, text)| Cell {
                text: text.to_vec(),
                row: 1,
                col: k as u32,
                rows: 1,
                cols: 1,
                head: false,
            })
            .collect();
        let mut spanned_cells = vec![Cell {
            text: b"Head".to_vec(),
            row: 0,
            col: 0,
            rows: 1,
            cols: texts.len() as u32,
            head: true,
        }];
        spanned_cells.extend(body.iter().cloned());
        let spanned = Table {
            rows: 2,
            cols: texts.len() as u32,
            cells: spanned_cells,
            spanned: true,
        };
        let mut plain_cells = vec![Cell {
            text: b"Head".to_vec(),
            row: 0,
            col: 0,
            rows: 1,
            cols: 1,
            head: true,
        }];
        plain_cells.extend(body);
        let plain = Table {
            rows: 2,
            cols: texts.len() as u32,
            cells: plain_cells,
            spanned: false,
        };
        let from_html = plain_lines(&ocr_html::normalized(&spanned));
        let from_pipe = plain_lines(&ocr_html::pipe(&plain));
        assert_eq!(from_html.len(), 2);
        assert_eq!(from_pipe.len(), from_html.len());
        for (p, h) in from_pipe.iter().zip(from_html.iter()) {
            assert_eq!(p, h);
        }
        assert_eq!(
            String::from_utf8_lossy(&from_html[1]),
            "x_1\ta\tcosts $5\ta\\*b\tp | $q"
        );
    }
}
