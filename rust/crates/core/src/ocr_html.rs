//! The HTML table subset OCR models write: cells and spans, and the table as
//! GFM pipes, clean HTML or text rows.
//!
//! Port of `zig/src/core/ocr_html.zig` (438 lines). The arena's slices become
//! owned `Vec`s, and `Table.deinit` is Rust's `Drop`.

/// Most HTML bytes, grid rows and grid columns [`parse`] reads; a table past
/// them is [`ParseError::Malformed`].
///
/// Upstream: `ocr_html.zig:5  pub const max_bytes`.
pub const MAX_BYTES: usize = 64 * 1024;
/// Upstream: `ocr_html.zig:6  pub const max_rows`.
pub const MAX_ROWS: u32 = 512;
/// Upstream: `ocr_html.zig:7  pub const max_cols`.
pub const MAX_COLS: u32 = 64;

/// One cell at its top-left grid position, covering `rows` x `cols`; `text`
/// holds '\n' where the HTML had `<br>`.
///
/// Upstream: `ocr_html.zig:10  pub const Cell`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cell {
    pub text: Vec<u8>,
    pub row: u32,
    pub col: u32,
    pub rows: u32,
    pub cols: u32,
    pub head: bool,
}

/// A table's grid and its cells in row-major order; `spanned`: some cell
/// covers more than one position.
///
/// Upstream: `ocr_html.zig:13  pub const Table`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Table {
    pub rows: u32,
    pub cols: u32,
    pub cells: Vec<Cell>,
    pub spanned: bool,
}

/// Why a table would not read.
///
/// Upstream: `ocr_html.zig:28  pub const ParseError`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParseError {
    Malformed,
}

impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("malformed table")
    }
}

impl std::error::Error for ParseError {}

/// The one `<table>` in `html`, with only whitespace and comments around it.
///
/// Upstream: `ocr_html.zig:30  pub fn parse`.
pub fn parse(html: &[u8]) -> Result<Table, ParseError> {
    if html.len() > MAX_BYTES {
        return Err(ParseError::Malformed);
    }
    let mut p = Parser {
        src: html,
        i: 0,
        state: Where::Before,
        cells: Vec::new(),
        cell: None,
        text: Vec::new(),
        space: false,
        row_open: false,
        rows: 0,
        col: 0,
        until: [0; MAX_COLS as usize],
    };
    p.run()?;
    let mut cols: u32 = 0;
    let mut spanned = false;
    let rows = p.rows;
    for cell in &mut p.cells {
        // A rowspan past the last row ends there, as in HTML.
        cell.rows = cell.rows.min(rows - cell.row);
        cols = cols.max(cell.col + cell.cols);
        spanned = spanned || cell.rows > 1 || cell.cols > 1;
    }
    if cols == 0 {
        return Err(ParseError::Malformed);
    }
    Ok(Table {
        rows,
        cols,
        cells: p.cells,
        spanned,
    })
}

/// The table as a GFM pipe table: first row the header, cell text escaped to
/// read literally (the private cell-text rule); spans lost.
///
/// Upstream: `ocr_html.zig:51  pub fn pipe`.
pub fn pipe(t: &Table) -> Vec<u8> {
    let mut out = Vec::new();
    let mut k = 0;
    for r in 0..t.rows as usize {
        for c in 0..t.cols as usize {
            out.extend_from_slice(if c == 0 { b"| " } else { b" | " });
            let text = top_left(t, &mut k, r, c).map_or(&b""[..], |cell| &cell.text);
            cell_text(&mut out, text);
        }
        out.extend_from_slice(b" |");
        if r == 0 {
            out.push(b'\n');
            for _ in 0..t.cols {
                out.extend_from_slice(b"| --- ");
            }
            out.push(b'|');
        }
        if r + 1 < t.rows as usize {
            out.push(b'\n');
        }
    }
    out
}

/// The table as one clean `<table>`: rows of `<th>`/`<td>`, rowspan and
/// colspan only above 1, text entity-escaped.
///
/// Upstream: `ocr_html.zig:72  pub fn normalized`.
pub fn normalized(t: &Table) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"<table>");
    let mut k = 0;
    for r in 0..t.rows as usize {
        out.extend_from_slice(b"<tr>");
        while k < t.cells.len() && t.cells[k].row as usize == r {
            let cell = &t.cells[k];
            k += 1;
            let name = if cell.head { "th" } else { "td" };
            out.extend_from_slice(format!("<{name}").as_bytes());
            if cell.rows > 1 {
                out.extend_from_slice(format!(" rowspan=\"{}\"", cell.rows).as_bytes());
            }
            if cell.cols > 1 {
                out.extend_from_slice(format!(" colspan=\"{}\"", cell.cols).as_bytes());
            }
            out.push(b'>');
            for &ch in &cell.text {
                match ch {
                    b'&' => out.extend_from_slice(b"&amp;"),
                    b'<' => out.extend_from_slice(b"&lt;"),
                    b'>' => out.extend_from_slice(b"&gt;"),
                    b'"' => out.extend_from_slice(b"&quot;"),
                    b'\n' => out.extend_from_slice(b"<br>"),
                    _ => out.push(ch),
                }
            }
            out.extend_from_slice(format!("</{name}>").as_bytes());
        }
        out.extend_from_slice(b"</tr>");
    }
    out.extend_from_slice(b"</table>");
    out
}

/// One line a grid row, its cells joined by '\t'; a spanned cell's text at
/// its top-left only, trailing cells kept.
///
/// Upstream: `ocr_html.zig:103  pub fn rowsText`.
pub fn rows_text(t: &Table) -> Vec<Vec<u8>> {
    let mut lines = Vec::with_capacity(t.rows as usize);
    let mut k = 0;
    for r in 0..t.rows as usize {
        let mut line = Vec::new();
        for c in 0..t.cols as usize {
            if c > 0 {
                line.push(b'\t');
            }
            let text = top_left(t, &mut k, r, c).map_or(&b""[..], |cell| &cell.text);
            for &ch in text {
                line.push(if ch == b'\n' { b' ' } else { ch });
            }
        }
        lines.push(line);
    }
    lines
}

/// A cell's text in a pipe row: math as written (only `|` escaped), markup
/// escaped elsewhere, to read back literally.
///
/// Upstream: `ocr_html.zig:127  fn cellText`.
fn cell_text(out: &mut Vec<u8>, text: &[u8]) {
    // A `$` found no closer, so no later `$` in the cell can (markdown.zig's
    // rule).
    let mut no_close = false;
    let mut i = 0;
    while i < text.len() {
        let ch = text[i];
        if ch == b'$' {
            if let Some(end) = math_end(text, i, &mut no_close) {
                math_text(out, &text[i..end]);
                i = end;
                continue;
            }
            // A `$` that opens no math is escaped, so a reader never pairs it
            // with another.
            let lone = if i + 1 < text.len() && text[i + 1] == b'$' {
                2
            } else {
                1
            };
            for _ in 0..lone {
                out.extend_from_slice(b"\\$");
            }
            i += lone;
            continue;
        }
        match ch {
            b'\n' => out.push(b' '),
            b'|' | b'`' | b'*' | b'[' | b']' => {
                out.push(b'\\');
                out.push(ch);
            }
            // CommonMark reads a backslash as an escape only before ASCII
            // punctuation; elsewhere it is literal.
            b'\\' => {
                if i + 1 < text.len() && is_punct(text[i + 1]) {
                    out.extend_from_slice(b"\\\\");
                } else {
                    out.push(b'\\');
                }
            }
            // `_` between two word characters can neither open nor close
            // emphasis, so snake_case stays readable.
            b'_' => {
                if i > 0 && i + 1 < text.len() && is_word(text[i - 1]) && is_word(text[i + 1]) {
                    out.push(b'_');
                } else {
                    out.extend_from_slice(b"\\_");
                }
            }
            b'<' => {
                if opens_tag(&text[i + 1..]) {
                    out.extend_from_slice(b"&lt;");
                } else {
                    out.push(b'<');
                }
            }
            b'&' => {
                if opens_entity(&text[i + 1..]) {
                    out.extend_from_slice(b"&amp;");
                } else {
                    out.push(b'&');
                }
            }
            _ => out.push(ch),
        }
        i += 1;
    }
}

/// Math as written, each `|` as `\|`: GFM's table step removes exactly that
/// backslash, whatever precedes it.
///
/// Upstream: `ocr_html.zig:160  fn mathText`.
fn math_text(out: &mut Vec<u8>, m: &[u8]) {
    for &ch in m {
        match ch {
            b'|' => out.extend_from_slice(b"\\|"),
            b'\n' => out.push(b' '),
            _ => out.push(ch),
        }
    }
}

/// The end of the `$$...$$` or `$...$` math opening at `s[i]`, by
/// markdown.zig's `mathSpan` rule; None when none.
///
/// Upstream: `ocr_html.zig:169  fn mathEnd`.
fn math_end(s: &[u8], i: usize, no_close: &mut bool) -> Option<usize> {
    if i + 1 < s.len() && s[i + 1] == b'$' {
        return index_of(&s[i + 2..], b"$$").map(|j| i + 2 + j + 2);
    }
    if i + 1 >= s.len() || is_space(s[i + 1]) || *no_close {
        return None;
    }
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
        return Some(j + 1);
    }
    *no_close = true;
    None
}

/// Whether `s[i]` follows an odd run of backslashes.
///
/// Upstream: `ocr_html.zig:183  fn escaped`.
fn escaped(s: &[u8], i: usize) -> bool {
    let mut n = 0;
    while n < i && s[i - 1 - n] == b'\\' {
        n += 1;
    }
    n % 2 == 1
}

/// Upstream: `ocr_html.zig:189  fn isSpace`.
fn is_space(c: u8) -> bool {
    matches!(c, b' ' | b'\t' | b'\n' | b'\r')
}

/// Upstream: `ocr_html.zig:193  fn isPunct`.
fn is_punct(c: u8) -> bool {
    c.is_ascii_punctuation()
}

/// A byte of a word for emphasis rules: neither whitespace nor ASCII
/// punctuation (UTF-8 letters count).
///
/// Upstream: `ocr_html.zig:198  fn isWord`.
fn is_word(c: u8) -> bool {
    !is_space(c) && !is_punct(c)
}

/// Whether text after a literal `<` would start raw HTML in Markdown: a tag,
/// an end tag, a comment or a declaration.
///
/// Upstream: `ocr_html.zig:203  fn opensTag`.
fn opens_tag(rest: &[u8]) -> bool {
    !rest.is_empty() && (rest[0].is_ascii_alphabetic() || b"/!?".contains(&rest[0]))
}

/// Whether text after a literal `&` reads as an entity reference in Markdown
/// (`name;`, `#digits;` or `#xhex;`).
///
/// Upstream: `ocr_html.zig:208  fn opensEntity`.
fn opens_entity(rest: &[u8]) -> bool {
    let mut n = 0;
    while n < rest.len()
        && n < 33
        && (rest[n].is_ascii_alphanumeric() || (n == 0 && rest[n] == b'#'))
    {
        n += 1;
    }
    n > 0 && n < rest.len() && rest[n] == b';'
}

/// The cell whose top-left is (r, c), walking `k` through the row-major
/// cells; None: covered or empty.
///
/// Upstream: `ocr_html.zig:215  fn topLeft`.
fn top_left<'t>(t: &'t Table, k: &mut usize, r: usize, c: usize) -> Option<&'t Cell> {
    if *k >= t.cells.len() || t.cells[*k].row as usize != r || t.cells[*k].col as usize != c {
        return None;
    }
    *k += 1;
    Some(&t.cells[*k - 1])
}

/// A tag this reader knows.
///
/// Upstream: `ocr_html.zig:222  const Tag`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tag {
    Table,
    Tr,
    Td,
    Th,
    Br,
    Other,
}

/// Upstream: `ocr_html.zig:223  fn tagKind`.
fn tag_kind(name: &[u8]) -> Tag {
    for (tag, text) in [
        (Tag::Table, "table"),
        (Tag::Tr, "tr"),
        (Tag::Td, "td"),
        (Tag::Th, "th"),
        (Tag::Br, "br"),
    ] {
        if name.eq_ignore_ascii_case(text.as_bytes()) {
            return tag;
        }
    }
    Tag::Other
}

/// A span attribute's value as HTML reads it: leading digits, and 1 when
/// there are none or they read 0.
///
/// Upstream: `ocr_html.zig:231  fn spanValue`.
fn span_value(v: &[u8]) -> u32 {
    let mut i = 0;
    while i < v.len() && v[i].is_ascii_whitespace() {
        i += 1;
    }
    let mut n: u32 = 0;
    while i < v.len() && v[i].is_ascii_digit() {
        n = (n * 10 + u32::from(v[i] - b'0')).min(1_000_000);
        i += 1;
    }
    n.max(1)
}

/// The code point a named or numeric entity body (between '&' and ';')
/// stands for; None: not one this reader knows.
///
/// Upstream: `ocr_html.zig:240  fn entityPoint`.
fn entity_point(name: &[u8]) -> Option<u32> {
    if name == b"nbsp" {
        return Some(0xa0);
    }
    for (text, point) in [
        (&b"amp"[..], b'&' as u32),
        (b"lt", b'<' as u32),
        (b"gt", b'>' as u32),
        (b"quot", b'"' as u32),
        (b"apos", b'\'' as u32),
    ] {
        if name == text {
            return Some(point);
        }
    }
    if name.len() < 2 || name[0] != b'#' {
        return None;
    }
    let hex = name[1] == b'x' || name[1] == b'X';
    let base = if hex { 16 } else { 10 };
    let digits = &name[if hex { 2 } else { 1 }..];
    if digits.is_empty() || digits.len() > 7 {
        return None;
    }
    let mut v: u32 = 0;
    for &d in digits {
        v = v * base + char::from(d).to_digit(base)?;
    }
    Some(
        if v == 0 || v > 0x10ffff || (0xd800..=0xdfff).contains(&v) {
            0xfffd
        } else {
            v
        },
    )
}

/// Whitespace or one of `ends`: where an attribute's name or unquoted value
/// stops.
///
/// Upstream: `ocr_html.zig:255  fn stops`.
fn stops(ch: u8, ends: &[u8]) -> bool {
    ch.is_ascii_whitespace() || ends.contains(&ch)
}

/// The first occurrence of `needle` in `haystack`.
fn index_of(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

/// Where the parser is relative to the one table.
///
/// Upstream: `ocr_html.zig:264  where`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Where {
    Before,
    Inside,
    After,
}

/// The table reader.
///
/// Upstream: `ocr_html.zig:260  const Parser`.
struct Parser<'s> {
    src: &'s [u8],
    i: usize,
    state: Where,
    cells: Vec<Cell>,
    /// The open cell; its text gathers in `text` until it closes.
    cell: Option<Cell>,
    text: Vec<u8>,
    /// Whitespace met in the open cell since its last character.
    space: bool,
    row_open: bool,
    /// Rows opened so far; the open row is the last.
    rows: u32,
    /// The open row's next column to try.
    col: u32,
    /// Each column is covered by earlier cells through row `until - 1`.
    until: [u32; MAX_COLS as usize],
}

impl Parser<'_> {
    /// Upstream: `ocr_html.zig:274  fn run`.
    fn run(&mut self) -> Result<(), ParseError> {
        while self.i < self.src.len() {
            let ch = self.src[self.i];
            let next = if self.i + 1 < self.src.len() {
                self.src[self.i + 1]
            } else {
                0
            };
            let after = if self.i + 2 < self.src.len() {
                self.src[self.i + 2]
            } else {
                0
            };
            if ch == b'<' && (next == b'!' || next == b'?') {
                self.skip_markup()?;
            } else if ch == b'<' && (if next == b'/' { after } else { next }).is_ascii_alphabetic()
            {
                self.tag()?;
            } else if ch == b'&' {
                self.entity()?;
            } else {
                self.char(ch)?;
                self.i += 1;
            }
        }
        if self.state != Where::After {
            return Err(ParseError::Malformed);
        }
        Ok(())
    }

    /// A comment, a doctype or a processing instruction: skipped whole.
    ///
    /// Upstream: `ocr_html.zig:291  fn skipMarkup`.
    fn skip_markup(&mut self) -> Result<(), ParseError> {
        if self.src[self.i..].starts_with(b"<!--") {
            let end = index_of(&self.src[self.i + 4..], b"-->").ok_or(ParseError::Malformed)?;
            self.i += 4 + end + 3;
        } else {
            let end = self.src[self.i..]
                .iter()
                .position(|&c| c == b'>')
                .ok_or(ParseError::Malformed)?;
            self.i += end + 1;
        }
        Ok(())
    }

    /// Upstream: `ocr_html.zig:302  fn entity`.
    fn entity(&mut self) -> Result<(), ParseError> {
        let rest = &self.src[self.i..];
        let semi = rest[..rest.len().min(12)].iter().position(|&c| c == b';');
        let point = semi.and_then(|s| entity_point(&rest[1..s]));
        let Some(cp) = point else {
            self.i += 1;
            return self.char(b'&');
        };
        self.i += semi.expect("a semicolon") + 1;
        if cp == 0xa0 {
            return self.char(b' ');
        }
        let ch = char::from_u32(cp).unwrap_or(char::REPLACEMENT_CHARACTER);
        let mut buf = [0u8; 4];
        for b in ch.encode_utf8(&mut buf).as_bytes() {
            self.char(*b)?;
        }
        Ok(())
    }

    /// One text byte: whitespace runs fold to one space between words;
    /// outside a cell only whitespace may stand.
    ///
    /// Upstream: `ocr_html.zig:317  fn char`.
    fn char(&mut self, ch: u8) -> Result<(), ParseError> {
        let blank = ch.is_ascii_whitespace();
        if self.cell.is_none() {
            return if blank {
                Ok(())
            } else {
                Err(ParseError::Malformed)
            };
        }
        if blank {
            self.space = true;
            return Ok(());
        }
        if self.space && !self.text.is_empty() && self.text.last() != Some(&b'\n') {
            self.text.push(b' ');
        }
        self.space = false;
        self.text.push(ch);
        Ok(())
    }

    /// A start or end tag at `i`: its name, its span attributes in any
    /// quoting, then its effect.
    ///
    /// Upstream: `ocr_html.zig:335  fn tag`.
    fn tag(&mut self) -> Result<(), ParseError> {
        let src = self.src;
        let mut i = self.i + 1;
        let close = src[i] == b'/';
        if close {
            i += 1;
        }
        let start = i;
        while i < src.len() && (src[i].is_ascii_alphanumeric() || b"-_:.".contains(&src[i])) {
            i += 1;
        }
        let kind = tag_kind(&src[start..i]);
        // rowspan, colspan
        let mut span = [1u32, 1];
        loop {
            while i < src.len() && (src[i].is_ascii_whitespace() || src[i] == b'/') {
                i += 1;
            }
            if i >= src.len() {
                return Err(ParseError::Malformed);
            }
            if src[i] == b'>' {
                break;
            }
            let name_start = i;
            while i < src.len() && !stops(src[i], b"=>/") {
                i += 1;
            }
            let name = &src[name_start..i];
            while i < src.len() && src[i].is_ascii_whitespace() {
                i += 1;
            }
            if i >= src.len() || src[i] != b'=' {
                continue;
            }
            i += 1;
            while i < src.len() && src[i].is_ascii_whitespace() {
                i += 1;
            }
            if i >= src.len() {
                return Err(ParseError::Malformed);
            }
            let value: &[u8];
            if src[i] == b'"' || src[i] == b'\'' {
                let quote = src[i];
                let end = src[i + 1..]
                    .iter()
                    .position(|&c| c == quote)
                    .map(|p| i + 1 + p)
                    .ok_or(ParseError::Malformed)?;
                value = &src[i + 1..end];
                i = end + 1;
            } else {
                let value_start = i;
                while i < src.len() && !stops(src[i], b">") {
                    i += 1;
                }
                value = &src[value_start..i];
            }
            if name.eq_ignore_ascii_case(b"rowspan") {
                span[0] = span_value(value);
            }
            if name.eq_ignore_ascii_case(b"colspan") {
                span[1] = span_value(value);
            }
        }
        self.i = i + 1;
        self.apply(kind, close, span)
    }

    /// Upstream: `ocr_html.zig:380  fn apply`.
    fn apply(&mut self, kind: Tag, close: bool, span: [u32; 2]) -> Result<(), ParseError> {
        match self.state {
            Where::Before => {
                if kind != Tag::Table || close {
                    return Err(ParseError::Malformed);
                }
                self.state = Where::Inside;
                return Ok(());
            }
            Where::After => return Err(ParseError::Malformed),
            Where::Inside => {}
        }
        match kind {
            Tag::Table => {
                if !close {
                    // A table inside a cell.
                    return Err(ParseError::Malformed);
                }
                self.end_cell();
                self.row_open = false;
                self.state = Where::After;
            }
            Tag::Tr => {
                self.end_cell();
                self.row_open = false;
                if !close {
                    self.open_row()?;
                }
            }
            Tag::Td | Tag::Th => {
                self.end_cell();
                if !close {
                    self.open_cell(kind == Tag::Th, span)?;
                }
            }
            Tag::Br => {
                if self.cell.is_some() {
                    self.space = false;
                    self.text.push(b'\n');
                }
            }
            Tag::Other => {}
        }
        Ok(())
    }

    /// Upstream: `ocr_html.zig:406  fn openRow`.
    fn open_row(&mut self) -> Result<(), ParseError> {
        if self.rows == MAX_ROWS {
            return Err(ParseError::Malformed);
        }
        self.rows += 1;
        self.row_open = true;
        self.col = 0;
        Ok(())
    }

    /// A cell at the open row's first free column; its spans clipped to the
    /// grid and to columns earlier rows cover.
    ///
    /// Upstream: `ocr_html.zig:414  fn openCell`.
    fn open_cell(&mut self, head: bool, span: [u32; 2]) -> Result<(), ParseError> {
        if !self.row_open {
            return Err(ParseError::Malformed);
        }
        let row = self.rows - 1;
        while self.col < MAX_COLS && self.until[self.col as usize] > row {
            self.col += 1;
        }
        if self.col == MAX_COLS {
            return Err(ParseError::Malformed);
        }
        let mut cols: u32 = 0;
        while cols < span[1]
            && self.col + cols < MAX_COLS
            && self.until[(self.col + cols) as usize] <= row
        {
            cols += 1;
        }
        let rows = span[0].min(MAX_ROWS - row);
        for c in self.col..self.col + cols {
            self.until[c as usize] = row + rows;
        }
        self.cell = Some(Cell {
            text: Vec::new(),
            row,
            col: self.col,
            rows,
            cols,
            head,
        });
        self.col += cols;
        Ok(())
    }

    /// Upstream: `ocr_html.zig:426  fn endCell`.
    fn end_cell(&mut self) {
        let Some(mut cell) = self.cell.take() else {
            return;
        };
        self.space = false;
        let start = self
            .text
            .iter()
            .position(|&c| c != b' ' && c != b'\n')
            .unwrap_or(self.text.len());
        let end = self
            .text
            .iter()
            .rposition(|&c| c != b' ' && c != b'\n')
            .map_or(start, |e| e + 1);
        cell.text = self.text[start..end].to_vec();
        self.text.clear();
        self.cells.push(cell);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(t: &Table) -> String {
        String::from_utf8_lossy(&pipe(t)).into_owned()
    }

    /// Upstream has no walk; this one pins the grid, spans, entities and the
    /// three renderings on a model-written table.
    #[test]
    fn a_table_reads_as_a_grid() {
        let html = b"<!-- ocr --><table><tr><th>Name</th><th>Qty</th></tr><tr><td rowspan=2>A&amp;B</td><td>1</td></tr><tr><td>2</td></tr></table>";
        let t = parse(html).expect("a table");
        assert_eq!(t.rows, 3);
        assert_eq!(t.cols, 2);
        assert_eq!(t.cells.len(), 5);
        assert!(t.spanned);
        assert!(t.cells[0].head);
        assert_eq!(t.cells[2].text, b"A&B");
        assert_eq!(t.cells[2].rows, 2);
        assert_eq!(t.cells[2].row, 1);
        assert_eq!(t.cells[3].row, 1);
        assert_eq!(t.cells[4].row, 2);
        assert_eq!(t.cells[4].col, 1);

        assert_eq!(
            text(&t),
            "| Name | Qty |\n| --- | --- |\n| A&B | 1 |\n|  | 2 |"
        );
        assert_eq!(
            String::from_utf8(normalized(&t)).unwrap(),
            "<table><tr><th>Name</th><th>Qty</th></tr><tr><td rowspan=\"2\">A&amp;B</td><td>1</td></tr><tr><td>2</td></tr></table>"
        );
        let rows = rows_text(&t);
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0], b"Name\tQty");
        assert_eq!(rows[1], b"A&B\t1");
        assert_eq!(rows[2], b"\t2");
    }

    /// The entity reader: named, numeric decimal and hex, nbsp as a space,
    /// invalid points as the replacement character, unknown text literal.
    #[test]
    fn entities_read_as_html_does() {
        let cases: &[(&[u8], &[u8])] = &[
            (b"&amp;&lt;&gt;&quot;&apos;", b"&<>\"'"),
            (b"&#65;&#x42;&#X43;", b"ABC"),
            (b"&nbsp;", b""),
            (
                b"&#0;&#xD800;&#x110000;",
                "\u{fffd}\u{fffd}\u{fffd}".as_bytes(),
            ),
            (b"&bogus;&", b"&bogus;&"),
        ];
        for &(body, want) in cases {
            let html = [b"<table><tr><td>".as_slice(), body, b"</td></tr></table>"].concat();
            let t = parse(&html).expect("a table");
            assert_eq!(t.cells[0].text, want, "{}", String::from_utf8_lossy(body));
        }
    }

    /// Whitespace folds to one space between words, `<br>` becomes a newline,
    /// and the cell is trimmed.
    #[test]
    fn whitespace_and_breaks_fold() {
        let t = parse(b"<table>\n <tr>\n <td>  a \n b <br> c  </td>  </tr>\n</table>")
            .expect("a table");
        assert_eq!(t.cells[0].text, b"a b\nc");
    }

    /// Comments, doctypes and processing instructions around and inside are
    /// skipped; stray text and a nested table are refused.
    #[test]
    fn markup_is_skipped_and_malformed_tables_refused() {
        assert!(parse(b"<!doctype html><?xml?><table><tr><td>x</td></tr></table>").is_ok());
        assert!(parse(b" <table><!-- c --><tr><td>x</td></tr></table> ").is_ok());
        assert!(parse(b"text <table><tr><td>x</td></tr></table>").is_err());
        assert!(parse(b"<table><tr><td>x</td></tr></table> text").is_err());
        assert!(parse(b"<table><tr><td><table></table></td></tr></table>").is_err());
        assert!(parse(b"<table><td>x</td></table>").is_err());
        assert!(parse(b"<table><tr><td>x</td></tr>").is_err());
        assert!(parse(b"<div></div>").is_err());
        assert!(parse(b"").is_err());
        let big = [
            b"<table><tr><td>".as_slice(),
            &vec![b'x'; MAX_BYTES],
            b"</td></tr></table>",
        ]
        .concat();
        assert_eq!(parse(&big), Err(ParseError::Malformed));
    }

    /// The pipe escaping: table pipes, emphasis underscores, math kept with
    /// its pipes escaped, HTML and entity openers escaped, backslashes before
    /// punctuation doubled.
    #[test]
    fn pipe_text_is_escaped_to_read_literally() {
        let cell = |body: &[u8]| {
            let html = [b"<table><tr><td>".as_slice(), body, b"</td></tr></table>"].concat();
            let t = parse(&html).expect("a table");
            let line = pipe(&t);
            let line = String::from_utf8(line).unwrap();
            line.lines().next().unwrap().to_string()
        };
        assert_eq!(cell(b"a|b"), "| a\\|b |");
        assert_eq!(cell(b"snake_case"), "| snake_case |");
        assert_eq!(cell(b"_x_"), "| \\_x\\_ |");
        assert_eq!(cell(b"$a|b$"), "| $a\\|b$ |");
        assert_eq!(cell(b"$a$"), "| $a$ |");
        assert_eq!(cell(b"$ open"), "| \\$ open |");
        assert_eq!(cell(b"&lt;b>"), "| &lt;b> |");
        assert_eq!(cell(b"1 < 2"), "| 1 < 2 |");
        assert_eq!(cell(b"&amp;"), "| & |");
        assert_eq!(cell(b"&amp;#65;"), "| &amp;#65; |");
        assert_eq!(cell(b"& x"), "| & x |");
        assert_eq!(cell(b"a\\*b"), r"| a\\\*b |");
        assert_eq!(cell(b"a\\b"), "| a\\b |");
        assert_eq!(cell(b"`*[]"), "| \\`\\*\\[\\] |");
    }

    /// A span larger than the grid is clipped, and a colspan stops at a
    /// column an earlier row covers.
    #[test]
    fn spans_clip_to_the_grid() {
        let t = parse(b"<table><tr><td colspan=100>x</td></tr></table>").expect("a table");
        assert_eq!(t.cols, 64);
        assert_eq!(t.cells[0].cols, 64);
        let t = parse(
            b"<table><tr><td>a</td><td rowspan=2>b</td></tr><tr><td colspan=2>c</td></tr></table>",
        )
        .expect("a table");
        assert_eq!(t.rows, 2);
        assert_eq!(t.cols, 2);
        assert_eq!(t.cells[2].cols, 1);
        // A rowspan past the last row ends there.
        let t = parse(b"<table><tr><td rowspan=1000>a</td></tr></table>").expect("a table");
        assert_eq!(t.rows, 1);
        assert_eq!(t.cells[0].rows, 1);
    }
}
