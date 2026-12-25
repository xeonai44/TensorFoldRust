//! The OCR readers the server and families offer (`zig/src/families/dots_mocr/ocr.zig`
//! and `zig/src/families/glm_ocr/ocr.zig`): prompts and the parse from generated
//! text to `OcrBlock`s, using `tensorfold_core::ocr_html` for HTML tables.

use tensorfold_engine::ocr::{Error as OcrError, OcrBlock, ParseError};
use tensorfold_engine::vision::Size;

/// The generated text does not follow the model's grammar.
pub fn unreadable() -> ParseError {
    Box::new(OcrError::Unreadable)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InvalidFrame;

impl std::fmt::Display for InvalidFrame {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("InvalidFrame")
    }
}
impl std::error::Error for InvalidFrame {}

pub mod dots_mocr {
    //! dots.mocr's OCR reader: our layout prompt, and the model's JSON block
    //! list to normalized Markdown blocks.

    use super::{unreadable, InvalidFrame, OcrBlock, ParseError, Size};
    use serde_json::Value;
    use tensorfold_core::ocr_html;
    use tensorfold_engine::ocr::{Geometry, Kind, Ocr, Quad};

    /// Our layout prompt (prompt.txt, also the oracle's `--prompt`).
    pub const PROMPT: &str = include_str!("../../../../zig/src/families/dots_mocr/prompt.txt");

    fn trim_ws(mut s: &[u8]) -> &[u8] {
        while let Some((first, rest)) = s.split_first() {
            if first.is_ascii_whitespace() {
                s = rest;
            } else {
                break;
            }
        }
        while let Some((last, rest)) = s.split_last() {
            if last.is_ascii_whitespace() {
                s = rest;
            } else {
                break;
            }
        }
        s
    }

    fn category(name: &str) -> Kind {
        match name {
            "Caption" => Kind::Caption,
            "Footnote" => Kind::Footnote,
            "Formula" => Kind::Formula,
            "List-item" => Kind::List,
            "Page-footer" => Kind::PageFooter,
            "Page-header" => Kind::PageHeader,
            "Picture" => Kind::Picture,
            "Section-header" => Kind::SectionHeader,
            "Table" => Kind::Table,
            "Text" => Kind::Text,
            "Title" => Kind::Title,
            _ => Kind::Text,
        }
    }

    /// The model's JSON array of blocks.
    ///
    /// Upstream: `dots_mocr/ocr.zig:33  pub fn parse`.
    pub fn parse(
        text: &[u8],
        original: Size,
        frame: Size,
    ) -> Result<Vec<OcrBlock>, ParseError> {
        if frame.width == 0 || frame.height == 0 {
            return Err(Box::new(InvalidFrame));
        }
        let doc: Value = serde_json::from_slice(trim_ws(text)).map_err(|_| unreadable())?;
        let Value::Array(items) = doc else {
            return Err(unreadable());
        };
        let mut blocks = Vec::with_capacity(items.len());
        for item in &items {
            let Value::Object(obj) = item else {
                return Err(unreadable());
            };
            let name = obj
                .get("category")
                .and_then(Value::as_str)
                .ok_or_else(unreadable)?;
            let kind = category(name);
            let quad = box_of(
                obj.get("bbox").ok_or_else(unreadable)?,
                original,
                frame,
            )?;
            if kind == Kind::Picture {
                blocks.push(OcrBlock {
                    content: Vec::new(),
                    quad: Some(quad),
                    kind,
                });
                continue;
            }
            let body = obj
                .get("text")
                .and_then(Value::as_str)
                .ok_or_else(unreadable)?;
            let body = trim_ws(body.as_bytes());
            let content = normalize(kind, body)?;
            if content.is_empty() {
                continue; // the oracle shows blocks with empty text
            }
            blocks.push(OcrBlock {
                content,
                quad: Some(quad),
                kind,
            });
        }
        Ok(blocks)
    }

    /// A [x1, y1, x2, y2] box in frame pixels as a quad in original pixels;
    /// reversed corners are swapped.
    fn box_of(v: &Value, original: Size, frame: Size) -> Result<Quad, ParseError> {
        let Value::Array(items) = v else {
            return Err(unreadable());
        };
        if items.len() != 4 {
            return Err(unreadable());
        }
        let mut n = [0f64; 4];
        for (x, dst) in items.iter().zip(n.iter_mut()) {
            *dst = match x {
                Value::Number(num) => num.as_f64().ok_or_else(unreadable)?,
                Value::String(s) => s.parse::<f64>().map_err(|_| unreadable())?,
                _ => return Err(unreadable()),
            };
            if !dst.is_finite() {
                return Err(unreadable());
            }
        }
        let sx = f64::from(original.width) / f64::from(frame.width);
        let sy = f64::from(original.height) / f64::from(frame.height);
        let x1 = (n[0].min(n[2]) * sx) as f32;
        let x2 = (n[0].max(n[2]) * sx) as f32;
        let y1 = (n[1].min(n[3]) * sy) as f32;
        let y2 = (n[1].max(n[3]) * sy) as f32;
        if !x2.is_finite() || !y2.is_finite() || !x1.is_finite() || !y1.is_finite() {
            return Err(unreadable());
        }
        Ok([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
    }

    /// A block's trimmed text as normalized Markdown (docs/api.md OCR: Reader
    /// Markdown); empty: nothing to keep.
    fn normalize(kind: Kind, body: &[u8]) -> Result<Vec<u8>, ParseError> {
        if body.is_empty() {
            return Ok(Vec::new());
        }
        Ok(match kind {
            Kind::Title => heading(b"# ", body),
            Kind::SectionHeader => heading(b"## ", body),
            Kind::Formula => formula(body),
            Kind::Table => table(body)?,
            Kind::List => {
                if list_marker(body) {
                    body.to_vec()
                } else {
                    cat(&[b"- ", body])
                }
            }
            _ => body.to_vec(),
        })
    }

    fn cat(parts: &[&[u8]]) -> Vec<u8> {
        let mut out = Vec::new();
        for p in parts {
            out.extend_from_slice(p);
        }
        out
    }

    fn heading(marker: &[u8], body: &[u8]) -> Vec<u8> {
        if body.first() == Some(&b'#') {
            body.to_vec()
        } else {
            cat(&[marker, body])
        }
    }

    /// Display math with one outer `$$…$$`, `\[…\]` or `$…$` removed; LaTeX
    /// otherwise kept verbatim.
    fn formula(body: &[u8]) -> Vec<u8> {
        let latex = trim_ws(unwrap(body));
        if latex.is_empty() {
            return Vec::new();
        }
        cat(&[b"$$\n", latex, b"\n$$"])
    }

    fn unwrap(body: &[u8]) -> &[u8] {
        for (open, close) in [
            (&b"$$"[..], &b"$$"[..]),
            (&b"\\["[..], &b"\\]"[..]),
            (&b"$"[..], &b"$"[..]),
        ] {
            if body.len() >= open.len() + close.len()
                && body.starts_with(open)
                && body.ends_with(close)
            {
                return &body[open.len()..body.len() - close.len()];
            }
        }
        body
    }

    /// One HTML table as a GFM pipe table, or as clean HTML when it has
    /// spans; a table that does not parse is unreadable.
    ///
    /// Upstream: `dots_mocr/ocr.zig:118  fn table`.
    fn table(body: &[u8]) -> Result<Vec<u8>, ParseError> {
        let t = ocr_html::parse(body).map_err(|_| unreadable())?;
        Ok(if t.spanned {
            ocr_html::normalized(&t)
        } else {
            ocr_html::pipe(&t)
        })
    }

    /// Whether a list item already starts with a Markdown marker: `-`, `*`,
    /// `+`, or digits and `.` or `)`, then a space.
    fn list_marker(body: &[u8]) -> bool {
        if body.len() >= 2
            && matches!(body[0], b'-' | b'*' | b'+')
            && body[1] == b' '
        {
            return true;
        }
        let mut i = 0;
        while i < body.len() && body[i].is_ascii_digit() {
            i += 1;
        }
        i > 0
            && i + 1 < body.len()
            && (body[i] == b'.' || body[i] == b')')
            && body[i + 1] == b' '
    }

    /// The reader the family offers (`Offer.ocr`).
    #[derive(Clone, Copy, Debug, Default)]
    pub struct Reader;

    impl Ocr for Reader {
        fn prompt(&self) -> &str {
            PROMPT
        }
        fn geometry(&self) -> Geometry {
            Geometry::Block
        }
        fn parse(
            &self,
            text: &[u8],
            original: Size,
            frame: Size,
        ) -> Result<Vec<OcrBlock>, ParseError> {
            parse(text, original, frame)
        }
    }
}

pub mod glm_ocr {
    //! GLM-OCR's OCR reader: the model card's text prompt, and the page as one
    //! block with tables and math normalized.

    use super::{OcrBlock, ParseError, Size};
    use tensorfold_core::ocr_html;
    use tensorfold_engine::ocr::{Geometry, Kind, Ocr};

    /// The model card's text recognition prompt.
    pub const PROMPT: &str = "Text Recognition:";

    fn trim_ws(mut s: &[u8]) -> &[u8] {
        while let Some((first, rest)) = s.split_first() {
            if first.is_ascii_whitespace() {
                s = rest;
            } else {
                break;
            }
        }
        while let Some((last, rest)) = s.split_last() {
            if last.is_ascii_whitespace() {
                s = rest;
            } else {
                break;
            }
        }
        s
    }

    /// The page as one `.page` block (no geometry); empty text is an empty
    /// page.
    ///
    /// Upstream: `glm_ocr/ocr.zig:21  pub fn parse`.
    pub fn parse(text: &[u8], _original: Size, _frame: Size) -> Result<Vec<OcrBlock>, ParseError> {
        let page = trim_ws(text);
        if page.is_empty() {
            return Ok(Vec::new());
        }
        Ok(vec![OcrBlock {
            content: markdown(page),
            quad: None,
            kind: Kind::Page,
        }])
    }

    /// Backtick runs this long or longer are literal text: the failed-closer
    /// set stays small and the scan linear.
    const MAX_TICK: usize = 64;

    /// The page with code (fenced blocks, backtick spans) verbatim; tables and
    /// math normalized in the prose between.
    fn markdown(page: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        split_code(&mut out, page, true, prose);
        out
    }

    #[derive(Clone, Copy)]
    struct Span {
        end: usize,
        code: bool,
    }

    /// A forward scan for code; every search it remembers failing covers a
    /// range no later search can reach past.
    struct Scanner<'a> {
        page: &'a [u8],
        failed: [bool; MAX_TICK],
        paragraph: usize,
        unclosed_table: bool,
    }

    impl<'a> Scanner<'a> {
        fn new(page: &'a [u8], tables: bool) -> Scanner<'a> {
            Scanner {
                page,
                failed: [false; MAX_TICK],
                paragraph: 0,
                unclosed_table: !tables,
            }
        }

        /// What starts at `i`: code up to `end`, or prose up to `end` (a
        /// byte, an unclosed run or a whole table).
        fn at(&mut self, i: usize) -> Span {
            let page = self.page;
            if i == 0 || page[i - 1] == b'\n' {
                if let Some(end) = fence(page, i) {
                    return Span { end, code: true };
                }
            }
            if page[i] == b'<' && !self.unclosed_table && page[i..].starts_with(b"<table") {
                // A table reaches prose whole, so its cells' backticks cannot
                // split it.
                if let Some(pos) = find_sub(page, i, b"</table>") {
                    return Span {
                        end: pos + b"</table>".len(),
                        code: false,
                    };
                }
                self.unclosed_table = true;
            }
            if page[i] != b'`' {
                return Span { end: i + 1, code: false };
            }
            let k = run(page, i, b'`');
            if i >= self.paragraph {
                self.paragraph = paragraph_end(page, i);
                self.failed = [false; MAX_TICK];
            }
            // No closer of length k before the paragraph's end after one
            // position means none after any later one.
            if k < MAX_TICK && !self.failed[k] {
                let within = &page[..self.paragraph];
                let mut j = i + k;
                while let Some(closer) = find_byte(within, j, b'`') {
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

    /// `split` from upstream: code verbatim, the prose between through `each`;
    /// `tables`: a table is one prose range.
    fn split_code(
        out: &mut Vec<u8>,
        text: &[u8],
        tables: bool,
        each: fn(&mut Vec<u8>, &[u8]),
    ) {
        let mut scanner = Scanner::new(text, tables);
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

    /// The start of the first line after `i`'s line that is blank or opens a
    /// fence, or the text's end.
    fn paragraph_end(page: &[u8], i: usize) -> usize {
        let mut at = i;
        while let Some(nl) = find_byte(page, at, b'\n') {
            let next = nl + 1;
            let line_end = find_byte(page, next, b'\n').unwrap_or(page.len());
            if trim_ws(&page[next..line_end]).is_empty() || opens(page, next).is_some() {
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

    /// The fence a line starting at `i` opens: up to 3 spaces, then 3 or more
    /// ` or ~.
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

    /// The end of a fenced block opening at line start `i`: its closing fence
    /// line (3 spaces at most), or the text's end.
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

    /// How many `ch` bytes start at `i`.
    fn run(text: &[u8], i: usize, ch: u8) -> usize {
        let mut j = i;
        while j < text.len() && text[j] == ch {
            j += 1;
        }
        j - i
    }

    fn find_byte(text: &[u8], from: usize, ch: u8) -> Option<usize> {
        if from >= text.len() {
            return None;
        }
        text[from..]
            .iter()
            .position(|&b| b == ch)
            .map(|p| p + from)
    }

    fn find_sub(text: &[u8], from: usize, needle: &[u8]) -> Option<usize> {
        if needle.is_empty() || from > text.len() || text.len() - from < needle.len() {
            return None;
        }
        text[from..]
            .windows(needle.len())
            .position(|w| w == needle)
            .map(|p| p + from)
    }

    /// Prose with HTML tables as pipe tables (clean HTML when spanned), and
    /// math outside code as `$…$`, cells included.
    fn prose(out: &mut Vec<u8>, text: &[u8]) {
        let mut rest = text;
        while let Some(open) = find_sub(rest, 0, b"<table") {
            let Some(close) = find_sub(rest, open, b"</table>") else {
                break;
            };
            let end = close + b"</table>".len();
            let mut html = Vec::new();
            split_code(&mut html, &rest[open..end], false, math);
            let parsed = ocr_html::parse(&html);
            match parsed {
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
                    // A table the subset cannot read stays as the model wrote
                    // it: raw HTML is still Markdown.
                    math(out, &rest[..open]);
                    out.extend_from_slice(&html);
                    rest = &rest[end..];
                }
            }
        }
        math(out, rest);
    }

    fn trim_start_ws(mut s: &[u8]) -> &[u8] {
        while let Some((first, rest)) = s.split_first() {
            if first.is_ascii_whitespace() {
                s = rest;
            } else {
                break;
            }
        }
        s
    }

    /// Ends `out` with one blank line, so a pipe table starts and ends a
    /// Markdown block.
    fn separate(out: &mut Vec<u8>) {
        let mut end = out.len();
        while end > 0 && out[end - 1].is_ascii_whitespace() {
            end -= 1;
        }
        out.truncate(end);
        if !out.is_empty() {
            out.extend_from_slice(b"\n\n");
        }
    }

    /// `text` with each closed `\[…\]` as `$$…$$` and `\(…\)` as `$…$`; an
    /// unclosed opener stays.
    fn math(out: &mut Vec<u8>, text: &[u8]) {
        // A closer missing after one opener is missing after every later one:
        // each closer is searched until it fails.
        let mut open_paren = true;
        let mut open_bracket = true;
        let mut i = 0usize;
        while i < text.len() {
            if text[i] == b'\\'
                && i + 1 < text.len()
                && (text[i + 1] == b'[' || text[i + 1] == b'(')
            {
                let display = text[i + 1] == b'[';
                let searching = if display {
                    &mut open_bracket
                } else {
                    &mut open_paren
                };
                if *searching {
                    let closer: &[u8] = if display { b"\\]" } else { b"\\)" };
                    if let Some(end) = find_sub(text, i + 2, closer) {
                        let delimiter: &[u8] = if display { b"$$" } else { b"$" };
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

    /// The reader the family offers (`Offer.ocr`).
    #[derive(Clone, Copy, Debug, Default)]
    pub struct Reader;

    impl Ocr for Reader {
        fn prompt(&self) -> &str {
            PROMPT
        }
        fn geometry(&self) -> Geometry {
            Geometry::None
        }
        fn parse(
            &self,
            text: &[u8],
            original: Size,
            frame: Size,
        ) -> Result<Vec<OcrBlock>, ParseError> {
            parse(text, original, frame)
        }
    }

}

#[cfg(test)]
mod tests {
    use super::{dots_mocr, glm_ocr};
    use tensorfold_engine::ocr::{Error as OcrError, Geometry, Kind, Ocr};
    use tensorfold_engine::vision::Size;

    fn size(w: u32, h: u32) -> Size {
        Size {
            width: w,
            height: h,
        }
    }

    #[test]
    fn dots_reader_prompt_geometry_and_page_blocks() {
        let r = dots_mocr::Reader;
        // The embedded prompt keeps the oracle's hash.
        use sha2::{Digest, Sha256};
        let digest = Sha256::digest(r.prompt().as_bytes());
        let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(
            hex,
            "c06a55ac6420f7b725306c52be3c5fe0822c0ae80b2a8565fc07607d9d0f5308"
        );
        assert_eq!(r.geometry(), Geometry::Block);
        let blocks = r
            .parse(
                br#"[{"bbox": [70, 50, 410, 90], "category": "Page-header", "text": "TENSORFOLD READER NOTES"},
                    {"bbox": [70, 150, 585, 210], "category": "Title", "text": "Reading a Page Twice"},
                    {"bbox": [95, 950, 600, 1000], "category": "List-item", "text": "The blocks come back."},
                    {"bbox": [70, 50, 70, 50], "category": "Picture"},
                    {"bbox": [1, 1, 2, 2], "category": "Text", "text": "   "}]"#,
                size(1240, 1754),
                size(1232, 1764),
            )
            .unwrap();
        assert_eq!(blocks.len(), 4);
        assert_eq!(blocks[0].kind, Kind::PageHeader);
        assert_eq!(blocks[0].content, b"TENSORFOLD READER NOTES");
        assert_eq!(blocks[1].kind, Kind::Title);
        assert_eq!(blocks[1].content, b"# Reading a Page Twice");
        assert_eq!(blocks[2].content, b"- The blocks come back.");
        assert_eq!(blocks[3].kind, Kind::Picture);
        assert!(blocks[3].content.is_empty());
        let sx = 1240.0f32 / 1232.0;
        let sy = 1754.0f32 / 1764.0;
        let q = blocks[0].quad.unwrap();
        assert!((q[0][0] - 70.0 * sx).abs() < 1e-3);
        assert!((q[2][1] - 90.0 * sy).abs() < 1e-3);
    }


    #[test]
    fn dots_tables_lists_formulas_and_unreadable_cases() {
        let r = dots_mocr::Reader;
        let parse = |text: &[u8]| r.parse(text, size(100, 100), size(100, 100));
        let blocks = parse(
            br#"[{"bbox":[0,0,10,10],"category":"Table","text":"<table><tr><td>a</td><td>b</td></tr></table>"},
                {"bbox":[0,0,10,10],"category":"Table","text":"<table><tr><td colspan=2>ab</td></tr><tr><td>1</td><td>2</td></tr></table>"},
                {"bbox":[0,0,10,10],"category":"Formula","text":"$x+y$"},
                {"bbox":[0,0,10,10],"category":"Unknown-kind","text":"as text"}]"#,
        )
        .unwrap();
        assert_eq!(blocks[0].content, b"| a | b |\n| --- | --- |");
        assert_eq!(
            blocks[1].content,
            b"<table><tr><td colspan=\"2\">ab</td></tr><tr><td>1</td><td>2</td></tr></table>"
        );
        assert_eq!(blocks[2].content, b"$$\nx+y\n$$");
        assert_eq!(blocks[3].kind, Kind::Text);
        let err = parse(b"[{\"bbox\": [1,2], \"category\": \"Text\", \"text\": \"x\"}]").unwrap_err();
        assert!(matches!(
            err.downcast_ref::<OcrError>(),
            Some(OcrError::Unreadable)
        ));
        let err = parse(b"[{\"bbox\": [0,0,1,1], \"category\": \"Table\", \"text\": \"<table><tr>\"}]")
            .unwrap_err();
        assert!(matches!(
            err.downcast_ref::<OcrError>(),
            Some(OcrError::Unreadable)
        ));
        // cut output inside a string
        let err = parse(b"[{\"category\": \"Text\", \"text\": \"cut").unwrap_err();
        assert!(matches!(
            err.downcast_ref::<OcrError>(),
            Some(OcrError::Unreadable)
        ));
        // zero frame refuses before parsing
        assert!(r.parse(b"[]", size(10, 10), size(0, 10)).is_err());
    }

    #[test]
    fn glm_reader_page_markdown_tables_math_and_code() {
        let r = glm_ocr::Reader;
        use sha2::{Digest, Sha256};
        let digest = Sha256::digest(r.prompt().as_bytes());
        let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(
            hex,
            "77e8207573e1b8ba857d25db3a5080ae8651d6ddc2ea79007af5ca7958b80017"
        );
        assert_eq!(r.geometry(), Geometry::None);
        let page = |text: &[u8]| -> Vec<u8> {
            let blocks = r.parse(text, size(10, 10), size(28, 28)).unwrap();
            assert_eq!(blocks.len(), 1);
            assert_eq!(blocks[0].kind, Kind::Page);
            assert!(blocks[0].quad.is_none());
            blocks[0].content.clone()
        };
        assert!(r
            .parse(b" \n\t ", size(1, 1), size(28, 28))
            .unwrap()
            .is_empty());
        let markdown = b"# Invoice 0042\n\n- Apples: 3\n- Pears: 5\n\n| Item | Qty |\n| --- | --- |\n| Apples | 3 |\n\nArea $\\pi r^2$, `code`";
        assert_eq!(
            page(b"\n# Invoice 0042\n\n- Apples: 3\n- Pears: 5\n\n| Item | Qty |\n| --- | --- |\n| Apples | 3 |\n\nArea $\\pi r^2$, `code`\n\n"),
            markdown
        );
        let table = b"<table border=\"1\"><tr><td>Item</td><td>Quantity</td></tr><tr><td>Apples</td><td>3</td></tr><tr><td>Pears</td><td>5</td></tr></table>";
        assert_eq!(page(table), b"| Item | Quantity |\n| --- | --- |\n| Apples | 3 |\n| Pears | 5 |");
        let cases: &[(&[u8], &[u8])] = &[
            (b"  plain text\n", b"plain text"),
            (b"Area \\(\\pi r^2\\) and\n\\[ E = mc^2 \\]", b"Area $\\pi r^2$ and\n$$ E = mc^2 $$"),
            (b"open \\( stays and \\[ too", b"open \\( stays and \\[ too"),
            (b"Before <table><tr><td>a</td><td>b</td></tr></table> after", b"Before\n\n| a | b |\n| --- | --- |\n\nafter"),
            (b"<table><tr><td colspan=\"2\">ab</td></tr><tr><td>1</td><td>2</td></tr></table>\n\n<table><tr><td>x</td></tr></table>", b"<table><tr><td colspan=\"2\">ab</td></tr><tr><td>1</td><td>2</td></tr></table>\n\n| x |\n| --- |"),
            (b"<table><tr><td>\\(x\\)</td></tr></table>", b"| $x$ |\n| --- |"),
            (b"<table><tr><td>\\[ y \\]</td><td>b</td></tr></table>", b"| $$ y $$ | b |\n| --- | --- |"),
            (b"<table><tr><td>[x](y)</td><td>*not bold*</td><td>a_b</td></tr></table>", b"| \\[x\\](y) | \\*not bold\\* | a_b |\n| --- | --- | --- |"),
            (b"kept <table><td>a</td></table> as written", b"kept <table><td>a</td></table> as written"),
            (b"cut <table><tr><td>a", b"cut <table><tr><td>a"),
        ];
        for (input, want) in cases {
            assert_eq!(page(input), *want, "{}", String::from_utf8_lossy(input));
        }
    }

    #[test]
    fn glm_reader_code_blocks_stay_verbatim_and_unclosed_math_stays() {
        let r = glm_ocr::Reader;
        let page = |text: &[u8]| -> Vec<u8> {
            r.parse(text, size(10, 10), size(28, 28)).unwrap()[0].content.clone()
        };
        let table = "<table><tr><td>a</td></tr></table>";
        let cases: &[(String, String)] = &[
            ("```python\nprint(r\"\\(x\\)\")\n".to_owned() + table + "\n```\nafter \\(y\\)", "```python\nprint(r\"\\(x\\)\")\n".to_owned() + table + "\n```\nafter $y$"),
            ("use `\\(x\\)` and ``".to_owned() + table + "`` here \\(y\\)", "use `\\(x\\)` and ``".to_owned() + table + "`` here $y$"),
            ("`\\(a\\)` then ` lone \\(z\\)".into(), "`\\(a\\)` then ` lone $z$".into()),
            ("a `` b ` c `` \\(x\\)".into(), "a `` b ` c `` $x$".into()),
            ("x ``` inline ``` and ``` open \\(x\\)".into(), "x ``` inline ``` and ``` open $x$".into()),
            ("text\n``` fence to the end \\(x\\)".into(), "text\n``` fence to the end \\(x\\)".into()),
            ("intro\n  ~~~python\nprint(r\"\\(x\\)\")\n  ~~~".into(), "intro\n  ~~~python\nprint(r\"\\(x\\)\")\n  ~~~".into()),
            ("```\n\\(x\\)\n   ```\nafter \\(y\\)".into(), "```\n\\(x\\)\n   ```\nafter $y$".into()),
            ("x\n    ```\n\\(x\\)".into(), "x\n    ```\n$x$".into()),
            ("lead `\n\n~~~text\n`\n~~~\nafter \\(y\\)".into(), "lead `\n\n~~~text\n`\n~~~\nafter $y$".into()),
            ("a `b\n\nc` \\(x\\)".into(), "a `b\n\nc` $x$".into()),
            ("<table><tr><td>`x`</td><td>\\(y\\)</td></tr></table>".into(), "| \\`x\\` | $y$ |\n| --- | --- |".into()),
            ("<table><tr><td>`\\(x\\)`</td></tr></table>".into(), "| \\`\\\\(x\\\\)\\` |\n| --- |".into()),
            ("bad <table><td>`\\(x\\)` \\(y\\)</td></table>".into(), "bad <table><td>`\\(x\\)` $y$</td></table>".into()),
            ("<table> `\\(x\\)` and <table> again".into(), "<table> `\\(x\\)` and <table> again".into()),
        ];
        for (input, want) in cases {
            assert_eq!(
                String::from_utf8(page(input.as_bytes())).unwrap(),
                *want,
                "input {input:?}"
            );
        }
        // many unclosed math openers stay linear and unchanged
        let openers = "\\[".repeat(64);
        let mixed = format!("{openers} \\(x\\)");
        let want = format!("{openers} $x$");
        assert_eq!(String::from_utf8(page(mixed.as_bytes())).unwrap(), want);
        let rep = "\\(".repeat(32768);
        assert_eq!(page(rep.as_bytes()), rep.as_bytes());
    }
}
