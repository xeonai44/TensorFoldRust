//! Mistral OCR replies: each page's Markdown, images, tables and blocks, the
//! reply around them, and its errors.
//!
//! Port of `zig/src/server/ocr/mistral_reply.zig` (283 lines). The pure
//! renderer, table placement and error envelope are ported; image cropping
//! needs the JPEG encoder seam (`jpeg_out`) that is not ported yet.

use super::budget::Encodes;
use super::geometry;
use super::markdown;
use super::types::{Class, Fault, OcrPage, StepError};
use serde_json::{json, Map, Value};
use tensorfold_core::ocr_html;
use tensorfold_core::picture::Rgb;
use tensorfold_engine::ocr::Kind;

/// Where tables go: inline in the page Markdown (`table_format` null), or
/// out to `tables[]` in one format.
///
/// Upstream: `mistral_reply.zig:23  pub const TableFormat`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TableFormat {
    Markdown,
    Html,
}

impl TableFormat {
    /// The tag name as Zig's `@tagName` prints it.
    pub fn name(self) -> &'static str {
        match self {
            TableFormat::Markdown => "markdown",
            TableFormat::Html => "html",
        }
    }
}

/// The request fields that shape the reply (docs/api.md OCR: Mistral).
///
/// Upstream: `mistral_reply.zig:26  pub const Options`.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct Options {
    pub tables: Option<TableFormat>,
    pub header: bool,
    pub footer: bool,
    pub blocks: bool,
    pub base64: bool,
    pub image_limit: Option<u64>,
    pub image_min_size: Option<u64>,
}

impl Options {
    /// Upstream's field defaults: blocks on, everything else off/null.
    pub fn with_defaults() -> Options {
        Options {
            blocks: true,
            ..Default::default()
        }
    }
}

/// JPEG quality of an image crop.
///
/// Upstream: `mistral_reply.zig:37  pub const crop_quality`.
pub const CROP_QUALITY: u32 = 90;

/// The page sink: per-request image and table counters, and each page's JSON
/// in the request arena.
///
/// Upstream: `mistral_reply.zig:40  pub const Encoder`.
pub struct Encoder {
    pub o: Options,
    pub pages: Vec<Value>,
    /// Kept images so far: the next image's N in `img-N.jpeg`.
    pub images: u64,
    pub tables: u64,
}

impl Encoder {
    pub fn new(o: Options) -> Encoder {
        Encoder {
            o,
            pages: Vec::new(),
            images: 0,
            tables: 0,
        }
    }

    /// Upstream: `mistral_reply.zig:54  fn onPage`.
    pub fn on_page(
        &mut self,
        page: &OcrPage,
        rgb: &Rgb,
        enc: &mut Encodes,
        fault: &mut Fault,
    ) -> Result<(), StepError> {
        let value = self.encode_page(page, rgb, enc, fault)?;
        self.pages.push(value);
        Ok(())
    }

    /// The whole reply: pages, the model id it names, and the usage Mistral's
    /// SDKs require.
    ///
    /// Upstream: `mistral_reply.zig:63  pub fn reply`.
    pub fn reply(&self, model: &str, doc_size: usize) -> String {
        let mut usage = Map::new();
        usage.insert("pages_processed".into(), json!(self.pages.len()));
        usage.insert("doc_size_bytes".into(), json!(doc_size));
        let mut o = Map::new();
        o.insert("pages".into(), Value::Array(self.pages.clone()));
        o.insert("model".into(), json!(model));
        o.insert("document_annotation".into(), Value::Null);
        o.insert("usage_info".into(), Value::Object(usage));
        serde_json::to_string(&Value::Object(o)).unwrap_or_default()
    }

    fn encode_page(
        &mut self,
        page: &OcrPage,
        rgb: &Rgb,
        enc: &mut Encodes,
        fault: &mut Fault,
    ) -> Result<Value, StepError> {
        let mut md: Vec<Vec<u8>> = Vec::new();
        let mut header: Vec<Vec<u8>> = Vec::new();
        let mut footer: Vec<Vec<u8>> = Vec::new();
        let mut imgs: Vec<Value> = Vec::new();
        let mut tbls: Vec<Value> = Vec::new();
        let mut blocks: Vec<Value> = Vec::new();
        for b in &page.blocks {
            if b.kind == Kind::Picture {
                // a picture without a box cannot be cropped or placed: no
                // reader with geometry writes one
                let Some(q) = b.quad else { continue };
                let bx = geometry::mistral_box(q);
                if !self.keeps(bx) {
                    continue;
                }
                let id = format!("img-{}.jpeg", self.images);
                self.images += 1;
                let mut img = box_object("id", &id, bx);
                if self.o.base64 {
                    let _ = (rgb, enc);
                    fault.fail(
                        Class::BadInput,
                        "include_image_base64 needs libjpeg-turbo, which this server cannot load",
                    )?;
                    unreachable!();
                }
                let _ = &mut img;
                imgs.push(Value::Object(img));
                md.push(format!("![{id}]({id})").into_bytes());
                if self.o.blocks {
                    let mut blk = box_object("type", "image", bx);
                    blk.insert("content".into(), json!(""));
                    blk.insert("image_id".into(), json!(id));
                    blocks.push(Value::Object(blk));
                }
                continue;
            }
            let t = self.place_tables(&b.content, &mut tbls);
            if b.kind == Kind::PageHeader && self.o.header {
                header.push(t.markdown);
            } else if b.kind == Kind::PageFooter && self.o.footer {
                footer.push(t.markdown);
            } else if !trim_ws(&t.markdown).is_empty() {
                md.push(t.markdown);
            }
            if !self.o.blocks {
                continue;
            }
            let Some(q) = b.quad else { continue }; // a .page block has no geometry and so no block entry
            let mut blk = box_object("type", block_type(b.kind), geometry::mistral_box(q));
            blk.insert(
                "content".into(),
                json!(String::from_utf8_lossy(&t.content)),
            );
            if b.kind == Kind::Table && self.o.tables.is_some() {
                if let Some(tid) = &t.first {
                    blk.insert("table_id".into(), json!(tid));
                }
            }
            blocks.push(Value::Object(blk));
        }
        let mut dims = Map::new();
        dims.insert("dpi".into(), json!(page.dpi));
        dims.insert("height".into(), json!(page.height));
        dims.insert("width".into(), json!(page.width));
        let mut o = Map::new();
        o.insert("index".into(), json!(page.index));
        o.insert(
            "markdown".into(),
            json!(join_bytes(&md, b"\n\n")),
        );
        o.insert("images".into(), Value::Array(imgs));
        o.insert("tables".into(), Value::Array(tbls));
        o.insert(
            "header".into(),
            if self.o.header {
                json!(join_bytes(&header, b"\n"))
            } else {
                Value::Null
            },
        );
        o.insert(
            "footer".into(),
            if self.o.footer {
                json!(join_bytes(&footer, b"\n"))
            } else {
                Value::Null
            },
        );
        o.insert("dimensions".into(), Value::Object(dims));
        if self.o.blocks {
            o.insert("blocks".into(), Value::Array(blocks));
        }
        Ok(Value::Object(o))
    }

    /// Whether the next picture is kept: `image_min_size` against its width
    /// and height, then `image_limit`.
    ///
    /// Upstream: `mistral_reply.zig:110  fn keeps`.
    fn keeps(&self, bx: [i32; 4]) -> bool {
        if let Some(m) = self.o.image_min_size {
            let w = (i64::from(bx[2]) - i64::from(bx[0])).max(0) as u64;
            let h = (i64::from(bx[3]) - i64::from(bx[1])).max(0) as u64;
            if w < m || h < m {
                return false;
            }
        }
        if let Some(l) = self.o.image_limit {
            if self.images >= l {
                return false;
            }
        }
        true
    }

    /// One block's text placed two ways, and the id of its first table sent
    /// to `tables[]`.
    fn place_tables(&mut self, content: &[u8], tbls: &mut Vec<Value>) -> Placed {
        let found = markdown::tables(content);
        if found.is_empty() {
            return Placed {
                markdown: content.to_vec(),
                content: content.to_vec(),
                first: None,
            };
        }
        let mut out: Vec<u8> = Vec::new();
        let mut own: Vec<u8> = Vec::new();
        let mut first: Option<String> = None;
        let mut from = 0usize;
        for f in found {
            out.extend_from_slice(&content[from..f.start]);
            own.extend_from_slice(&content[from..f.start]);
            from = f.end;
            let t = table_text(self.o.tables, &content[f.start..f.end], f.html);
            own.extend_from_slice(&t.text);
            if self.o.tables.is_none() {
                out.extend_from_slice(&t.text);
                continue;
            }
            let id = format!(
                "tbl-{}.{}",
                self.tables,
                if t.format == TableFormat::Html {
                    "html"
                } else {
                    "md"
                }
            );
            self.tables += 1;
            let mut entry = Map::new();
            entry.insert("id".into(), json!(id));
            entry.insert(
                "content".into(),
                json!(String::from_utf8_lossy(&t.text)),
            );
            entry.insert("format".into(), json!(t.format.name()));
            tbls.push(Value::Object(entry));
            out.extend_from_slice(format!("[{id}]({id})").as_bytes());
            if first.is_none() {
                first = Some(id);
            }
        }
        out.extend_from_slice(&content[from..]);
        own.extend_from_slice(&content[from..]);
        Placed {
            markdown: out,
            content: own,
            first,
        }
    }
}

fn join_bytes(parts: &[Vec<u8>], sep: &[u8]) -> String {
    let mut out: Vec<u8> = Vec::new();
    for (i, p) in parts.iter().enumerate() {
        if i > 0 {
            out.extend_from_slice(sep);
        }
        out.extend_from_slice(p);
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn trim_ws(s: &[u8]) -> &[u8] {
    let mut a = 0;
    while a < s.len() && matches!(s[a], b' ' | b'\t' | b'\r' | b'\n') {
        a += 1;
    }
    let mut b = s.len();
    while b > a && matches!(s[b - 1], b' ' | b'\t' | b'\r' | b'\n') {
        b -= 1;
    }
    &s[a..b]
}

struct Placed {
    markdown: Vec<u8>,
    content: Vec<u8>,
    first: Option<String>,
}

/// One table in the form `mode` asks for; a table no reader can parse keeps
/// its source text and source format.
///
/// Upstream: `mistral_reply.zig:215  pub fn tableText`.
pub fn table_text(mode: Option<TableFormat>, src: &[u8], is_html: bool) -> TableText {
    let own = if is_html {
        TableFormat::Html
    } else {
        TableFormat::Markdown
    };
    if !is_html && mode != Some(TableFormat::Html) {
        return TableText {
            text: src.to_vec(),
            format: TableFormat::Markdown,
        };
    }
    let parsed = if is_html {
        ocr_html::parse(src)
    } else {
        markdown::pipe_table(src)
    };
    let parsed = match parsed {
        Ok(p) => p,
        Err(_) => {
            return TableText {
                text: src.to_vec(),
                format: own,
            };
        }
    };
    let to = mode.unwrap_or(TableFormat::Markdown);
    // markdown keeps a spanned HTML table as HTML, the only lossless form;
    // inline (null) writes every table as pipes
    if to == TableFormat::Html || (mode.is_some() && parsed.spanned) {
        TableText {
            text: ocr_html::normalized(&parsed),
            format: TableFormat::Html,
        }
    } else {
        TableText {
            text: ocr_html::pipe(&parsed),
            format: TableFormat::Markdown,
        }
    }
}

/// The result of placing one table.
///
/// Upstream: `mistral_reply.zig:213  const TableText`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TableText {
    pub text: Vec<u8>,
    pub format: TableFormat,
}

/// Mistral's block type for a kind (docs/api.md OCR: Mistral); `page` never
/// reaches here, having no geometry.
///
/// Upstream: `mistral_reply.zig:233  pub fn blockType`.
pub fn block_type(kind: Kind) -> &'static str {
    match kind {
        Kind::Text | Kind::Footnote | Kind::Page => "text",
        Kind::Title | Kind::SectionHeader => "title",
        Kind::List => "list",
        Kind::Table => "table",
        Kind::Formula => "equation",
        Kind::Code => "code",
        Kind::Caption => "caption",
        Kind::PageHeader => "header",
        Kind::PageFooter => "footer",
        Kind::Picture => "image",
    }
}

impl super::run::PageSink for Encoder {
    fn page(
        &mut self,
        _source: u32,
        page: &OcrPage,
        rgb: &Rgb,
        enc: &mut Encodes,
        fault: &mut Fault,
    ) -> Result<(), StepError> {
        self.on_page(page, rgb, enc, fault)
    }
}

/// `{key: name, top_left_x, top_left_y, bottom_right_x, bottom_right_y}`
/// from an integer box.
///
/// Upstream: `mistral_reply.zig:252  fn boxObject`.
fn box_object(key: &str, name: &str, bx: [i32; 4]) -> Map<String, Value> {
    let mut o = Map::new();
    o.insert(key.into(), json!(name));
    for (k, v) in [
        ("top_left_x", bx[0]),
        ("top_left_y", bx[1]),
        ("bottom_right_x", bx[2]),
        ("bottom_right_y", bx[3]),
    ] {
        o.insert(k.into(), json!(v));
    }
    o
}

/// The HTTP status of each fault class (docs/api.md OCR: Failures).
///
/// Upstream: `mistral_reply.zig:262  pub fn status`.
pub fn status(class: Class) -> u16 {
    match class {
        Class::BadInput => 400,
        Class::Unreadable => 422,
        Class::Capacity => 503,
        Class::Internal => 500,
    }
}

/// `{"detail": [{"loc", "msg", "type"}]}`, the shape the SDKs parse as
/// HTTPValidationError; `loc` defaults to body.
///
/// Upstream: `mistral_reply.zig:270  pub fn errorBody`.
pub fn error_body(fault: &Fault) -> String {
    let kind = match fault.class {
        Class::BadInput => "bad_input",
        Class::Unreadable => "unreadable_page",
        Class::Capacity => "capacity",
        Class::Internal => "internal",
    };
    let loc: Vec<&str> = if fault.loc.is_empty() {
        vec!["body"]
    } else {
        fault.loc.iter().map(String::as_str).collect()
    };
    let item = json!({
        "loc": loc,
        "msg": fault.message,
        "type": kind,
    });
    serde_json::to_string(&json!({"detail": [item]})).unwrap_or_else(|_| {
        "{\"detail\": [{\"loc\": [\"body\"], \"msg\": \"out of memory\", \"type\": \"internal\"}]}"
            .into()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tables_per_table_format_a_spanned_html_table_kept_as_html_only_when_it_leaves_the_markdown() {
        // upstream mistral_test.zig:153
        let spanned = b"<table><tr><th>a</th><th>b</th></tr><tr><td colspan=\"2\">wide</td></tr></table>";
        let plain = b"<table><tr><td>a</td><td>b</td></tr></table>";
        let pipe = b"| x | y |\n| --- | --- |\n| 1 | 2 |";
        let inline_spanned = table_text(None, spanned, true);
        assert_eq!(inline_spanned.format, TableFormat::Markdown);
        let text = String::from_utf8_lossy(&inline_spanned.text);
        assert!(text.starts_with("| a | b |\n| --- | --- |\n| wide |"));
        let md_spanned = table_text(Some(TableFormat::Markdown), spanned, true);
        assert_eq!(md_spanned.text, spanned);
        assert_eq!(md_spanned.format, TableFormat::Html);
        let plain_out = table_text(Some(TableFormat::Markdown), plain, true);
        assert_eq!(plain_out.text, b"| a | b |\n| --- | --- |");
        assert_eq!(
            table_text(Some(TableFormat::Markdown), pipe, false).text,
            pipe
        );
        let as_html = table_text(Some(TableFormat::Html), pipe, false);
        assert_eq!(as_html.format, TableFormat::Html);
        assert_eq!(
            as_html.text,
            b"<table><tr><th>x</th><th>y</th></tr><tr><td>1</td><td>2</td></tr></table>"
        );
        // a table no reader parses keeps its text and its own format
        let broken = b"<table><tr><td>a</td>";
        assert_eq!(
            table_text(Some(TableFormat::Markdown), broken, true).format,
            TableFormat::Html
        );
    }

    #[test]
    fn every_error_is_an_http_validation_error_body_with_its_status() {
        // upstream mistral_test.zig:177 (status and body; the Retry-After
        // header rides the HTTP walk, which is skipped)
        for (class, http, kind) in [
            (Class::BadInput, 400, "bad_input"),
            (Class::Unreadable, 422, "unreadable_page"),
            (Class::Capacity, 503, "capacity"),
            (Class::Internal, 500, "internal"),
        ] {
            let fault = Fault {
                class,
                message: "why".into(),
                loc: if class == Class::BadInput {
                    vec!["body".into(), "pages".into()]
                } else {
                    Vec::new()
                },
                retry_after: if class == Class::Capacity { Some(1) } else { None },
            };
            assert_eq!(status(class), http);
            let v: Value = serde_json::from_str(&error_body(&fault)).unwrap();
            let detail = v["detail"].as_array().unwrap();
            assert_eq!(detail.len(), 1);
            assert_eq!(detail[0]["msg"], "why");
            assert_eq!(detail[0]["type"], kind);
            let loc = detail[0]["loc"].as_array().unwrap();
            assert_eq!(loc[0], "body");
            assert_eq!(loc.len(), if class == Class::BadInput { 2 } else { 1 });
        }
    }

    #[test]
    fn reader_kinds_map_to_the_block_types_in_docs_api_md_ocr_mistral() {
        // upstream mistral_test.zig:202
        assert_eq!(block_type(Kind::SectionHeader), "title");
        assert_eq!(block_type(Kind::Formula), "equation");
        assert_eq!(block_type(Kind::Footnote), "text");
        assert_eq!(block_type(Kind::PageHeader), "header");
        assert_eq!(block_type(Kind::PageFooter), "footer");
        assert_eq!(block_type(Kind::Picture), "image");
    }
}
