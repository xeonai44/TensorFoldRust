//! dots.mocr's OCR reader: our layout prompt, and the model's JSON block list
//! to normalized Markdown blocks.
//!
//! Port of `zig/src/families/dots_mocr/ocr.zig` (137 lines).

use serde_json::Value;
use tensorfold_core::ocr_html;
use tensorfold_core::picture_patches;

pub use tensorfold_engine::ocr::{Geometry, Kind, Ocr, OcrBlock, Quad};
pub use tensorfold_engine::vision::{PreparedImage, Size};

/// Our layout prompt (prompt.txt, also the oracle's `--prompt`); ocr_test.zig
/// checks it against each oracle run.
///
/// Upstream: `ocr.zig:10  pub const prompt`.
pub const PROMPT: &str = include_str!("../fixtures/prompt.txt");

/// Why the generated text or its request frame was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// The text does not follow the model's block grammar, or a table is malformed.
    Unreadable,
    /// The tower frame has a zero side.
    InvalidFrame,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::Unreadable => "Unreadable",
            Error::InvalidFrame => "InvalidFrame",
        })
    }
}

impl std::error::Error for Error {}

fn category(name: &str) -> Option<Kind> {
    Some(match name {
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
        _ => return None,
    })
}

/// The reader the family offers (`Offer.ocr`).
///
/// Upstream: `ocr.zig:13  pub const reader`.
pub const READER: Reader = Reader;

/// The reader value; its `Ocr` implementation reports [`Geometry::Block`] and
/// parses generated text in pixels of the original page.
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
    ) -> Result<Vec<OcrBlock>, tensorfold_engine::ocr::ParseError> {
        match parse(text, original, frame) {
            Ok(blocks) => Ok(blocks),
            Err(Error::Unreadable) => Err(Box::new(tensorfold_engine::ocr::Error::Unreadable)),
            Err(Error::InvalidFrame) => Err(Box::new(Error::InvalidFrame)),
        }
    }
}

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

/// The prepared image the tower reads, with the frame its boxes are in (the
/// resized size, one patch a grid cell).
///
/// Upstream: `ocr.zig:30  pub fn prepared`.
#[must_use]
pub fn prepared(p: picture_patches::Prepared, patch: u32) -> PreparedImage {
    PreparedImage {
        pixels: p.pixels,
        gh: p.gh,
        gw: p.gw,
        tokens: p.tokens,
        content_size: None,
        hash: p.hash,
        pieces: Vec::new(),
        frame: Some(Size {
            width: p.gw * patch,
            height: p.gh * patch,
        }),
    }
}

/// The model's JSON array of blocks.
///
/// Upstream: `ocr.zig:35  pub fn parse`.
///
/// # Errors
/// [`Error::InvalidFrame`] for a zero frame side, [`Error::Unreadable`] when
/// the text is not the model's block grammar or a table does not parse.
pub fn parse(text: &[u8], original: Size, frame: Size) -> Result<Vec<OcrBlock>, Error> {
    if frame.width == 0 || frame.height == 0 {
        return Err(Error::InvalidFrame);
    }
    let doc: Value =
        serde_json::from_slice(trim_ws(text)).map_err(|_| Error::Unreadable)?;
    let Value::Array(items) = doc else {
        return Err(Error::Unreadable);
    };
    let mut blocks = Vec::with_capacity(items.len());
    for item in &items {
        let Value::Object(obj) = item else {
            return Err(Error::Unreadable);
        };
        let Some(Value::String(name)) = obj.get("category") else {
            return Err(Error::Unreadable);
        };
        // Upstream logs the first unknown category once and reads it as text.
        let kind = category(name).unwrap_or(Kind::Text);
        let quad = box_of(obj.get("bbox").ok_or(Error::Unreadable)?, original, frame)?;
        if kind == Kind::Picture {
            blocks.push(OcrBlock {
                content: Vec::new(),
                quad: Some(quad),
                kind,
            });
            continue;
        }
        let Some(Value::String(field)) = obj.get("text") else {
            return Err(Error::Unreadable);
        };
        let body = trim_ws(field.as_bytes());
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
///
/// Upstream: `ocr.zig:69  fn box`.
fn box_of(v: &Value, original: Size, frame: Size) -> Result<Quad, Error> {
    let Value::Array(items) = v else {
        return Err(Error::Unreadable);
    };
    if items.len() != 4 {
        return Err(Error::Unreadable);
    }
    let mut n = [0f64; 4];
    for (x, dst) in items.iter().zip(n.iter_mut()) {
        *dst = match x {
            Value::Number(num) => {
                if let Some(i) = num.as_i64() {
                    i as f64
                } else if let Some(u) = num.as_u64() {
                    u as f64
                } else {
                    num.as_f64().ok_or(Error::Unreadable)?
                }
            }
            _ => return Err(Error::Unreadable),
        };
        if !dst.is_finite() {
            return Err(Error::Unreadable);
        }
    }
    let sx = f64::from(original.width) / f64::from(frame.width);
    let sy = f64::from(original.height) / f64::from(frame.height);
    let x1 = (n[0].min(n[2]) * sx) as f32;
    let x2 = (n[0].max(n[2]) * sx) as f32;
    let y1 = (n[1].min(n[3]) * sy) as f32;
    let y2 = (n[1].max(n[3]) * sy) as f32;
    if !x2.is_finite() || !y2.is_finite() || !x1.is_finite() || !y1.is_finite() {
        return Err(Error::Unreadable);
    }
    Ok([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
}

/// A block's trimmed text as normalized Markdown (docs/api.md OCR: Reader
/// Markdown); empty: nothing to keep.
///
/// Upstream: `ocr.zig:90  fn normalize`.
fn normalize(kind: Kind, body: &[u8]) -> Result<Vec<u8>, Error> {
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
    for part in parts {
        out.extend_from_slice(part);
    }
    out
}

/// Upstream: `ocr.zig:102  fn heading`.
fn heading(marker: &[u8], body: &[u8]) -> Vec<u8> {
    if body.first() == Some(&b'#') {
        body.to_vec()
    } else {
        cat(&[marker, body])
    }
}

/// Display math with one outer `$$…$$`, `\[…\]` or `$…$` removed; LaTeX
/// otherwise kept verbatim.
///
/// Upstream: `ocr.zig:107  fn formula`.
fn formula(body: &[u8]) -> Vec<u8> {
    let latex = trim_ws(unwrap(body));
    if latex.is_empty() {
        return Vec::new();
    }
    cat(&[b"$$\n", latex, b"\n$$"])
}

/// Upstream: `ocr.zig:113  fn unwrap`.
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

/// One HTML table as a GFM pipe table, or as clean HTML when it has spans; a
/// table that does not parse is unreadable.
///
/// Upstream: `ocr.zig:122  fn table`.
fn table(body: &[u8]) -> Result<Vec<u8>, Error> {
    let t = ocr_html::parse(body).map_err(|_| Error::Unreadable)?;
    Ok(if t.spanned {
        ocr_html::normalized(&t)
    } else {
        ocr_html::pipe(&t)
    })
}

/// Whether a list item already starts with a Markdown marker: `-`, `*`, `+`,
/// or digits and `.` or `)`, then a space.
///
/// Upstream: `ocr.zig:131  fn listMarker`.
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{Config, GENERATION, SAMPLE};
    use crate::image::{ImageError, Processor};
    use sha2::{Digest, Sha256};
    use std::path::Path;

    const PREPROCESSOR: &str = include_str!("../fixtures/preprocessor_config.json");
    const PAGE_JSON: &str = include_str!("../fixtures/ocr-page.json");
    const LINE_JSON: &str = include_str!("../fixtures/ocr-one-line.json");
    const CUT_JSON: &str = include_str!("../fixtures/ocr-page-cut.json");

    /// One oracle run on one of our pages (fixtures/README.md): its input, frame
    /// and hashes, without the model's text.
    struct Fixture {
        image_sha256: String,
        original: [u32; 2],
        frame: [u32; 2],
        prompt_sha256: String,
        eos_reached: bool,
        output_tokens: usize,
        output_ids_sha256: String,
        text_sha256: String,
    }

    fn fixture(text: &str) -> Fixture {
        let v: Value = serde_json::from_str(text).unwrap();
        let pair = |key: &str| -> [u32; 2] {
            [
                v[key][0].as_u64().unwrap() as u32,
                v[key][1].as_u64().unwrap() as u32,
            ]
        };
        Fixture {
            image_sha256: v["image_sha256"].as_str().unwrap().to_string(),
            original: pair("original"),
            frame: pair("frame"),
            prompt_sha256: v["prompt_sha256"].as_str().unwrap().to_string(),
            eos_reached: v["eos_reached"].as_bool().unwrap(),
            output_tokens: v["output_tokens"].as_u64().unwrap() as usize,
            output_ids_sha256: v["output_ids_sha256"].as_str().unwrap().to_string(),
            text_sha256: v["text_sha256"].as_str().unwrap().to_string(),
        }
    }

    fn hex(bytes: &[u8]) -> String {
        Sha256::digest(bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect()
    }

    fn size(pair: [u32; 2]) -> Size {
        Size {
            width: pair[0],
            height: pair[1],
        }
    }

    fn read(f: &Fixture, text: &[u8]) -> Result<Vec<OcrBlock>, Error> {
        parse(text, size(f.original), size(f.frame))
    }

    fn single(text: &[u8], kind: Kind) -> Vec<u8> {
        let blocks = parse(text, size([100, 100]), size([100, 100])).unwrap();
        assert_eq!(1, blocks.len());
        assert_eq!(kind, blocks[0].kind);
        blocks[0].content.clone()
    }

    /// The end marker an ended oracle run keeps in its text; the server stops
    /// before it.
    const END_MARKER: &str = "<|endofassistant|>";

    /// Oracle run `name`'s text (`dir`/name/result.json) once page, prompt, ids
    /// and text match `f`; no end marker.
    ///
    /// Labelled adaptation: `result.json` is read into `serde_json::Value`
    /// instead of Zig's ignored-unknown-fields struct.
    fn oracle_text(dir: &Path, name: &str, f: &Fixture) -> Vec<u8> {
        let path = dir.join(name).join("result.json");
        let bytes = std::fs::read(&path).unwrap();
        let run: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(f.image_sha256, run["image_sha256"].as_str().unwrap());
        let prompt = run["prompt"].as_str().unwrap();
        assert_eq!(f.prompt_sha256, hex(prompt.as_bytes()));
        let ids = run["output_ids"].as_array().unwrap();
        assert_eq!(f.output_tokens, ids.len());
        let mut hasher = Sha256::new();
        for id in ids {
            let le = (id.as_u64().unwrap() as u32).to_le_bytes();
            hasher.update(le);
        }
        assert_eq!(f.output_ids_sha256, hex(&hasher.finalize()));
        let text = run["text"].as_str().unwrap();
        assert_eq!(f.text_sha256, hex(text.as_bytes()));
        if !f.eos_reached {
            return text.as_bytes().to_vec();
        }
        assert!(text.ends_with(END_MARKER));
        text.as_bytes()[..text.len() - END_MARKER.len()].to_vec()
    }

    /// Mirrors `ocr_test.zig:74` "dots: the reader's prompt is the one every
    /// oracle run recorded".
    #[test]
    fn reader_prompt_is_the_one_every_oracle_run_recorded() {
        for text in [PAGE_JSON, LINE_JSON, CUT_JSON] {
            assert_eq!(fixture(text).prompt_sha256, hex(PROMPT.as_bytes()));
        }
        assert_eq!(Geometry::Block, READER.geometry());
    }

    /// Mirrors `ocr_test.zig:82` "dots: oracle runs in TF_DOTS_OCR_DIR match
    /// their fixtures' hashes and read as their pages".
    #[test]
    fn oracle_runs_in_tf_dots_ocr_dir_match_their_fixtures_hashes_and_read_as_their_pages() {
        let Some(dir) = std::env::var_os("TF_DOTS_OCR_DIR") else {
            return;
        };
        let dir = Path::new(&dir);
        let page = fixture(PAGE_JSON);
        let blocks = read(&page, &oracle_text(dir, "page", &page)).unwrap();
        let kinds = [
            Kind::PageHeader,
            Kind::PageHeader,
            Kind::SectionHeader,
            Kind::SectionHeader,
            Kind::Text,
            Kind::Caption,
            Kind::Table,
            Kind::SectionHeader,
            Kind::List,
        ];
        assert_eq!(kinds.len(), blocks.len());
        for (kind, block) in kinds.iter().zip(&blocks) {
            assert_eq!(*kind, block.kind);
            assert!(!block.content.is_empty());
            for q in block.quad.unwrap() {
                assert!((0.0..=1240.0).contains(&q[0]) && (0.0..=1754.0).contains(&q[1]));
            }
        }
        // The page's table has a spanned header cell, so it stays one clean HTML table.
        let table = String::from_utf8(blocks[6].content.clone()).unwrap();
        assert!(table.starts_with("<table>") && table.ends_with("</table>"));
        let line = fixture(LINE_JSON);
        let one = read(&line, &oracle_text(dir, "one-line", &line)).unwrap();
        assert_eq!(1, one.len());
        assert_eq!(Kind::Text, one[0].kind);
        assert_eq!(b"TensorFold reads one line of text.", one[0].content.as_slice());
        let cut = fixture(CUT_JSON);
        assert_eq!(
            Err(Error::Unreadable),
            read(&cut, &oracle_text(dir, "page-cut", &cut))
        );
    }

    /// Our test page's blocks as the model writes them (fixtures/README.md,
    /// `pages`), in a 1232 x 1764 frame.
    const PAGE_BLOCKS: &str = r#"[{"bbox": [70, 50, 410, 90], "category": "Page-header", "text": "TENSORFOLD READER NOTES"},
 {"bbox": [985, 55, 1115, 90], "category": "Page-header", "text": "March 2026"},
 {"bbox": [70, 150, 585, 210], "category": "Title", "text": "Reading a Page Twice"},
 {"bbox": [70, 255, 565, 305], "category": "Section-header", "text": "1. Why the second read matters"},
 {"bbox": [70, 330, 945, 460], "category": "Text", "text": "A reader that sees the same page twice must give the same blocks twice."},
 {"bbox": [70, 520, 455, 555], "category": "Caption", "text": "Table 1: Tokens written per input"},
 {"bbox": [70, 565, 1100, 825], "category": "Table", "text": "<table><tr><th rowspan=\"2\">Reader</th><th colspan=\"2\">Tokens written</th></tr><tr><th>Page</th><th>Line</th></tr><tr><td>First reader</td><td>612</td><td>41</td></tr></table>"},
 {"bbox": [95, 950, 600, 1000], "category": "List-item", "text": "The blocks come back in reading order."},
 {"bbox": [600, 1685, 630, 1715], "category": "Page-footer", "text": "3"}]"#;

    /// Mirrors `ocr_test.zig:120` "dots: a page reads as headers, title, text,
    /// caption, spanned table, list and footer blocks".
    #[test]
    fn a_page_reads_as_headers_title_text_caption_spanned_table_list_and_footer_blocks() {
        let blocks = read(&fixture(PAGE_JSON), PAGE_BLOCKS.as_bytes()).unwrap();
        let kinds = [
            Kind::PageHeader,
            Kind::PageHeader,
            Kind::Title,
            Kind::SectionHeader,
            Kind::Text,
            Kind::Caption,
            Kind::Table,
            Kind::List,
            Kind::PageFooter,
        ];
        assert_eq!(kinds.len(), blocks.len());
        for (kind, block) in kinds.iter().zip(&blocks) {
            assert_eq!(*kind, block.kind);
        }
        // The first box [70, 50, 410, 90] in the 1232 x 1764 frame, in the
        // 1240 x 1754 original.
        let sx = 1240.0f32 / 1232.0;
        let sy = 1754.0f32 / 1764.0;
        let want: Quad = [
            [70.0 * sx, 50.0 * sy],
            [410.0 * sx, 50.0 * sy],
            [410.0 * sx, 90.0 * sy],
            [70.0 * sx, 90.0 * sy],
        ];
        for (w, g) in want.iter().zip(blocks[0].quad.unwrap().iter()) {
            for (x, y) in w.iter().zip(g.iter()) {
                assert!((x - y).abs() < 1e-3, "{x} vs {y}");
            }
        }
        assert_eq!(b"TENSORFOLD READER NOTES", blocks[0].content.as_slice());
        assert_eq!(b"# Reading a Page Twice", blocks[2].content.as_slice());
        assert_eq!(
            b"## 1. Why the second read matters",
            blocks[3].content.as_slice()
        );
        // A table with spans stays one clean HTML table.
        let table = String::from_utf8(blocks[6].content.clone()).unwrap();
        assert!(table.starts_with("<table>") && table.ends_with("</table>"));
        assert!(table.contains("<th colspan=\"2\">Tokens written</th>"));
        assert_eq!(
            b"- The blocks come back in reading order.",
            blocks[7].content.as_slice()
        );
        assert_eq!(b"3", blocks[8].content.as_slice());
    }

    /// Mirrors `ocr_test.zig:143` "dots: one line reads as one text block".
    #[test]
    fn one_line_reads_as_one_text_block() {
        let text = r#"[{"bbox": [20, 20, 600, 70], "category": "Text", "text": "TensorFold reads one line of text."}]"#;
        let blocks = read(&fixture(LINE_JSON), text.as_bytes()).unwrap();
        assert_eq!(1, blocks.len());
        assert_eq!(Kind::Text, blocks[0].kind);
        assert_eq!(
            b"TensorFold reads one line of text.",
            blocks[0].content.as_slice()
        );
    }

    /// Mirrors `ocr_test.zig:154` "dots: output cut by the token limit is
    /// unreadable".
    #[test]
    fn output_cut_by_the_token_limit_is_unreadable() {
        // A block list stopped inside its first string, as a run that reaches
        // max_tokens leaves it.
        let text = r#"[{"bbox": [70, 50, 410, 90], "category": "Page-header", "text": "TENSORFOLD REA"#;
        assert_eq!(
            Err(Error::Unreadable),
            read(&fixture(CUT_JSON), text.as_bytes())
        );
    }

    fn processor() -> Processor {
        Processor::parse(PREPROCESSOR, &Config::parse(SAMPLE, GENERATION).unwrap()).unwrap()
    }

    /// Mirrors `ocr_test.zig:163` "dots: boxes scale to the original from the
    /// frames of two token budgets".
    #[test]
    fn boxes_scale_to_the_original_from_the_frames_of_two_token_budgets() {
        let p = processor();
        let original = Size {
            width: 1700,
            height: 2250,
        };
        let mut frames = [Size::default(); 2];
        for (budget, frame) in [14400u32, 1200].into_iter().zip(frames.iter_mut()) {
            let rgb = tensorfold_core::picture::Rgb {
                width: 1700,
                height: 2250,
                pixels: vec![255u8; 1700 * 2250 * 3],
            };
            let prepared = prepared(p.prepare_rgb(rgb, 0, budget).unwrap(), p.patches.patch);
            *frame = prepared.frame.unwrap();
            // One block covering the frame's middle half covers the original's middle half.
            let text = format!(
                r#"[{{"bbox": [{}, {}, {}, {}], "category": "Text", "text": "x"}}]"#,
                frame.width / 4,
                frame.height / 4,
                frame.width / 4 * 3,
                frame.height / 4 * 3
            );
            let blocks = parse(text.as_bytes(), original, *frame).unwrap();
            let q = blocks[0].quad.unwrap();
            let sx = 1700.0f32 / frame.width as f32;
            let sy = 2250.0f32 / frame.height as f32;
            assert!(((frame.width / 4) as f32 * sx - q[0][0]).abs() < 1e-3);
            assert!(((frame.height / 4 * 3) as f32 * sy - q[2][1]).abs() < 1e-3);
            assert!((1700.0 / 4.0 - q[0][0]).abs() < 1700.0 / frame.width as f32 * 2.0);
            assert!((2250.0 / 4.0 * 3.0 - q[2][1]).abs() < 2250.0 / frame.height as f32 * 4.0);
        }
        assert!(frames[0].width > frames[1].width && frames[0].height > frames[1].height);
    }

    /// A golden case: the token budget, the frame smart_resize gives, one box
    /// in frame pixels and in client pixels.
    struct Golden {
        budget: u32,
        frame: Size,
        tokens: u32,
        model: [u32; 4],
        client: [f32; 4],
    }

    /// A 1000 x 333 page; each row's numbers are worked by hand from the
    /// processor's rules, not from the code under test.
    const GOLDENS: [Golden; 2] = [
        // ample budget: rows = roundEven(333/28 = 11.89)*28 = 336, cols =
        // roundEven(1000/28 = 35.71)*28 = 1008
        Golden {
            budget: 16384,
            frame: Size {
                width: 1008,
                height: 336,
            },
            tokens: 24 * 72 / 4,
            model: [126, 112, 882, 224],
            client: [125.0, 111.0, 875.0, 222.0],
        },
        // 100 tokens, 78400 px: d = sqrt(333000/78400) = 2.061;
        // floor(333/d/28)*28 = 140, floor(1000/d/28)*28 = 476
        Golden {
            budget: 100,
            frame: Size {
                width: 476,
                height: 140,
            },
            tokens: 10 * 34 / 4,
            model: [119, 35, 357, 105],
            client: [250.0, 83.25, 750.0, 249.75],
        },
    ];

    /// Mirrors `ocr_test.zig:200` "dots: golden boxes on a 1000 x 333 page come
    /// back in the client's pixels from two stretched frames".
    #[test]
    fn golden_boxes_on_a_1000_x_333_page_come_back_in_the_clients_pixels_from_two_stretched_frames() {
        let p = processor();
        let original = Size {
            width: 1000,
            height: 333,
        };
        for g in &GOLDENS {
            let rgb = tensorfold_core::picture::Rgb {
                width: 1000,
                height: 333,
                pixels: vec![200u8; 1000 * 333 * 3],
            };
            // smart_resize stretches each side to a multiple of 28 (14 px
            // patches, 2 x 2 merge); it never pads
            let prepared = prepared(p.prepare_rgb(rgb, 0, g.budget).unwrap(), p.patches.patch);
            // so the frame is the whole resized page (processor-reference.json:
            // HF's 217 x 300 gives 224 x 308)
            assert_eq!(Some(g.frame), prepared.frame);
            assert_eq!(g.tokens, prepared.tokens);
            // the frame's aspect differs from the page's (3.0 or 3.4 against
            // 3.003), so x and y scale apart
            let text = format!(
                r#"[{{"bbox": [{}, {}, {}, {}], "category": "Text", "text": "x"}}]"#,
                g.model[0], g.model[1], g.model[2], g.model[3]
            );
            let blocks = parse(text.as_bytes(), original, prepared.frame.unwrap()).unwrap();
            assert_eq!(1, blocks.len());
            let q = blocks[0].quad.unwrap();
            let want: Quad = [
                [g.client[0], g.client[1]],
                [g.client[2], g.client[1]],
                [g.client[2], g.client[3]],
                [g.client[0], g.client[3]],
            ];
            for (w, got) in want.iter().zip(q.iter()) {
                assert!((w[0] - got[0]).abs() < 1e-3);
                assert!((w[1] - got[1]).abs() < 1e-3);
            }
        }
    }

    /// Mirrors `ocr_test.zig:227` "dots: prepare reports the processor's
    /// resized size as the frame".
    #[test]
    fn prepare_reports_the_processors_resized_size_as_the_frame() {
        let f = fixture(PAGE_JSON);
        let p = processor();
        let rgb = tensorfold_core::picture::Rgb {
            width: f.original[0] as usize,
            height: f.original[1] as usize,
            pixels: vec![128u8; f.original[0] as usize * f.original[1] as usize * 3],
        };
        let prepared = prepared(p.prepare_rgb(rgb, 0, 14400).unwrap(), p.patches.patch);
        assert_eq!(126, prepared.gh);
        assert_eq!(88, prepared.gw);
        assert_eq!(Some(size(f.frame)), prepared.frame);
        let frame = prepared.frame.unwrap();
        assert_eq!(1232 * 1764, frame.width * frame.height);
    }

    /// Mirrors `ocr_test.zig:242` "dots: categories map to kinds and content is
    /// normalized Markdown".
    #[test]
    fn categories_map_to_kinds_and_content_is_normalized_markdown() {
        let cases = [
            ("Title", "Results", Kind::Title, "# Results"),
            ("Title", "# Results", Kind::Title, "# Results"),
            ("Section-header", "Methods", Kind::SectionHeader, "## Methods"),
            (
                "Section-header",
                "### 2.1 Data",
                Kind::SectionHeader,
                "### 2.1 Data",
            ),
            ("Formula", "$$E = mc^2$$", Kind::Formula, "$$\nE = mc^2\n$$"),
            (
                "Formula",
                "\\\\[ a + b \\\\]",
                Kind::Formula,
                "$$\na + b\n$$",
            ),
            ("Formula", "$x$", Kind::Formula, "$$\nx\n$$"),
            ("Formula", "x^2", Kind::Formula, "$$\nx^2\n$$"),
            (
                "Table",
                "<table><tr><td>a</td><td>b</td></tr><tr><td>1</td><td>2</td></tr></table>",
                Kind::Table,
                "| a | b |\n| --- | --- |\n| 1 | 2 |",
            ),
            ("List-item", "first", Kind::List, "- first"),
            ("List-item", "- second", Kind::List, "- second"),
            ("List-item", "3. third", Kind::List, "3. third"),
            ("Caption", "TABLE I", Kind::Caption, "TABLE I"),
            ("Footnote", "a note", Kind::Footnote, "a note"),
            ("Page-header", "2763", Kind::PageHeader, "2763"),
            ("Page-footer", "page 2", Kind::PageFooter, "page 2"),
            ("Text", "  body  ", Kind::Text, "body"),
            ("Diagram", "unknown", Kind::Text, "unknown"),
        ];
        for (category, text, kind, want) in cases {
            let block = format!(
                r#"[{{"bbox": [1, 2, 3, 4], "category": "{category}", "text": "{text}"}}]"#
            );
            assert_eq!(
                want.as_bytes(),
                single(block.as_bytes(), kind).as_slice(),
                "{category}: {text}"
            );
        }
    }

    /// Mirrors `ocr_test.zig:273` "dots: pictures keep empty content, empty
    /// blocks drop, reversed boxes swap".
    #[test]
    fn pictures_keep_empty_content_empty_blocks_drop_reversed_boxes_swap() {
        // run011's case: a block whose text is empty is dropped; a picture
        // needs no text.
        let text = r#"[{"bbox": [10, 20, 30, 40], "category": "Picture"},
 {"bbox": [1, 1, 5, 5], "category": "Text", "text": "  "},
 {"bbox": [1, 1, 5, 5], "category": "Title", "text": ""},
 {"bbox": [50, 60, 10, 20], "category": "Text", "text": "kept", "extra": 1},
 {"bbox": [0.5, 1.5, 2.5, 3.5], "category": "Picture", "text": "ignored"}]"#;
        let blocks = parse(
            text.as_bytes(),
            Size {
                width: 200,
                height: 400,
            },
            Size {
                width: 100,
                height: 200,
            },
        )
        .unwrap();
        assert_eq!(3, blocks.len());
        assert_eq!(Kind::Picture, blocks[0].kind);
        assert_eq!(b"", blocks[0].content.as_slice());
        assert_eq!(
            [[20.0, 40.0], [60.0, 40.0], [60.0, 80.0], [20.0, 80.0]],
            blocks[0].quad.unwrap()
        );
        assert_eq!(b"kept", blocks[1].content.as_slice());
        assert_eq!(
            [[20.0, 40.0], [100.0, 40.0], [100.0, 120.0], [20.0, 120.0]],
            blocks[1].quad.unwrap()
        );
        assert_eq!(
            [[1.0, 3.0], [5.0, 3.0], [5.0, 7.0], [1.0, 7.0]],
            blocks[2].quad.unwrap()
        );
        assert_eq!(
            0,
            parse(
                b" [] \n",
                Size {
                    width: 1,
                    height: 1
                },
                Size {
                    width: 1,
                    height: 1
                }
            )
            .unwrap()
            .len()
        );
    }

    /// Mirrors `ocr_test.zig:296` "dots: text outside the block grammar is
    /// unreadable".
    #[test]
    fn text_outside_the_block_grammar_is_unreadable() {
        for text in [
            "",
            "not json",
            r#"{"bbox": [1, 2, 3, 4], "category": "Text", "text": "x"}"#,
            r#"{"layout": [{"bbox": [1, 2, 3, 4], "category": "Text", "text": "x"}]}"#,
            "[1]",
            r#"[{"category": "Text", "text": "x"}]"#,
            r#"[{"bbox": [1, 2, 3], "category": "Text", "text": "x"}]"#,
            r#"[{"bbox": [1, 2, 3, "4"], "category": "Text", "text": "x"}]"#,
            r#"[{"bbox": [1, 2, 3, 1e999], "category": "Text", "text": "x"}]"#,
            r#"[{"bbox": [1, 2, 3, 4], "category": 7, "text": "x"}]"#,
            r#"[{"bbox": [1, 2, 3, 4], "text": "x"}]"#,
            r#"[{"bbox": [1, 2, 3, 4], "category": "Text"}]"#,
            r#"[{"bbox": [1, 2, 3, 4], "category": "Text", "text": null}]"#,
            r#"[{"bbox": [1, 2, 3, 4], "category": "Table", "text": "<table><tr><td>a</td></tr></table> trailing"}]"#,
            r#"[{"bbox": [1, 2, 3, 4], "category": "Table", "text": "a | b"}]"#,
        ] {
            assert_eq!(
                Err(Error::Unreadable),
                parse(
                    text.as_bytes(),
                    Size {
                        width: 10,
                        height: 10
                    },
                    Size {
                        width: 10,
                        height: 10
                    }
                ),
                "{text}"
            );
        }
    }

    fn crc32(bytes: &[u8]) -> u32 {
        let mut crc = 0xffff_ffffu32;
        for &b in bytes {
            crc ^= u32::from(b);
            for _ in 0..8 {
                crc = if crc & 1 != 0 {
                    0xedb8_8320 ^ (crc >> 1)
                } else {
                    crc >> 1
                };
            }
        }
        !crc
    }

    /// A PNG of a `w` x `h` RGB header, an empty IDAT and IEND: the size check
    /// runs before the image data is read.
    ///
    /// Labelled adaptation: `std.hash.Crc32` becomes the small table-less
    /// `crc32` helper above.
    fn png_header(w: u32, h: u32) -> Vec<u8> {
        let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
        let mut head = [0u8; 13];
        head[0..4].copy_from_slice(&w.to_be_bytes());
        head[4..8].copy_from_slice(&h.to_be_bytes());
        head[8..].copy_from_slice(&[8, 2, 0, 0, 0]);
        for (kind, data) in [
            ("IHDR", &head[..]),
            ("IDAT", &b""[..]),
            ("IEND", &b""[..]),
        ] {
            out.extend_from_slice(&(data.len() as u32).to_be_bytes());
            // The CRC covers the chunk type then its data.
            let mut chunk = kind.as_bytes().to_vec();
            chunk.extend_from_slice(data);
            let crc = crc32(&chunk);
            out.extend_from_slice(kind.as_bytes());
            out.extend_from_slice(data);
            out.extend_from_slice(&crc.to_be_bytes());
        }
        out
    }

    /// Mirrors `ocr_test.zig:339` "dots: the processor refuses a page past 16
    /// megapixels and passes one at the limit to the decoder".
    #[test]
    fn the_processor_refuses_a_page_past_16_megapixels_and_passes_one_at_the_limit_to_the_decoder() {
        let p = processor();
        // 4097 x 4096 is one row past 16 Mi pixels: refused from the header,
        // the 400 docs/api.md names for dots.mocr
        assert_eq!(
            Err(ImageError::Oversized),
            p.prepare(&png_header(4097, 4096), 16384)
        );
        assert_eq!(
            Err(ImageError::Oversized),
            p.prepare(&png_header(8193, 16), 16384)
        );
        // exactly 4096 x 4096 passes the size check and fails only on the
        // missing image data
        assert_eq!(
            Err(ImageError::Invalid),
            p.prepare(&png_header(4096, 4096), 16384)
        );
    }
}
