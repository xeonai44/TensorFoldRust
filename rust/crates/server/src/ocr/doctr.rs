//! POST /ocr in the docTR API's contract: `files` parts and query options in
//! (docs/api.md OCR: docTR).
//!
//! Port of `zig/src/server/ocr/doctr.zig` (331 lines): options, multipart
//! files, the OCROut encoder and error body are ported; the HTTP `post`
//! handler waits for the OCR routes in the axum router.

use super::geometry;
use super::lines;
use super::route;
use super::types::{Class, Fault, OcrPage, Source, SourceKind, StepError};
use crate::multipart;
use crate::query;
use serde_json::{json, Map, Value};
use tensorfold_engine::ocr::{Geometry, Quad};

/// The query options that shape the reply; every other option is ignored
/// or refused by `options`.
///
/// Upstream: `doctr.zig:24  pub const Options`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Options {
    /// Boxes `[xmin, ymin, xmax, ymax]`; false: 8 floats, TL, TR, BR, BL.
    pub straight: bool,
    /// One block a source block; false: one block a page.
    pub blocks: bool,
    /// One line a text line; false: one block holding one line of all the
    /// page's words.
    pub lines: bool,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            straight: true,
            blocks: false,
            lines: true,
        }
    }
}

/// Content options TensorFold cannot honour, accepted at their documented
/// default: off (docTR's docs, using_models).
///
/// Upstream: `doctr.zig:35  const fixed_flags`.
const FIXED_FLAGS: [&str; 3] = ["detect_tables", "detect_layout", "straighten_pages"];
/// The documented default of `paragraph_break` (docTR's docs: "default:
/// 0.035"); any other value is refused.
///
/// Upstream: `doctr.zig:37  const paragraph_break`.
const PARAGRAPH_BREAK: f64 = 0.035;
/// Detector thresholds: TensorFold has no text detector, so any value is
/// refused (docTR's docs state no API default).
///
/// Upstream: `doctr.zig:39  const detector`.
const DETECTOR: [&str; 2] = ["bin_thresh", "box_thresh"];
/// Metadata options: any boolean is accepted; `language` stays null and
/// `orientation` 0 (the page as sent).
///
/// Upstream: `doctr.zig:41  const metadata`.
const METADATA: [&str; 2] = ["detect_orientation", "detect_language"];

fn bad(fault: &mut Fault, message: impl Into<String>) -> Result<(), StepError> {
    fault.fail(Class::BadInput, message)
}

fn bad_value<T>(fault: &mut Fault, message: impl Into<String>) -> Result<T, StepError> {
    fault.fail(Class::BadInput, message)?;
    unreachable!("fault.fail returned Ok")
}

/// The query's options: booleans as query words; content options at their
/// documented defaults; model options unread.
///
/// Upstream: `doctr.zig:71  pub fn options`.
///
/// # Errors
/// [`StepError::Faulted`] with `fault` filled as bad input.
pub fn options(path: &str, fault: &mut Fault) -> Result<Options, StepError> {
    for m in METADATA {
        boolean(path, m, fault)?;
    }
    for f in FIXED_FLAGS {
        if let Some(v) = boolean(path, f, fault)? {
            if v {
                return bad_value(
                    fault,
                    format!(
                        "{f}={v} is not supported; TensorFold reads pages with {f}=false"
                    ),
                );
            }
        }
    }
    if let Some(text) = param(path, "paragraph_break", fault)? {
        let text_s = String::from_utf8_lossy(&text);
        let trimmed = text_s.trim_matches(' ');
        let Ok(v) = trimmed.parse::<f64>() else {
            return bad_value(fault, "paragraph_break must be a number");
        };
        if v != PARAGRAPH_BREAK {
            return bad_value(
                fault,
                format!(
                    "paragraph_break={text_s} is not supported; TensorFold reads pages with paragraph_break=0.035"
                ),
            );
        }
    }
    for name in DETECTOR {
        if param(path, name, fault)?.is_some() {
            return bad_value(
                fault,
                format!(
                    "{name} is not supported: TensorFold has no text detector to apply it to; leave it out"
                ),
            );
        }
    }
    Ok(Options {
        straight: boolean(path, "assume_straight_pages", fault)?.unwrap_or(true),
        blocks: boolean(path, "resolve_blocks", fault)?.unwrap_or(false),
        lines: boolean(path, "resolve_lines", fault)?.unwrap_or(true),
    })
}

fn boolean(path: &str, name: &str, fault: &mut Fault) -> Result<Option<bool>, StepError> {
    let Some(text) = param(path, name, fault)? else {
        return Ok(None);
    };
    match query::boolean(&text) {
        Some(v) => Ok(Some(v)),
        None => bad_value(
            fault,
            format!("{name} must be a boolean (true, false, 1, 0, yes, no, on or off)"),
        ),
    }
}

fn param(path: &str, name: &str, fault: &mut Fault) -> Result<Option<Vec<u8>>, StepError> {
    match query::get(path, name) {
        Ok(v) => Ok(v.map(|c| c.into_owned())),
        Err(query::Error::Malformed) => {
            bad_value(fault, format!("the {name} query parameter is malformed"))
        }
        Err(query::Error::Repeated) => bad_value(
            fault,
            format!("the {name} query parameter is repeated; send it once"),
        ),
    }
}

/// The body's multipart parts, read here when `?format=doctr` chose the
/// dialect before any part was parsed.
///
/// Upstream: `doctr.zig:105  fn partsOf`.
pub fn parts_of<'a>(
    content_type: Option<&str>,
    body: &'a [u8],
    fault: &mut Fault,
) -> Result<Vec<multipart::Part<'a>>, StepError> {
    let ct = content_type.unwrap_or("").as_bytes();
    let semi = ct.iter().position(|&b| b == b';').unwrap_or(ct.len());
    let media = trim(&ct[..semi], b" \t");
    if !media.eq_ignore_ascii_case(b"multipart/form-data") {
        return bad_value(
            fault,
            "a docTR request is multipart/form-data with one or more files parts",
        );
    }
    let Some(bound) = multipart::boundary(ct) else {
        return bad_value(fault, "multipart/form-data needs a boundary parameter");
    };
    match multipart::parse(body, bound) {
        Ok(p) => Ok(p),
        Err(_) => bad_value(fault, "the multipart body is malformed"),
    }
}

/// The `files` parts in order as sources: the part type exactly as docTR
/// checks it, and the file's name.
///
/// Upstream: `doctr.zig:118  pub fn files`.
pub fn files(
    parts: &[multipart::Part<'_>],
    pdf_on: bool,
    fault: &mut Fault,
) -> Result<Vec<Source>, StepError> {
    if route::mixed(parts) {
        bad(fault, route::MIXED_PARTS)?;
    }
    let mut out = Vec::new();
    for p in parts {
        if p.name.as_ref() != b"files" {
            continue;
        }
        let mime = p.content_type.unwrap_or(b"");
        let name = String::from_utf8_lossy(p.filename.as_deref().unwrap_or(b"")).into_owned();
        let is_pdf = mime == b"application/pdf";
        if !is_pdf && mime != b"image/jpeg" && mime != b"image/png" {
            return bad_value(
                fault,
                match p.content_type {
                    Some(ct) => format!(
                        "files part \"{name}\" has type {}; send image/jpeg, image/png or application/pdf",
                        String::from_utf8_lossy(ct)
                    ),
                    None => format!(
                        "files part \"{name}\" has no Content-Type; send image/jpeg, image/png or application/pdf"
                    ),
                },
            );
        }
        if is_pdf && !pdf_on {
            return bad_value(fault, crate::pdf::OFF_MESSAGE);
        }
        let sel = crate::pdf::Selection::AllWithin(if is_pdf { u32::MAX } else { 1 });
        out.push(Source {
            name,
            bytes: p.body.to_vec(),
            kind: if is_pdf {
                SourceKind::Pdf
            } else {
                SourceKind::Image
            },
            sel,
        });
    }
    if out.is_empty() {
        return bad_value(fault, "a docTR request needs one or more files parts");
    }
    Ok(out)
}

/// The page sink: one OCROut a page, named by the page's file.
///
/// Upstream: `doctr.zig:140  pub const Encoder`.
pub struct Encoder {
    pub o: Options,
    pub geometry: Geometry,
    pub sources: Vec<Source>,
    pub pages: Vec<Value>,
}

impl Encoder {
    pub fn new(o: Options, geometry: Geometry, sources: Vec<Source>) -> Encoder {
        Encoder {
            o,
            geometry,
            sources,
            pages: Vec::new(),
        }
    }

    /// One OCROut: name, orientation 0, unknown language, `[height, width]`,
    /// no layout or tables, one item.
    ///
    /// Upstream: `doctr.zig:164  pub fn encodePage`.
    ///
    /// # Errors
    /// [`geometry::Unreadable`] for a non-finite derived coordinate.
    pub fn encode_page(
        &self,
        name: &str,
        page: &OcrPage,
    ) -> Result<Value, geometry::Unreadable> {
        let size = Size_ {
            w: page.width as f64,
            h: page.height as f64,
        };
        let mut built: Vec<Line> = Vec::new();
        for l in lines::from_blocks(page, self.geometry)? {
            let ws = lines::words(&l, page.width, page.height)?;
            // a line of only Unicode whitespace has no words and no box:
            // left out, as is a block of only such lines
            if !ws.is_empty() {
                built.push(Line {
                    quad: l.quad,
                    words: ws,
                    block: l.block,
                    own: true,
                });
            }
        }
        if !self.o.lines && !built.is_empty() {
            let mut all: Vec<lines::Word> = Vec::new();
            for l in &built {
                all.extend(l.words.iter().cloned());
            }
            built.truncate(1);
            built[0] = Line {
                quad: None,
                words: all,
                block: 0,
                own: false,
            };
        }
        let mut blocks: Vec<Value> = Vec::new();
        let mut start = 0usize;
        while start < built.len() {
            let mut end = start + 1;
            if self.o.blocks {
                while end < built.len() && built[end].block == built[start].block {
                    end += 1;
                }
            } else {
                end = built.len();
            }
            blocks.push(self.block(&built[start..end], size));
            start = end;
        }
        let item = json!({"blocks": blocks});
        let o = json!({
            "name": name,
            "orientation": angle(),
            "language": unknown(),
            "dimensions": [page.height, page.width],
            "layout": [],
            "tables": [],
            "items": [item],
        });
        Ok(o)
    }

    fn block(&self, ls: &[Line], size: Size_) -> Value {
        let mut bx = EMPTY_BOX;
        let mut out = Vec::with_capacity(ls.len());
        for l in ls {
            let (value, line_box) = self.line(l, size);
            bx = join(bx, line_box);
            out.push(value);
        }
        json!({
            "geometry": geom_json(self.o.straight, bx, None),
            "objectness_score": 1.0,
            "lines": out,
        })
    }

    /// A line and the box that encloses its words (the block's union takes
    /// it).
    fn line(&self, l: &Line, size: Size_) -> (Value, Box_) {
        let mut bx = EMPTY_BOX;
        let mut ws = Vec::with_capacity(l.words.len());
        for w in &l.words {
            let wb = box_of(w.quad, size);
            bx = join(bx, wb);
            ws.push(json!({
                "value": String::from_utf8_lossy(&w.text),
                "geometry": geom_json(self.o.straight, wb, w.quad.map(|q| relative(q, size))),
                "objectness_score": 1.0,
                "confidence": 1.0,
                "crop_orientation": {"value": 0, "confidence": null},
            }));
        }
        // polygon mode writes the line's own quad when it encloses its words;
        // else, and for a merged line, their union
        let own: Option<[[f64; 2]; 4]> = if l.own {
            l.quad.and_then(|q| {
                if encloses(q, &l.words) {
                    Some(relative(q, size))
                } else {
                    None
                }
            })
        } else {
            None
        };
        let value = json!({
            "geometry": geom_json(self.o.straight, bx, own),
            "objectness_score": 1.0,
            "words": ws,
        });
        (value, bx)
    }
}

/// `Size` in the float shape docTR divides by.
#[derive(Clone, Copy)]
struct Size_ {
    w: f64,
    h: f64,
}

/// `[xmin, ymin, xmax, ymax]` relative to the page.
type Box_ = [f64; 4];
const EMPTY_BOX: Box_ = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];

/// A page line, its words, its source block, and whether polygon mode writes
/// its own quad.
///
/// Upstream: `doctr.zig:233  const Line`.
struct Line {
    quad: Option<Quad>,
    words: Vec<lines::Word>,
    block: u32,
    own: bool,
}

/// The quad's points divided by the page size, not rounded (as the floats
/// in docTR's API README reply).
///
/// Upstream: `doctr.zig:241  fn relative`.
fn relative(q: Quad, size: Size_) -> [[f64; 2]; 4] {
    let mut out = [[0.0; 2]; 4];
    for (p, o) in q.iter().zip(out.iter_mut()) {
        o[0] = f64::from(p[0]) / size.w;
        o[1] = f64::from(p[1]) / size.h;
    }
    out
}

/// The quad's relative min/max box; the whole page for a reader without
/// geometry.
///
/// Upstream: `doctr.zig:248  fn boxOf`.
fn box_of(q: Option<Quad>, size: Size_) -> Box_ {
    let Some(q) = q else {
        return [0.0, 0.0, 1.0, 1.0];
    };
    let r = relative(q, size);
    let mut bx = EMPTY_BOX;
    for p in r {
        bx = join(bx, [p[0], p[1], p[0], p[1]]);
    }
    bx
}

/// Whether every corner of every word lies in the convex quad `q`, to 1e-3
/// px (validation widens tiny words past it).
///
/// Upstream: `doctr.zig:256  fn encloses`.
fn encloses(q: Quad, words: &[lines::Word]) -> bool {
    let mut area: f64 = 0.0;
    for i in 0..4 {
        area += cross(q[i], q[(i + 1) % 4], [0.0, 0.0]);
    }
    let sign: f64 = if area < 0.0 { -1.0 } else { 1.0 };
    for w in words {
        let Some(wq) = w.quad else {
            return false;
        };
        for p in wq {
            for i in 0..4 {
                let from = q[i];
                let to = q[(i + 1) % 4];
                let len = (f64::from(to[0]) - f64::from(from[0]))
                    .hypot(f64::from(to[1]) - f64::from(from[1]));
                if sign * cross(from, to, p) < -1e-3 * len {
                    return false;
                }
            }
        }
    }
    true
}

/// The cross product of `to - from` and `p - from`: its sign says which
/// side of the edge `p` is on.
///
/// Upstream: `doctr.zig:270  fn cross`.
fn cross(from: [f32; 2], to: [f32; 2], p: [f32; 2]) -> f64 {
    let ax = f64::from(to[0]) - f64::from(from[0]);
    let ay = f64::from(to[1]) - f64::from(from[1]);
    ax * (f64::from(p[1]) - f64::from(from[1])) - ay * (f64::from(p[0]) - f64::from(from[0]))
}

fn join(x: Box_, y: Box_) -> Box_ {
    [
        x[0].min(y[0]),
        x[1].min(y[1]),
        x[2].max(y[2]),
        x[3].max(y[3]),
    ]
}

/// Box mode: the 4 box floats; polygon mode: `quad`'s 8, or the box's
/// corners TL, TR, BR, BL.
///
/// Upstream: `doctr.zig:281  fn geometry`.
fn geom_json(straight: bool, bx: Box_, quad: Option<[[f64; 2]; 4]>) -> Value {
    if straight {
        return floats(&bx);
    }
    let q = quad.unwrap_or([
        [bx[0], bx[1]],
        [bx[2], bx[1]],
        [bx[2], bx[3]],
        [bx[0], bx[3]],
    ]);
    let flat = [
        q[0][0], q[0][1], q[1][0], q[1][1], q[2][0], q[2][1], q[3][0], q[3][1],
    ];
    floats(&flat)
}

fn floats(xs: &[f64]) -> Value {
    Value::Array(xs.iter().map(|&x| json!(x)).collect())
}

/// `{"value": 0, "confidence": null}`: the page as sent, no orientation
/// estimated.
///
/// Upstream: `doctr.zig:294  fn angle`.
fn angle() -> Value {
    let mut o = Map::new();
    o.insert("value".into(), json!(0));
    o.insert("confidence".into(), Value::Null);
    Value::Object(o)
}

/// Upstream: `doctr.zig:301  fn unknown`.
fn unknown() -> Value {
    let mut o = Map::new();
    o.insert("value".into(), Value::Null);
    o.insert("confidence".into(), Value::Null);
    Value::Object(o)
}

impl super::run::PageSink for Encoder {
    fn page(
        &mut self,
        source: u32,
        page: &OcrPage,
        _rgb: &tensorfold_core::picture::Rgb,
        _enc: &mut super::budget::Encodes,
        fault: &mut Fault,
    ) -> Result<(), StepError> {
        let name = self
            .sources
            .get(source as usize)
            .map(|s| s.name.clone())
            .unwrap_or_default();
        match self.encode_page(&name, page) {
            Ok(out) => {
                self.pages.push(out);
                Ok(())
            }
            Err(_) => fault.fail(
                Class::Unreadable,
                format!("page {}: the model's output has a box that is not finite", page.index),
            ),
        }
    }
}

/// The HTTP status of each fault class (docs/api.md OCR: Failures).
///
/// Upstream: `doctr.zig:310  pub fn status`.
pub fn status(class: Class) -> u16 {
    match class {
        Class::BadInput => 400,
        Class::Unreadable => 422,
        Class::Capacity => 503,
        Class::Internal => 500,
    }
}

/// `{"detail": message}`, FastAPI's error body (docTR's template is a
/// FastAPI server); capacity adds Retry-After.
///
/// Upstream: `doctr.zig:324  pub fn errorBody`.
pub fn error_body(message: &str) -> String {
    serde_json::to_string(&json!({"detail": message})).unwrap_or_else(|_| "{\"detail\": \"out of memory\"}".into())
}

fn trim<'a>(s: &'a [u8], set: &[u8]) -> &'a [u8] {
    let mut a = 0;
    while a < s.len() && set.contains(&s[a]) {
        a += 1;
    }
    let mut b = s.len();
    while b > a && set.contains(&s[b - 1]) {
        b -= 1;
    }
    &s[a..b]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::multipart;
    use serde_json::Value;
    use tensorfold_engine::ocr::{Kind, OcrBlock};

    fn options_of(path: &str, fault: &mut Fault) -> Result<Options, StepError> {
        options(path, fault)
    }

    #[test]
    fn options_read_query_booleans_ignore_model_choices_and_refuse_content_options_off_their_documented_defaults() {
        // upstream doctr_test.zig:21
        let mut fault = Fault::default();
        assert_eq!(
            options_of(
                "/ocr?det_arch=db_resnet50&reco_arch=crnn_vgg16_bn&det_bs=9&x=1",
                &mut fault
            )
            .unwrap(),
            Options::default()
        );
        assert_eq!(
            options_of(
                "/ocr?assume_straight_pages=OFF&resolve_blocks=Yes&resolve_lines=0",
                &mut fault
            )
            .unwrap(),
            Options {
                straight: false,
                blocks: true,
                lines: false
            }
        );
        let ok = "/ocr?detect_orientation=true&detect_language=1&detect_tables=false&straighten_pages=no&paragraph_break=0.035";
        assert_eq!(options_of(ok, &mut fault).unwrap(), Options::default());
        let cases = [
            ("/ocr?detect_tables=true", "detect_tables=true is not supported"),
            ("/ocr?detect_layout=1", "detect_layout=true is not supported"),
            ("/ocr?straighten_pages=on", "straighten_pages=true is not supported"),
            ("/ocr?paragraph_break=0.01", "paragraph_break=0.01 is not supported"),
            ("/ocr?paragraph_break=0.0035", "paragraph_break=0.0035 is not supported"),
            ("/ocr?paragraph_break=x", "paragraph_break must be a number"),
            ("/ocr?bin_thresh=0.3", "bin_thresh is not supported: TensorFold has no text detector to apply it to; leave it out"),
            ("/ocr?box_thresh=0.1", "box_thresh is not supported: TensorFold has no text detector to apply it to; leave it out"),
            ("/ocr?resolve_blocks=maybe", "resolve_blocks must be a boolean"),
            ("/ocr?detect_language=2", "detect_language must be a boolean"),
            ("/ocr?resolve_lines=%zz", "the resolve_lines query parameter is malformed"),
            ("/ocr?resolve_lines=true&resolve_lines=false", "the resolve_lines query parameter is repeated; send it once"),
        ];
        for (path, says) in cases {
            assert!(matches!(
                options_of(path, &mut fault),
                Err(StepError::Faulted(_))
            ));
            assert_eq!(fault.class, Class::BadInput);
            assert!(fault.message.contains(says), "{path}: {}", fault.message);
        }
    }

    fn part<'a>(
        name: &'a [u8],
        filename: Option<&'a [u8]>,
        content_type: Option<&'a [u8]>,
    ) -> multipart::Part<'a> {
        multipart::Part {
            name: std::borrow::Cow::Borrowed(name),
            filename: filename.map(std::borrow::Cow::Borrowed),
            content_type,
            media: None,
            body: b"bytes",
        }
    }

    #[test]
    fn files_keep_part_order_and_their_names_other_part_types_are_refused_as_doc_tr_words_them() {
        // upstream doctr_test.zig:51
        let mut fault = Fault::default();
        let parts = [
            part(b"files", Some(b"b.png"), Some(b"image/png")),
            part(b"other", Some(b"x"), Some(b"text/plain")),
            part(b"files", Some(b"a.pdf"), Some(b"application/pdf")),
            part(b"files", None, Some(b"image/jpeg")),
        ];
        let got = files(&parts, true, &mut fault).unwrap();
        assert_eq!(got.len(), 3);
        assert_eq!(got[0].name, "b.png");
        assert_eq!(got[0].kind, SourceKind::Image);
        assert_eq!(got[0].sel, crate::pdf::Selection::AllWithin(1));
        assert_eq!(got[1].name, "a.pdf");
        assert_eq!(got[1].kind, SourceKind::Pdf);
        assert_eq!(got[1].sel, crate::pdf::Selection::AllWithin(u32::MAX));
        assert_eq!(got[2].name, "");
        let cases: [(Vec<multipart::Part>, &str); 5] = [
            (vec![part(b"files", Some(b"x.txt"), Some(b"text/plain"))], "files part \"x.txt\" has type text/plain; send image/jpeg, image/png or application/pdf"),
            (vec![part(b"files", Some(b"y.png"), None)], "files part \"y.png\" has no Content-Type; send image/jpeg, image/png or application/pdf"),
            (vec![part(b"files", Some(b"z.png"), Some(b"image/png; charset=binary"))], "files part \"z.png\" has type image/png; charset=binary; send image/jpeg, image/png or application/pdf"),
            (vec![part(b"files", Some(b"w.webp"), Some(b"image/webp"))], "files part \"w.webp\" has type image/webp; send image/jpeg, image/png or application/pdf"),
            (vec![part(b"file", Some(b"v.png"), Some(b"image/png"))], "a docTR request needs one or more files parts"),
        ];
        for (parts, says) in cases {
            assert!(matches!(
                files(&parts, true, &mut fault),
                Err(StepError::Faulted(_))
            ));
            assert_eq!(fault.message, says);
        }
        assert!(matches!(
            files(&[part(b"files", Some(b"a.pdf"), Some(b"application/pdf"))], false, &mut fault),
            Err(StepError::Faulted(_))
        ));
        assert!(fault.message.contains("--vision-pdf"));
    }

    fn rect(x0: f32, y0: f32, x1: f32, y1: f32) -> Quad {
        [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    }

    fn page(w: u32, h: u32, blocks: Vec<OcrBlock>) -> OcrPage {
        OcrPage {
            index: 0,
            width: w,
            height: h,
            dpi: 72,
            blocks,
            doc_pages: 1,
        }
    }

    fn encode(o: Options, geo: Geometry, p: &OcrPage) -> Value {
        let e = Encoder::new(o, geo, Vec::new());
        e.encode_page("page.png", p).unwrap()
    }

    fn expect_floats(want: &[f64], got: &Value) {
        let arr = got.as_array().unwrap();
        assert_eq!(want.len(), arr.len());
        for (w, g) in want.iter().zip(arr.iter()) {
            assert_eq!(*w, g.as_f64().unwrap());
        }
    }

    fn blocks_of(v: &Value) -> &Vec<Value> {
        v["items"][0]["blocks"].as_array().unwrap()
    }

    fn two_blocks() -> Vec<OcrBlock> {
        vec![
            OcrBlock {
                content: b"Hello world".to_vec(),
                quad: Some(rect(10.0, 10.0, 60.0, 20.0)),
                kind: Kind::Text,
            },
            OcrBlock {
                content: Vec::new(),
                quad: Some(rect(0.0, 0.0, 5.0, 5.0)),
                kind: Kind::Picture,
            },
            OcrBlock {
                content: b"one\ntwo".to_vec(),
                quad: Some(rect(10.0, 30.0, 90.0, 40.0)),
                kind: Kind::Text,
            },
        ]
    }

    #[test]
    fn one_block_a_page_by_default_source_blocks_with_resolve_blocks_one_line_with_resolve_lines_false() {
        // upstream doctr_test.zig:92
        let p = page(100, 50, two_blocks());
        let v = encode(Options::default(), Geometry::Block, &p);
        assert_eq!(v["name"], "page.png");
        // docTR's API README reply: orientation {"value": 0, "confidence": null},
        // language both null
        assert_eq!(v["orientation"]["value"].as_i64(), Some(0));
        assert!(v["orientation"]["confidence"].is_null());
        assert!(v["language"]["value"].is_null() && v["language"]["confidence"].is_null());
        assert_eq!(v["dimensions"][0].as_u64(), Some(50));
        assert_eq!(v["dimensions"][1].as_u64(), Some(100));
        assert_eq!(v["layout"].as_array().unwrap().len(), 0);
        assert_eq!(v["tables"].as_array().unwrap().len(), 0);
        let one = blocks_of(&v);
        assert_eq!(one.len(), 1);
        expect_floats(&[0.1, 0.2, 0.9, 0.8], &one[0]["geometry"]);
        assert_eq!(one[0]["objectness_score"].as_f64(), Some(1.0));
        let ls = one[0]["lines"].as_array().unwrap();
        assert_eq!(ls.len(), 3);
        expect_floats(&[0.1, 0.2, 0.6, 0.4], &ls[0]["geometry"]);
        expect_floats(&[0.1, 0.7, 0.9, 0.8], &ls[2]["geometry"]);
        let word = &ls[0]["words"][0];
        assert_eq!(word["value"], "Hello");
        expect_floats(&[0.1, 0.2, 0.35, 0.4], &word["geometry"]);
        assert_eq!(word["confidence"].as_f64(), Some(1.0));
        assert_eq!(word["objectness_score"].as_f64(), Some(1.0));
        assert_eq!(word["crop_orientation"]["value"].as_i64(), Some(0));
        assert!(word["crop_orientation"]["confidence"].is_null());
        let grouped = encode(Options { blocks: true, ..Default::default() }, Geometry::Block, &p);
        let grouped = blocks_of(&grouped);
        assert_eq!(grouped.len(), 2);
        assert_eq!(grouped[0]["lines"].as_array().unwrap().len(), 1);
        assert_eq!(grouped[1]["lines"].as_array().unwrap().len(), 2);
        expect_floats(&[0.1, 0.6, 0.9, 0.8], &grouped[1]["geometry"]);
        for o in [
            Options { lines: false, ..Default::default() },
            Options { lines: false, blocks: true, ..Default::default() },
        ] {
            let merged = encode(o, Geometry::Block, &p);
            let merged = blocks_of(&merged);
            assert_eq!(merged.len(), 1);
            let line = merged[0]["lines"].as_array().unwrap();
            assert_eq!(line.len(), 1);
            let ws = line[0]["words"].as_array().unwrap();
            assert_eq!(ws.len(), 4);
            for (w, s) in ws.iter().zip(["Hello", "world", "one", "two"]) {
                assert_eq!(w["value"], s);
            }
            expect_floats(&[0.1, 0.2, 0.9, 0.8], &line[0]["geometry"]);
        }
    }

    #[test]
    fn polygon_geometry_is_8_relative_floats_in_reading_order_never_rounded() {
        // upstream doctr_test.zig:131
        let turned: Quad = [[60.0, 20.0], [10.0, 20.0], [10.0, 10.0], [60.0, 10.0]];
        let p = page(100, 50, vec![OcrBlock {
            content: b"ab cd".to_vec(),
            quad: Some(turned),
            kind: Kind::Text,
        }]);
        let v = encode(Options { straight: false, ..Default::default() }, Geometry::Block, &p);
        let block = &blocks_of(&v)[0];
        expect_floats(&[0.1, 0.2, 0.6, 0.2, 0.6, 0.4, 0.1, 0.4], &block["geometry"]);
        let line = &block["lines"][0];
        expect_floats(&[0.6, 0.4, 0.1, 0.4, 0.1, 0.2, 0.6, 0.2], &line["geometry"]);
        expect_floats(
            &[0.6, 0.4, 0.35, 0.4, 0.35, 0.2, 0.6, 0.2],
            &line["words"][0]["geometry"],
        );
        // a merged line has no quad of its own: its union's corners
        let merged = encode(
            Options { straight: false, lines: false, ..Default::default() },
            Geometry::Block,
            &p,
        );
        let merged = &blocks_of(&merged)[0]["lines"][0];
        expect_floats(&[0.1, 0.2, 0.6, 0.2, 0.6, 0.4, 0.1, 0.4], &merged["geometry"]);
        let third = page(30, 10, vec![OcrBlock {
            content: b"x".to_vec(),
            quad: Some(rect(10.0, 0.0, 20.0, 10.0)),
            kind: Kind::Text,
        }]);
        let v = encode(Options::default(), Geometry::Block, &third);
        let g = &blocks_of(&v)[0]["geometry"];
        expect_floats(&[10.0 / 30.0, 0.0, 20.0 / 30.0, 1.0], g);
        let text = serde_json::to_string(g).unwrap();
        assert!(text.contains("0.3333333333333333"));
    }

    #[test]
    fn an_empty_page_has_no_blocks_and_a_reader_without_geometry_gives_whole_page_boxes() {
        // upstream doctr_test.zig:150
        let empty = page(100, 50, vec![OcrBlock {
            content: Vec::new(),
            quad: Some(rect(0.0, 0.0, 5.0, 5.0)),
            kind: Kind::Picture,
        }]);
        for o in [
            Options::default(),
            Options { lines: false, ..Default::default() },
            Options { blocks: true, ..Default::default() },
        ] {
            let v = encode(o, Geometry::Block, &empty);
            assert_eq!(blocks_of(&v).len(), 0);
        }
        let whole = page(100, 50, vec![OcrBlock {
            content: b"# Title\n\nbody text".to_vec(),
            quad: None,
            kind: Kind::Page,
        }]);
        let v = encode(Options::default(), Geometry::None, &whole);
        let b = &blocks_of(&v)[0];
        expect_floats(&[0.0, 0.0, 1.0, 1.0], &b["geometry"]);
        let ls = b["lines"].as_array().unwrap();
        assert_eq!(ls.len(), 2);
        expect_floats(
            &[0.0, 0.0, 1.0, 1.0],
            &ls[1]["words"].as_array().unwrap()[1]["geometry"],
        );
        let poly = encode(Options { straight: false, ..Default::default() }, Geometry::None, &whole);
        let poly = &blocks_of(&poly)[0];
        expect_floats(
            &[0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0],
            &poly["lines"][0]["geometry"],
        );
    }

    fn no_infinity(v: &Value) {
        let text = serde_json::to_string(v).unwrap();
        assert!(!text.contains("inf") && !text.contains("Inf"));
    }

    #[test]
    fn lines_of_only_unicode_whitespace_are_left_out_and_so_are_blocks_left_without_lines() {
        // upstream doctr_test.zig:176
        let blank = page(100, 50, vec![
            OcrBlock {
                content: "\u{00A0}".into(),
                quad: Some(rect(10.0, 10.0, 60.0, 20.0)),
                kind: Kind::Text,
            },
            OcrBlock {
                content: "\u{3000}".into(),
                quad: Some(rect(10.0, 30.0, 60.0, 40.0)),
                kind: Kind::Text,
            },
        ]);
        for o in [
            Options::default(),
            Options { straight: false, ..Default::default() },
            Options { lines: false, ..Default::default() },
            Options { straight: false, lines: false, ..Default::default() },
            Options { blocks: true, ..Default::default() },
        ] {
            let v = encode(o, Geometry::Block, &blank);
            assert_eq!(blocks_of(&v).len(), 0);
            no_infinity(&v);
        }
        let mixed = page(100, 50, vec![
            OcrBlock {
                content: b"Hello".to_vec(),
                quad: Some(rect(10.0, 10.0, 60.0, 20.0)),
                kind: Kind::Text,
            },
            OcrBlock {
                content: "\u{3000}".into(),
                quad: Some(rect(10.0, 20.0, 60.0, 30.0)),
                kind: Kind::Text,
            },
            OcrBlock {
                content: b"world".to_vec(),
                quad: Some(rect(10.0, 30.0, 60.0, 40.0)),
                kind: Kind::Text,
            },
        ]);
        for straight in [true, false] {
            let one = encode(Options { straight, ..Default::default() }, Geometry::Block, &mixed);
            no_infinity(&one);
            let ls = blocks_of(&one)[0]["lines"].as_array().unwrap();
            assert_eq!(ls.len(), 2);
            assert_eq!(ls[1]["words"][0]["value"], "world");
            if straight {
                expect_floats(&[0.1, 0.2, 0.6, 0.8], &blocks_of(&one)[0]["geometry"]);
            }
            let grouped = encode(
                Options { straight, blocks: true, ..Default::default() },
                Geometry::Block,
                &mixed,
            );
            no_infinity(&grouped);
            assert_eq!(blocks_of(&grouped).len(), 2);
            let merged = encode(
                Options { straight, lines: false, ..Default::default() },
                Geometry::Block,
                &mixed,
            );
            no_infinity(&merged);
            assert_eq!(
                blocks_of(&merged)[0]["lines"][0]["words"]
                    .as_array()
                    .unwrap()
                    .len(),
                2
            );
        }
    }

    #[test]
    fn a_line_polygon_encloses_its_words_or_the_words_union_is_written_instead() {
        // upstream doctr_test.zig:215
        let thin = page(100, 50, vec![OcrBlock {
            content: b"a b".to_vec(),
            quad: Some(rect(10.0, 10.0, 10.5, 12.0)),
            kind: Kind::Text,
        }]);
        let v = encode(Options { straight: false, ..Default::default() }, Geometry::Block, &thin);
        let line = &blocks_of(&v)[0]["lines"][0];
        let g = line["geometry"].as_array().unwrap();
        let mut lo = [f64::INFINITY, f64::INFINITY];
        let mut hi = [f64::NEG_INFINITY, f64::NEG_INFINITY];
        for w in line["words"].as_array().unwrap() {
            for (i, x) in w["geometry"].as_array().unwrap().iter().enumerate() {
                let x = x.as_f64().unwrap();
                lo[i % 2] = lo[i % 2].min(x);
                hi[i % 2] = hi[i % 2].max(x);
            }
        }
        assert!(hi[0] > 10.5 / 100.0);
        let want = [lo[0], lo[1], hi[0], lo[1], hi[0], hi[1], lo[0], hi[1]];
        for (w, x) in want.iter().zip(g.iter()) {
            assert_eq!(*w, x.as_f64().unwrap());
        }
        // a line whose words lie inside it keeps its own quad
        let wide = page(100, 50, vec![OcrBlock {
            content: b"a b".to_vec(),
            quad: Some(rect(10.0, 10.0, 60.0, 20.0)),
            kind: Kind::Text,
        }]);
        let v = encode(Options { straight: false, ..Default::default() }, Geometry::Block, &wide);
        expect_floats(
            &[0.1, 0.2, 0.6, 0.2, 0.6, 0.4, 0.1, 0.4],
            &blocks_of(&v)[0]["lines"][0]["geometry"],
        );
    }

    /// Port-added: the status and error body shapes docTR's FastAPI
    /// template expects (upstream sent them only over the HTTP wire).
    #[test]
    fn faults_map_to_statuses_and_detail_bodies() {
        assert_eq!(status(Class::BadInput), 400);
        assert_eq!(status(Class::Unreadable), 422);
        assert_eq!(status(Class::Capacity), 503);
        assert_eq!(status(Class::Internal), 500);
        let v: Value = serde_json::from_str(&error_body("why")).unwrap();
        assert_eq!(v["detail"], "why");
    }
}
