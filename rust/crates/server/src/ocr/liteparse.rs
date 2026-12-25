//! POST /ocr in LiteParse's HTTP OCR contract: a page image in, a text item
//! a line out (docs/api.md OCR: LiteParse).
//!
//! Port of `zig/src/server/ocr/liteparse.zig` (154 lines): the file decode,
//! result encoder, reply and error body are ported; the HTTP `post` handler
//! waits for the OCR routes in the axum router.

use super::geometry;
use super::lines;
use super::route;
use super::run;
use super::types::{Class, Fault, OcrPage, Source, SourceKind, StepError};
use crate::images;
use crate::multipart;
use serde_json::{json, Value};
use tensorfold_engine::ocr::Geometry;

/// The refusal for a reader without boxes: a whole-page box would place no
/// text on the page.
///
/// Upstream: `liteparse.zig:21  pub const no_boxes`.
pub const NO_BOXES: &str = "this model gives no text boxes; LiteParse needs them";
/// The refusal for a PDF: LiteParse's OCR API spec sends an image file in the
/// `file` field.
///
/// Upstream: `liteparse.zig:23  pub const no_pdf`.
pub const NO_PDF: &str =
    "LiteParse sends page images; send the page as a PNG, JPEG or WebP file, not a PDF";

/// The multipart parts of a body whose dialect the `format` query chose.
///
/// Upstream: `liteparse.zig:45  fn parseParts`.
pub fn parse_parts<'a>(
    content_type: Option<&str>,
    body: &'a [u8],
    fault: &mut Fault,
) -> Result<Vec<multipart::Part<'a>>, StepError> {
    let ct = content_type.unwrap_or("").as_bytes();
    let semi = ct.iter().position(|&b| b == b';').unwrap_or(ct.len());
    let media = trim(&ct[..semi], b" \t");
    if !media.eq_ignore_ascii_case(b"multipart/form-data") {
        return bad_value(fault, "LiteParse sends multipart/form-data with one file part");
    }
    let Some(bound) = multipart::boundary(ct) else {
        return bad_value(fault, "multipart/form-data needs a boundary parameter");
    };
    match multipart::parse(body, bound) {
        Ok(p) => Ok(p),
        Err(_) => bad_value(fault, "the multipart body is malformed"),
    }
}

fn bad_value<T>(fault: &mut Fault, message: impl Into<String>) -> Result<T, StepError> {
    fault.fail(Class::BadInput, message)?;
    unreachable!("fault.fail returned Ok")
}

/// The one `file` part as an image source; `language` and other parts are
/// ignored (no reader takes a hint).
///
/// Upstream: `liteparse.zig:61  pub fn decode`.
pub fn decode(
    parts: &[multipart::Part<'_>],
    fault: &mut Fault,
) -> Result<Source, StepError> {
    if route::mixed(parts) {
        bad_value(fault, route::MIXED_PARTS)?;
    }
    let mut file: Option<&multipart::Part<'_>> = None;
    for p in parts {
        if p.name.as_ref() == b"file" {
            if file.is_some() {
                return bad_value(fault, "a LiteParse request has exactly one file part");
            }
            file = Some(p);
        }
    }
    let Some(f) = file else {
        return bad_value(fault, "a LiteParse request has exactly one file part");
    };
    if f.body.is_empty() {
        return bad_value(fault, "the file part is empty");
    }
    // the image signature first: a PNG text chunk or a JPEG comment may hold
    // "%PDF-"
    match images::sniff(f.body) {
        images::Format::Png | images::Format::Jpeg | images::Format::Webp => {}
        _ => {
            let head = &f.body[..f.body.len().min(1024)];
            if head.windows(5).any(|w| w == b"%PDF-") {
                return bad_value(fault, NO_PDF);
            }
            return bad_value(fault, "the file is not a PNG, JPEG or WebP image");
        }
    }
    Ok(Source {
        name: String::from_utf8_lossy(f.filename.as_deref().unwrap_or(b"file")).into_owned(),
        bytes: f.body.to_vec(),
        kind: SourceKind::Image,
        sel: crate::pdf::Selection::AllWithin(1),
    })
}

/// The page sink: each line of the page as one LiteParse result.
///
/// Upstream: `liteparse.zig:90  pub const Encoder`.
pub struct Encoder {
    pub geometry: Geometry,
    pub results: Vec<Value>,
}

impl Encoder {
    pub fn new(geometry: Geometry) -> Encoder {
        Encoder {
            geometry,
            results: Vec::new(),
        }
    }

    /// One page's lines as results; faults unreadable when a block quad is
    /// not finite.
    ///
    /// Upstream: `liteparse.zig:99  fn onPage`.
    pub fn page(&mut self, page: &OcrPage, fault: &mut Fault) -> Result<(), StepError> {
        let got = match lines::from_blocks(page, self.geometry) {
            Ok(g) => g,
            Err(_) => {
                return fault.fail(
                    Class::Unreadable,
                    format!("page {}: the model's output has a box that is not finite", page.index),
                );
            }
        };
        for l in got {
            self.results.push(result(&l.text, l.quad, page.width, page.height));
        }
        Ok(())
    }

    /// `{"results": [...]}`, an empty list for a page without text.
    ///
    /// Upstream: `liteparse.zig:109  pub fn reply`.
    pub fn reply(&self) -> String {
        serde_json::to_string(&json!({"results": self.results})).unwrap_or_default()
    }
}

impl run::PageSink for Encoder {
    fn page(
        &mut self,
        _source: u32,
        page: &OcrPage,
        _rgb: &tensorfold_core::picture::Rgb,
        _enc: &mut super::budget::Encodes,
        fault: &mut Fault,
    ) -> Result<(), StepError> {
        Encoder::page(self, page, fault)
    }
}

/// One result: `text`, `bbox` (min/max) and `confidence` 1.0; the spec's
/// optional `polygon` is never sent.
///
/// Upstream: `liteparse.zig:122  pub fn result`.
pub fn result(text: &[u8], quad: Option<tensorfold_engine::ocr::Quad>, w: u32, h: u32) -> Value {
    // a line without a box is unreachable here (a .none reader is refused);
    // it would cover the page
    let q = quad.unwrap_or([
        [0.0, 0.0],
        [w as f32, 0.0],
        [w as f32, h as f32],
        [0.0, h as f32],
    ]);
    let b = geometry::min_max(q);
    let bbox: Vec<Value> = b.iter().map(|&x| number(x)).collect();
    json!({
        "text": String::from_utf8_lossy(text),
        "bbox": bbox,
        "confidence": 1.0,
    })
}

/// A coordinate as its shortest f32 decimal (33.333332, not
/// 33.33333206176758).
///
/// Upstream: `liteparse.zig:140  fn number`.
fn number(x: f32) -> Value {
    let text = format!("{x}");
    match text.parse::<f64>() {
        Ok(v) => json!(v),
        Err(_) => json!(x as f64),
    }
}

/// A fault's HTTP status: 400, 422, 503 or 500 (docs/api.md OCR: Failures;
/// the spec names 400 and 500).
///
/// Upstream: `liteparse.zig:147  pub fn status`.
pub fn status(class: Class) -> u16 {
    match class {
        Class::BadInput => 400,
        Class::Unreadable => 422,
        Class::Capacity => 503,
        Class::Internal => 500,
    }
}

/// `{"error": msg}` with the fault's status, the error format of LiteParse's
/// OCR API spec.
///
/// Upstream: `liteparse.zig:157  pub fn errorBody`.
pub fn error_body(message: &str) -> String {
    serde_json::to_string(&json!({"error": message})).unwrap_or_else(|_| "{\"error\": \"out of memory\"}".into())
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
    use tensorfold_engine::ocr::{Kind, OcrBlock, Quad};

    fn rect(x0: f32, y0: f32, x1: f32, y1: f32) -> Quad {
        [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    }

    #[test]
    fn a_result_has_text_a_float_min_max_bbox_and_confidence_1_0_and_never_a_polygon() {
        // upstream liteparse_test.zig:21
        let r = result(
            b"Total\t12",
            Some([[140.0, 45.0], [30.0, 45.0], [30.0, 15.0], [140.0, 15.0]]),
            200,
            100,
        );
        assert_eq!(r["text"], "Total\t12");
        let bbox = r["bbox"].as_array().unwrap();
        for (v, want) in bbox.iter().zip([30.0, 15.0, 140.0, 45.0]) {
            assert_eq!(v.as_f64().unwrap(), want);
        }
        assert_eq!(r["confidence"].as_f64(), Some(1.0));
        let text = serde_json::to_string(&r).unwrap();
        // a 180-degree quad and a tall band alike: bbox only, as the spec
        // allows (polygon is optional)
        assert_eq!(
            text,
            "{\"text\":\"Total\\t12\",\"bbox\":[30.0,15.0,140.0,45.0],\"confidence\":1.0}"
        );
        assert!(result(b"tall", Some(rect(10.0, 10.0, 20.0, 90.0)), 200, 100)
            .get("polygon")
            .is_none());
        // a coordinate is written as its shortest f32 decimal
        let third = result(b"y", Some(rect(0.0, 0.0, 100.0 / 3.0, 5.0)), 200, 100);
        assert_eq!(third["bbox"][2].as_f64(), Some(33.333332));
    }

    fn part<'a>(name: &'a [u8], body: &'a [u8]) -> multipart::Part<'a> {
        multipart::Part {
            name: std::borrow::Cow::Borrowed(name),
            filename: Some(std::borrow::Cow::Borrowed(b"image.png")),
            content_type: Some(b"image/png"),
            media: Some(std::borrow::Cow::Borrowed(b"image/png")),
            body,
        }
    }

    #[test]
    fn the_one_file_part_is_the_page_a_pdf_an_empty_or_unknown_file_and_two_files_are_refused() {
        // upstream liteparse_test.zig:47
        let mut fault = Fault::default();
        let png = crate::ocr::test_support::png(4, 3);
        let parts = vec![part(b"language", b"en"), part(b"file", &png), part(b"other", b"x")];
        let s = decode(&parts, &mut fault).unwrap();
        assert_eq!(s.kind, SourceKind::Image);
        assert_eq!(s.name, "image.png");
        assert_eq!(s.bytes.len(), png.len());
        let png_for_two = png.clone();
        let cases: [(Vec<multipart::Part>, &str); 5] = [
            (vec![part(b"file", b"%PDF-1.7\n...")], NO_PDF),
            (vec![part(b"file", b"")], "the file part is empty"),
            (vec![part(b"file", b"GIF89a....")], "the file is not a PNG, JPEG or WebP image"),
            (vec![part(b"file", &png), part(b"file", &png)], "a LiteParse request has exactly one file part"),
            (vec![part(b"files", &png_for_two)], "a LiteParse request has exactly one file part"),
        ];
        for (parts, says) in cases {
            assert!(matches!(decode(&parts, &mut fault), Err(StepError::Faulted(_))));
            assert_eq!(fault.class, Class::BadInput);
            assert_eq!(fault.message, says);
        }
    }

    #[test]
    fn a_page_without_text_gives_an_empty_results_list_and_faults_map_to_400_422_503_and_500() {
        // upstream liteparse_test.zig:76
        let mut enc = Encoder::new(Geometry::Block);
        let blocks = vec![OcrBlock {
            content: Vec::new(),
            quad: Some(rect(0.0, 0.0, 1.0, 1.0)),
            kind: Kind::Picture,
        }];
        let page = OcrPage {
            index: 0,
            width: 1,
            height: 1,
            dpi: 72,
            blocks,
            doc_pages: 1,
        };
        let mut fault = Fault::default();
        enc.page(&page, &mut fault).unwrap();
        assert_eq!(enc.reply(), "{\"results\":[]}");
        for (class, http) in [
            (Class::BadInput, 400),
            (Class::Unreadable, 422),
            (Class::Capacity, 503),
            (Class::Internal, 500),
        ] {
            assert_eq!(status(class), http);
        }
        let body: Value = serde_json::from_str(&error_body("no \"boxes\"")).unwrap();
        assert_eq!(body["error"], "no \"boxes\"");
    }

    #[test]
    fn a_png_whose_text_chunk_says_pdf_is_read_as_the_image_not_refused_as_a_pdf() {
        // upstream liteparse_test.zig:188
        let png = crate::ocr::test_support::png_with_pdf_text(200, 100);
        let mut fault = Fault::default();
        assert_eq!(decode(&[part(b"file", &png)], &mut fault).unwrap().kind, SourceKind::Image);
    }

    /// Port-added: `parse_parts` refuses a non-multipart or malformed body
    /// with LiteParse's own words.
    #[test]
    fn parse_parts_refuses_non_multipart_and_malformed_bodies() {
        let mut fault = Fault::default();
        assert!(matches!(
            parse_parts(Some("application/json"), b"{}", &mut fault),
            Err(StepError::Faulted(_))
        ));
        assert_eq!(fault.message, "LiteParse sends multipart/form-data with one file part");
        assert!(matches!(
            parse_parts(Some("multipart/form-data"), b"x", &mut fault),
            Err(StepError::Faulted(_))
        ));
        assert_eq!(fault.message, "multipart/form-data needs a boundary parameter");
        assert!(matches!(
            parse_parts(Some("multipart/form-data; boundary=X"), b"not multipart", &mut fault),
            Err(StepError::Faulted(_))
        ));
        assert_eq!(fault.message, "the multipart body is malformed");
    }
}
