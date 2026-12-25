//! PaddleX OCR replies: each page's prunedResult and images, the result
//! around them, and the error envelope.
//!
//! Port of `zig/src/server/ocr/paddlex_reply.zig` (228 lines). The JPEG
//! visualisation seam (`jpeg_out.encodeRgb`) is not ported yet: with
//! `visualize` on, the encoder refuses with upstream's missing-library
//! words rather than emitting images.

use super::budget::Encodes;
use super::geometry;
use super::lines;
use super::types::{Class, Fault, OcrPage, StepError};
use serde_json::{json, Map, Value};
use tensorfold_core::picture::Rgb;
use tensorfold_engine::ocr::Geometry;

/// The request fields that shape the reply (docs/api.md OCR: PaddleX).
///
/// Upstream: `paddlex_reply.zig:20  pub const Options`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Options {
    /// `textRecScoreThresh`: `rec_*` keep lines with score >= thresh.
    pub thresh: f64,
    /// `returnWordBox`.
    pub word_box: bool,
    /// Anything but false: `ocrImage` and `inputImage`.
    pub visualize: bool,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            thresh: 0.0,
            word_box: false,
            visualize: true,
        }
    }
}

/// JPEG quality of `ocrImage` and `inputImage`.
///
/// Upstream: `paddlex_reply.zig:28  pub const jpeg_quality`.
pub const JPEG_QUALITY: u32 = 85;

/// The page sink: each page's ocrResults entry and size, in the request
/// arena.
///
/// Upstream: `paddlex_reply.zig:31  pub const Encoder`.
pub struct Encoder {
    pub o: Options,
    pub geometry: Geometry,
    pub results: Vec<Value>,
    pub sizes: Vec<[u32; 2]>,
    /// The PDF's own page count, past `sizes.len()` when the page budget cut
    /// it (docs/api.md OCR: PaddleX).
    pub doc_pages: u32,
}

impl Encoder {
    pub fn new(o: Options, geometry: Geometry) -> Encoder {
        Encoder {
            o,
            geometry,
            results: Vec::new(),
            sizes: Vec::new(),
            doc_pages: 0,
        }
    }

    /// Upstream: `paddlex_reply.zig:44  fn onPage`.
    pub fn on_page(
        &mut self,
        page: &OcrPage,
        rgb: &Rgb,
        enc: &mut Encodes,
        fault: &mut Fault,
    ) -> Result<(), StepError> {
        self.doc_pages = page.doc_pages;
        let w = page.width;
        let h = page.height;
        let ls = match lines::from_blocks(page, self.geometry) {
            Ok(v) => v,
            Err(_) => return unreadable(fault, page.index),
        };
        let polys: Vec<[[i32; 2]; 4]> = ls
            .iter()
            .map(|l| match l.quad {
                Some(q) => geometry::paddle_poly(q, w, h),
                None => whole(w, h),
            })
            .collect();
        let rec: Vec<usize> = ls
            .iter()
            .enumerate()
            .filter(|(_, l)| f64::from(l.score) >= self.o.thresh)
            .map(|(i, _)| i)
            .collect();
        let mut settings = Map::new();
        settings.insert("use_doc_preprocessor".into(), json!(false));
        settings.insert("use_textline_orientation".into(), json!(false));
        let mut pruned = Map::new();
        pruned.insert("model_settings".into(), Value::Object(settings));
        pruned.insert("dt_polys".into(), poly_list(&polys, None));
        pruned.insert("text_type".into(), json!("general"));
        if !ls.is_empty() {
            let angles: Vec<Value> = (0..ls.len()).map(|_| json!(-1)).collect();
            pruned.insert("textline_orientation_angles".into(), Value::Array(angles));
        }
        pruned.insert("text_rec_score_thresh".into(), json!(self.o.thresh));
        pruned.insert("return_word_box".into(), json!(self.o.word_box));
        let texts: Vec<Value> = rec.iter().map(|&i| json!(String::from_utf8_lossy(&ls[i].text))).collect();
        let scores: Vec<Value> = rec.iter().map(|&i| json!(ls[i].score)).collect();
        let boxes: Vec<Value> = rec.iter().map(|&i| box_json(polys[i])).collect();
        pruned.insert("rec_texts".into(), Value::Array(texts));
        pruned.insert("rec_scores".into(), Value::Array(scores));
        pruned.insert("rec_polys".into(), poly_list(&polys, Some(&rec)));
        pruned.insert("rec_boxes".into(), Value::Array(boxes));
        if self.o.word_box {
            let (words, word_boxes) = words_json(&ls, &rec, page, fault)?;
            // PaddleX writes the boxes first
            pruned.insert("text_word_boxes".into(), Value::Array(word_boxes));
            pruned.insert("text_word".into(), Value::Array(words));
        }
        let mut result = Map::new();
        result.insert("prunedResult".into(), Value::Object(pruned));
        if self.o.visualize {
            let _ = (rgb, enc);
            fault.fail(
                Class::Internal,
                "visualize needs libjpeg-turbo, which this server cannot load; send visualize: false",
            )?;
            unreachable!();
        }
        self.results.push(Value::Object(result));
        self.sizes.push([w, h]);
        Ok(())
    }

    /// The whole reply: `ocrResults` in page order and `dataInfo` for an
    /// image or a PDF.
    ///
    /// Upstream: `paddlex_reply.zig:137  pub fn reply`.
    pub fn reply(&self, log_id: &str, is_pdf: bool) -> String {
        let mut info = Map::new();
        if is_pdf {
            let pages: Vec<Value> = self.sizes.iter().map(|&s| size_json(s)).collect();
            info.insert(
                "numPages".into(),
                json!(self.doc_pages.max(self.sizes.len() as u32)),
            );
            info.insert("pages".into(), Value::Array(pages));
            info.insert("type".into(), json!("pdf"));
        } else {
            let s = self.sizes.first().copied().unwrap_or([0, 0]);
            info.insert("width".into(), json!(s[0]));
            info.insert("height".into(), json!(s[1]));
            info.insert("type".into(), json!("image"));
        }
        let mut result = Map::new();
        result.insert("ocrResults".into(), Value::Array(self.results.clone()));
        result.insert("dataInfo".into(), Value::Object(info));
        let mut o = Map::new();
        o.insert("logId".into(), json!(log_id));
        o.insert("errorCode".into(), json!(0));
        o.insert("errorMsg".into(), json!("Success"));
        o.insert("result".into(), Value::Object(result));
        serde_json::to_string(&Value::Object(o)).unwrap_or_default()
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

/// `text_word` and `text_word_boxes`: per kept line, its estimated words
/// and their integer xyxy boxes.
///
/// Upstream: `paddlex_reply.zig:89  fn words`.
fn words_json(
    ls: &[super::types::OcrLine],
    rec: &[usize],
    page: &OcrPage,
    fault: &mut Fault,
) -> Result<(Vec<Value>, Vec<Value>), StepError> {
    let mut texts = Vec::with_capacity(rec.len());
    let mut boxes = Vec::with_capacity(rec.len());
    for &i in rec {
        let ws = match lines::words(&ls[i], page.width, page.height) {
            Ok(v) => v,
            Err(_) => return unreadable(fault, page.index),
        };
        let wt: Vec<Value> = ws
            .iter()
            .map(|w| json!(String::from_utf8_lossy(&w.text)))
            .collect();
        let wb: Vec<Value> = ws
            .iter()
            .map(|word| {
                let p = match word.quad {
                    Some(q) => geometry::paddle_poly(q, page.width, page.height),
                    None => whole(page.width, page.height),
                };
                box_json(p)
            })
            .collect();
        texts.push(Value::Array(wt));
        boxes.push(Value::Array(wb));
    }
    Ok((texts, boxes))
}

fn unreadable<T>(fault: &mut Fault, index: u32) -> Result<T, StepError> {
    fault.fail(
        Class::Unreadable,
        format!("page {index}: the model's output has a box that is not finite"),
    )?;
    unreachable!("fault.fail returned Ok")
}

fn size_json(s: [u32; 2]) -> Value {
    let mut o = Map::new();
    o.insert("width".into(), json!(s[0]));
    o.insert("height".into(), json!(s[1]));
    Value::Object(o)
}

/// The whole page as a polygon: a line of a reader without geometry.
///
/// Upstream: `paddlex_reply.zig:181  fn whole`.
fn whole(w: u32, h: u32) -> [[i32; 2]; 4] {
    let x = w.min(i32::MAX as u32) as i32;
    let y = h.min(i32::MAX as u32) as i32;
    [[0, 0], [x, 0], [x, y], [0, y]]
}

/// `[[x, y] x 4]` per polygon: every one, or those at `only`.
///
/// Upstream: `paddlex_reply.zig:188  fn polyList`.
fn poly_list(polys: &[[[i32; 2]; 4]], only: Option<&[usize]>) -> Value {
    let n = only.map_or(polys.len(), |o| o.len());
    let mut out = Vec::with_capacity(n);
    for k in 0..n {
        let p = polys[only.map_or(k, |o| o[k])];
        let pts: Vec<Value> = p.iter().map(|c| json!([c[0], c[1]])).collect();
        out.push(Value::Array(pts));
    }
    Value::Array(out)
}

/// `[xmin, ymin, xmax, ymax]` of an integer polygon, as `rec_boxes` holds
/// it.
///
/// Upstream: `paddlex_reply.zig:202  fn box`.
fn box_json(p: [[i32; 2]; 4]) -> Value {
    let mut b = [p[0][0], p[0][1], p[0][0], p[0][1]];
    for c in &p[1..] {
        b[0] = b[0].min(c[0]);
        b[1] = b[1].min(c[1]);
        b[2] = b[2].max(c[0]);
        b[3] = b[3].max(c[1]);
    }
    json!(b)
}

/// The HTTP status and `errorCode` of each fault class: PaddleX answers 422
/// for every request and input failure.
///
/// Upstream: `paddlex_reply.zig:216  pub fn status`.
pub fn status(class: Class) -> u16 {
    match class {
        Class::BadInput | Class::Unreadable => 422,
        Class::Capacity => 503,
        Class::Internal => 500,
    }
}

/// `{"logId", "errorCode", "errorMsg"}`, `errorCode` equal to the HTTP
/// status.
///
/// Upstream: `paddlex_reply.zig:225  pub fn errorBody`.
pub fn error_body(log_id: &str, fault: &Fault) -> String {
    let mut o = Map::new();
    o.insert("logId".into(), json!(log_id));
    o.insert("errorCode".into(), json!(status(fault.class)));
    o.insert("errorMsg".into(), json!(fault.message));
    serde_json::to_string(&Value::Object(o)).unwrap_or_else(|_| {
        "{\"logId\": \"\", \"errorCode\": 500, \"errorMsg\": \"out of memory\"}".into()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ocr::budget;
    use crate::ocr::types::OcrPage;
    use tensorfold_engine::ocr::{Kind, OcrBlock, Quad};

    fn rect(x0: f32, y0: f32, x1: f32, y1: f32) -> Quad {
        [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    }

    fn feed(
        e: &mut Encoder,
        blocks: Vec<OcrBlock>,
        w: u32,
        h: u32,
        doc_pages: u32,
    ) -> Result<(), StepError> {
        let page = OcrPage {
            index: 0,
            width: w,
            height: h,
            dpi: 72,
            blocks,
            doc_pages,
        };
        let rgb = Rgb {
            width: w as usize,
            height: h as usize,
            pixels: vec![0u8; w as usize * h as usize * 3],
        };
        let mut enc = budget::Encodes::init(u64::from(w) * u64::from(h), 1);
        let mut fault = Fault::default();
        e.on_page(&page, &rgb, &mut enc, &mut fault)
    }

    #[test]
    fn pruned_result_keys_in_paddlexs_order_rec_filtered_by_the_threshold_boxes_from_the_polygons() {
        // upstream paddlex_test.zig:212
        let blocks = vec![
            OcrBlock {
                content: b"# Title".to_vec(),
                quad: Some([[10.4, 5.0], [90.6, 5.0], [90.6, 15.0], [10.4, 15.0]]),
                kind: Kind::Title,
            },
            OcrBlock {
                content: b"two words\nthird".to_vec(),
                quad: Some(rect(10.0, 20.0, 90.0, 40.0)),
                kind: Kind::Text,
            },
            OcrBlock {
                content: Vec::new(),
                quad: Some(rect(0.0, 0.0, 5.0, 5.0)),
                kind: Kind::Picture,
            },
        ];
        let mut e = Encoder::new(
            Options {
                word_box: true,
                visualize: false,
                ..Default::default()
            },
            Geometry::Block,
        );
        feed(&mut e, blocks.clone(), 100, 50, 1).unwrap();
        let pruned = e.results[0]["prunedResult"].as_object().unwrap();
        let order = [
            "model_settings",
            "dt_polys",
            "text_type",
            "textline_orientation_angles",
            "text_rec_score_thresh",
            "return_word_box",
            "rec_texts",
            "rec_scores",
            "rec_polys",
            "rec_boxes",
            "text_word_boxes",
            "text_word",
        ];
        assert_eq!(pruned.len(), order.len());
        for (k, w) in pruned.keys().zip(order.iter()) {
            assert_eq!(k, w);
        }
        assert!(e.results[0].get("ocrImage").is_none());
        assert!(e.results[0].get("inputImage").is_none());
        let texts = pruned["rec_texts"].as_array().unwrap();
        assert_eq!(texts.len(), 3);
        assert_eq!(texts[0], "Title");
        assert_eq!(texts[1], "two words");
        assert_eq!(pruned["rec_scores"][0].as_f64(), Some(1.0));
        let out = serde_json::to_string(&pruned["rec_polys"][0]).unwrap();
        assert_eq!(out, "[[10,5],[91,5],[91,15],[10,15]]");
        assert_eq!(
            serde_json::to_string(&pruned["rec_boxes"][0]).unwrap(),
            "[10,5,91,15]"
        );
        assert_eq!(
            serde_json::to_string(&Value::Array(pruned["text_word"].as_array().unwrap()[1..2].to_vec()))
                .unwrap(),
            "[[\"two\",\"words\"]]"
        );
        assert_eq!(pruned["text_word_boxes"][1].as_array().unwrap().len(), 2);
        // a threshold above every score empties rec_* but keeps every
        // detected line
        let mut high = Encoder::new(
            Options {
                thresh: 1.5,
                visualize: false,
                ..Default::default()
            },
            Geometry::Block,
        );
        feed(&mut high, blocks.clone(), 100, 50, 1).unwrap();
        let hp = high.results[0]["prunedResult"].as_object().unwrap();
        assert_eq!(hp["dt_polys"].as_array().unwrap().len(), 3);
        assert_eq!(hp["rec_polys"].as_array().unwrap().len(), 0);
        assert_eq!(hp["textline_orientation_angles"].as_array().unwrap().len(), 3);
        assert!(hp.get("text_word").is_none());
        assert!(hp.get("dt_scores").is_none());
        // a page with no lines has empty lists and no orientation angles
        let mut none = Encoder::new(
            Options {
                visualize: false,
                ..Default::default()
            },
            Geometry::Block,
        );
        feed(&mut none, blocks[2..].to_vec(), 100, 50, 1).unwrap();
        let np = none.results[0]["prunedResult"].as_object().unwrap();
        assert!(np.get("textline_orientation_angles").is_none());
        assert_eq!(np["rec_boxes"].as_array().unwrap().len(), 0);
        // two PDF pages: dataInfo counts them and gives each size
        feed(&mut none, blocks[2..].to_vec(), 30, 20, 1).unwrap();
        let pages: Value = serde_json::from_str(&none.reply("log", true)).unwrap();
        let info = &pages["result"]["dataInfo"];
        assert_eq!(info["numPages"].as_u64(), Some(2));
        assert_eq!(info["pages"][1]["height"].as_u64(), Some(20));
        assert_eq!(info["type"], "pdf");
        // a 5-page PDF cut to its first page: numPages is the document's
        // count, pages and ocrResults the one read
        let mut cut = Encoder::new(
            Options {
                visualize: false,
                ..Default::default()
            },
            Geometry::Block,
        );
        feed(&mut cut, blocks[2..].to_vec(), 30, 20, 5).unwrap();
        let cut_reply: Value = serde_json::from_str(&cut.reply("log", true)).unwrap();
        let info = &cut_reply["result"]["dataInfo"];
        assert_eq!(info["numPages"].as_u64(), Some(5));
        assert_eq!(info["pages"].as_array().unwrap().len(), 1);
        assert_eq!(
            cut_reply["result"]["ocrResults"].as_array().unwrap().len(),
            1
        );
    }

    /// Port-added: statuses and error envelope shapes (the upstream HTTP
    /// walk is skipped).
    #[test]
    fn faults_map_to_http_statuses_and_the_error_envelope() {
        for (class, http) in [
            (Class::BadInput, 422u16),
            (Class::Unreadable, 422),
            (Class::Capacity, 503),
            (Class::Internal, 500),
        ] {
            let fault = Fault {
                class,
                message: "m".into(),
                loc: Vec::new(),
                retry_after: None,
            };
            let v: Value = serde_json::from_str(&error_body("id", &fault)).unwrap();
            assert_eq!(v["logId"], "id");
            assert_eq!(v["errorCode"].as_u64(), Some(u64::from(http)));
            assert_eq!(v["errorMsg"], "m");
        }
    }

    /// Port-added: with visualize on and no libjpeg encoder ported, the
    /// page faults with upstream's missing-library words before any result
    /// is kept.
    #[test]
    fn visualize_without_libjpeg_faults_internally() {
        let page = OcrPage {
            index: 0,
            width: 2,
            height: 2,
            dpi: 72,
            blocks: Vec::new(),
            doc_pages: 1,
        };
        let rgb = Rgb {
            width: 2,
            height: 2,
            pixels: vec![0; 12],
        };
        let mut enc = budget::Encodes::init(4, 1);
        let mut fault = Fault::default();
        let mut e = Encoder::new(Options::default(), Geometry::Block);
        assert!(matches!(
            e.on_page(&page, &rgb, &mut enc, &mut fault),
            Err(StepError::Faulted(_))
        ));
        assert_eq!(fault.class, Class::Internal);
        assert!(fault.message.contains("libjpeg-turbo"));
        assert!(e.results.is_empty());
    }
}
