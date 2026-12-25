//! POST /v1/ocr in Mistral's OCR contract: fields and document, then the page
//! loop (docs/api.md OCR: Mistral).
//!
//! Port of `zig/src/server/ocr/mistral.zig` (217 lines): the page list,
//! field and document decode and refusals are ported; the HTTP `post`
//! handler waits for the OCR routes in the axum router.

use super::fetch;
use super::mistral_reply as reply;
use super::types::{Class, Fault, Source, SourceKind, StepError};
use crate::images;
use crate::json;
use serde_json::Value;
use tensorfold_engine::ocr::Geometry;

pub use super::mistral_reply::Options;

/// The most page entries a `pages` value may name before expansion (a range
/// counts its length).
///
/// Upstream: `mistral.zig:24  pub const max_page_entries`.
pub const MAX_PAGE_ENTRIES: u64 = 1024;

/// What decoding needs from the server: the reader's geometry, the PDF
/// switch, the URL fetcher and the page budget.
///
/// Upstream: `mistral.zig:27  pub const Facts` (`fetch` is a boolean seam
/// here: true stands for a configured network fetcher).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Facts {
    pub geometry: Geometry,
    pub pdf: bool,
    pub fetch: bool,
    pub pages_left: u32,
}

impl Facts {
    /// Upstream: `mistral.zig:34  pub fn of` (the server's fields passed
    /// directly).
    pub fn of(geometry: Geometry, pdf: bool, vision_urls: bool, pages_left: u32) -> Facts {
        Facts {
            geometry,
            pdf,
            fetch: vision_urls,
            pages_left,
        }
    }
}

/// A decoded request: the reply's options, its one document and the
/// document's decoded size.
///
/// Upstream: `mistral.zig:43  pub const Request`.
#[derive(Clone, Debug)]
pub struct Request {
    pub options: Options,
    pub source: Source,
    pub doc_size: usize,
}

/// Fills `fault` as bad input at `loc`, returning `StepError::Faulted`.
///
/// Upstream: `mistral.zig:70  fn bad`.
fn bad<T>(
    fault: &mut Fault,
    loc: &[&str],
    message: impl Into<String>,
) -> Result<T, StepError> {
    fault.class = Class::BadInput;
    fault.message = message.into();
    fault.loc = loc.iter().map(|s| (*s).to_string()).collect();
    fault.retry_after = None;
    Err(StepError::Faulted(super::types::Faulted))
}

/// The request's fields checked as docs/api.md OCR: Mistral states, and the
/// document's bytes; `null`: absent.
///
/// Upstream: `mistral.zig:75  pub fn decode`.
pub fn decode(body: Value, facts: Facts, fault: &mut Fault) -> Result<Request, StepError> {
    decode_with(body, facts, None, fault)
}

/// `decode` with the server's URL fetch seam (port-added, for the HTTP route).
pub fn decode_with(
    body: Value,
    facts: Facts,
    fetch: Option<crate::images::Fetch<'_>>,
    fault: &mut Fault,
) -> Result<Request, StepError> {
    if !body.is_object() {
        return bad(fault, &["body"], "the body must be a JSON object");
    }
    if let Some(m) = json::field(&body, "model") {
        if !m.is_string() {
            return bad(fault, &["body", "model"], "model must be a string or null");
        }
    }
    // annotations change content and are not supported: any non-null value
    // is refused, never ignored
    for name in [
        "bbox_annotation_format",
        "document_annotation_format",
        "document_annotation_prompt",
    ] {
        if json::field(&body, name).is_some() {
            return bad(fault, &["body", name], "annotations are not supported");
        }
    }
    let mut o = Options {
        header: flag(&body, fault, "extract_header")?.unwrap_or(false),
        footer: flag(&body, fault, "extract_footer")?.unwrap_or(false),
        blocks: flag(&body, fault, "include_blocks")?.unwrap_or(true),
        base64: flag(&body, fault, "include_image_base64")?.unwrap_or(false),
        image_limit: count(&body, fault, "image_limit")?,
        image_min_size: count(&body, fault, "image_min_size")?,
        ..Default::default()
    };
    if let Some(v) = json::field(&body, "table_format") {
        let s = v.as_str().unwrap_or("");
        o.tables = match s {
            "markdown" => Some(reply::TableFormat::Markdown),
            "html" => Some(reply::TableFormat::Html),
            _ => {
                return bad(
                    fault,
                    &["body", "table_format"],
                    "table_format must be \"markdown\", \"html\" or null",
                );
            }
        };
    }
    if let Some(v) = json::field(&body, "confidence_scores_granularity") {
        // accepted and left out of the reply: scores describe the content,
        // they are not content
        let ok = v
            .as_str()
            .is_some_and(|s| matches!(s, "word" | "page" | "block"));
        if !ok {
            return bad(
                fault,
                &["body", "confidence_scores_granularity"],
                "confidence_scores_granularity must be \"word\", \"page\", \"block\" or null",
            );
        }
    }
    if facts.geometry == Geometry::None && (o.header || o.footer) {
        let field = if o.header {
            "extract_header"
        } else {
            "extract_footer"
        };
        return bad(
            fault,
            &["body", field],
            "this model does not mark page headers or footers",
        );
    }
    let pages: Option<Vec<u32>> = match json::field(&body, "pages") {
        Some(v) => Some(page_list(v, facts.pages_left, fault)?),
        None => None,
    };
    let bytes = document(&body, facts, fetch, fault)?;
    let image = matches!(
        images::sniff(&bytes),
        images::Format::Png | images::Format::Jpeg | images::Format::Webp
    );
    // the image signature first: a PNG text chunk or a JPEG comment may hold
    // "%PDF-"
    let head = &bytes[..bytes.len().min(1024)];
    let is_pdf = !image && head.windows(5).any(|w| w == b"%PDF-");
    if is_pdf {
        if !facts.pdf {
            return bad(
                fault,
                &["body", "document"],
                crate::pdf::OFF_MESSAGE,
            );
        }
        let sel = if let Some(l) = pages {
            crate::pdf::Selection::List(l)
        } else {
            crate::pdf::Selection::AllWithin(u32::MAX)
        };
        let doc_size = bytes.len();
        return Ok(Request {
            options: o,
            source: Source {
                name: "document".into(),
                bytes,
                kind: SourceKind::Pdf,
                sel,
            },
            doc_size,
        });
    }
    if !image {
        return bad(
            fault,
            &["body", "document"],
            "the document is not a PDF, PNG, JPEG or WebP file",
        );
    }
    if let Some(l) = pages {
        if l.len() != 1 || l[0] != 0 {
            return bad(
                fault,
                &["body", "pages"],
                "an image has one page; pages may select only page 0",
            );
        }
    }
    let doc_size = bytes.len();
    Ok(Request {
        options: o,
        source: Source {
            name: "document".into(),
            bytes,
            kind: SourceKind::Image,
            sel: crate::pdf::Selection::AllWithin(1),
        },
        doc_size,
    })
}

fn flag(body: &Value, fault: &mut Fault, name: &str) -> Result<Option<bool>, StepError> {
    let Some(v) = json::field(body, name) else {
        return Ok(None);
    };
    match v.as_bool() {
        Some(b) => Ok(Some(b)),
        None => bad(fault, &["body", name], format!("{name} must be a boolean or null")),
    }
}

fn count(body: &Value, fault: &mut Fault, name: &str) -> Result<Option<u64>, StepError> {
    let Some(v) = json::field(body, name) else {
        return Ok(None);
    };
    if let Some(n) = v.as_u64() {
        return Ok(Some(n));
    }
    if let Some(n) = v.as_i64() {
        if n >= 0 {
            return Ok(Some(n as u64));
        }
    }
    bad(
        fault,
        &["body", name],
        format!("{name} must be a non-negative integer or null"),
    )
}

/// `pages` (indices, or a string of `n` and `a-b` ranges) as sorted distinct
/// indices, bounded before expanding.
///
/// Upstream: `mistral.zig:165  pub fn pageList`.
pub fn page_list(v: &Value, left: u32, fault: &mut Fault) -> Result<Vec<u32>, StepError> {
    const LOC: &[&str] = &["body", "pages"];
    let mut ranges: Vec<(u32, u32)> = Vec::new();
    let mut sum: u64 = 0;
    match v {
        Value::Array(items) => {
            for item in items {
                let n = (if item.is_number() && !item.is_f64() {
                    item.as_u64()
                        .or_else(|| item.as_i64().and_then(|i| u32::try_from(i).ok()).map(u64::from))
                        .and_then(|n| u32::try_from(n).ok())
                } else {
                    None
                })
                .ok_or_else(|| {
                    let mut f = Fault::default();
                    let _ = bad::<()>(
                        &mut f,
                        LOC,
                        "pages must hold page indices from 0 to 4294967295",
                    );
                    f
                });
                let n = match n {
                    Ok(n) => n,
                    Err(f) => {
                        *fault = f;
                        return Err(StepError::Faulted(super::types::Faulted));
                    }
                };
                sum += 1;
                if sum > MAX_PAGE_ENTRIES {
                    return bad(fault, LOC, "pages selects too many pages");
                }
                ranges.push((n, n));
            }
        }
        Value::String(s) => {
            if !trim(s.as_bytes(), b" \t").is_empty() {
                for raw in s.split(',') {
                    let part = trim(raw.as_bytes(), b" \t");
                    let dash = part.iter().position(|&b| b == b'-');
                    let lo = index(dash.map(|d| &part[..d]).unwrap_or(part), fault)?;
                    let hi = match dash {
                        Some(d) => index(&part[d + 1..], fault)?,
                        None => lo,
                    };
                    if lo > hi {
                        let part_s = String::from_utf8_lossy(part);
                        return bad(fault, LOC, format!("pages range {part_s} runs backwards"));
                    }
                    sum += u64::from(hi) - u64::from(lo) + 1;
                    if sum > MAX_PAGE_ENTRIES {
                        return bad(fault, LOC, "pages selects too many pages");
                    }
                    ranges.push((lo, hi));
                }
            }
        }
        _ => {
            return bad(
                fault,
                LOC,
                "pages must be a list of page indices or a string such as \"0,2-4\"",
            );
        }
    }
    if ranges.is_empty() {
        return bad(fault, LOC, "pages selects no pages");
    }
    let mut all: Vec<u32> = Vec::with_capacity(sum as usize);
    for (lo, hi) in ranges {
        let mut i = lo;
        loop {
            all.push(i);
            if i == hi {
                break;
            }
            i += 1;
        }
    }
    all.sort_unstable();
    all.dedup();
    if all.len() > left as usize {
        return bad(
            fault,
            LOC,
            format!(
                "pages selects {} pages; a request may read at most {left} (TENSORFOLD_MAX_PDF_PAGES)",
                all.len()
            ),
        );
    }
    Ok(all)
}

fn index(text: &[u8], fault: &mut Fault) -> Result<u32, StepError> {
    let t = trim(text, b" \t");
    let digits = !t.is_empty() && t.iter().all(u8::is_ascii_digit);
    if digits {
        if let Ok(s) = std::str::from_utf8(t) {
            if let Ok(n) = s.parse::<u32>() {
                return Ok(n);
            }
        }
    }
    let shown = String::from_utf8_lossy(t);
    bad(
        fault,
        &["body", "pages"],
        format!("pages: \"{shown}\" is not a page index from 0 to 4294967295"),
    )
}

/// The document's bytes: a data URL, or an https URL fetched when
/// --vision-urls is on.
///
/// Upstream: `mistral.zig:240  fn document`.
fn document(
    body: &Value,
    facts: Facts,
    fetch: Option<crate::images::Fetch<'_>>,
    fault: &mut Fault,
) -> Result<Vec<u8>, StepError> {
    let Some(doc) = json::field(body, "document") else {
        return bad(fault, &["body", "document"], "document is required");
    };
    let kind = json::str_field(doc, "type").ok_or_else(|| {
        let mut f = Fault::default();
        let _ = bad::<()>(
            &mut f,
            &["body", "document", "type"],
            "document.type must be \"document_url\", \"image_url\" or \"file\"",
        );
        f
    });
    let kind = match kind {
        Ok(k) => k,
        Err(f) => {
            *fault = f;
            return Err(StepError::Faulted(super::types::Faulted));
        }
    };
    let url: String = if kind == "document_url" {
        match json::str_field(doc, "document_url") {
            Some(u) => u.to_string(),
            None => {
                return bad(
                    fault,
                    &["body", "document", "document_url"],
                    "document_url must be a string",
                );
            }
        }
    } else if kind == "image_url" {
        let iu = json::get(doc, "image_url").unwrap_or(&Value::Null);
        // a string, or {url, detail} with detail ignored
        let found = if let Some(s) = iu.as_str() {
            Some(s)
        } else {
            json::str_field(iu, "url")
        };
        match found {
            Some(u) => u.to_string(),
            None => {
                return bad(
                    fault,
                    &["body", "document", "image_url"],
                    "image_url must be a string or an object with a url string",
                );
            }
        }
    } else if kind == "file" {
        return bad(
            fault,
            &["body", "document"],
            "file documents are not supported; send document_url with a data URL",
        );
    } else {
        return bad(
            fault,
            &["body", "document", "type"],
            "document.type must be \"document_url\", \"image_url\" or \"file\"",
        );
    };
    let loc = ["body", "document", kind];
    if url.len() >= 5 && url[..5].eq_ignore_ascii_case("data:") {
        return match images::data_bytes_of(&url, crate::ocr::HTTP_BODY_LIMIT, "document") {
            Ok(b) => Ok(b),
            Err(refused) => bad(fault, &loc, refused.message),
        };
    }
    let got = if facts.fetch {
        match fetch {
            Some(f) => {
                let getter = |u: &str| (f.get)(u, crate::images::MAX_IMAGE_BYTES, 0, &[]);
                fetch::https(Some(&getter), &url, facts.pdf)
            }
            None => fetch::https(None, &url, facts.pdf),
        }
    } else {
        fetch::https(None, &url, facts.pdf)
    };
    match got {
        fetch::Got::Bytes(b) => Ok(b),
        fetch::Got::Refused(m) => bad(fault, &loc, m),
    }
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
    use crate::ocr::test_support;
    use serde_json::Value;

    fn value(text: &str) -> Value {
        crate::json_parse::parse_text(text.as_bytes()).unwrap()
    }

    fn pages(text: &str, fault: &mut Fault) -> Result<Vec<u32>, StepError> {
        page_list(&value(text), 16, fault)
    }

    #[test]
    fn pages_bounds_hold_before_any_allocation_and_dedupe_within_the_page_budget() {
        // upstream mistral_test.zig:24
        let mut fault = Fault::default();
        assert!(matches!(pages("\"0-4294967295\"", &mut fault), Err(StepError::Faulted(_))));
        assert_eq!(fault.message, "pages selects too many pages");
        assert_eq!(fault.class, Class::BadInput);
        assert_eq!(fault.loc[1], "pages");
        assert!(matches!(pages("\"0-99999999999\"", &mut fault), Err(StepError::Faulted(_))));
        assert!(fault.message.contains("99999999999"));
        let mut hundred = String::from("[");
        for i in 0..100 {
            hundred.push_str(if i == 0 { "0" } else { ",0" });
        }
        hundred.push(']');
        let mut two_thousand = String::from("[");
        for i in 0..2000 {
            two_thousand.push_str(if i == 0 { "0" } else { ",0" });
        }
        two_thousand.push(']');
        assert_eq!(pages(&hundred, &mut fault).unwrap(), vec![0]);
        assert!(matches!(pages(&two_thousand, &mut fault), Err(StepError::Faulted(_))));
        assert_eq!(fault.message, "pages selects too many pages");
        let sixteen = pages("\"0-15,0-15\"", &mut fault).unwrap();
        assert_eq!(sixteen.len(), 16);
        assert_eq!(sixteen[15], 15);
        assert_eq!(pages("\" 7 , 2 - 4,0\"", &mut fault).unwrap(), vec![0, 2, 3, 4, 7]);
        assert_eq!(pages("[3, 1, 3]", &mut fault).unwrap(), vec![1, 3]);
        assert!(matches!(pages("\"0-16\"", &mut fault), Err(StepError::Faulted(_))));
        assert!(fault.message.contains("TENSORFOLD_MAX_PDF_PAGES"));
        for bad_text in [
            "\"4-2\"",
            "\"\"",
            "[]",
            "\"1,,2\"",
            "\"x\"",
            "[-1]",
            "[1.0]",
            "true",
            "\"-3\"",
        ] {
            assert!(
                matches!(pages(bad_text, &mut fault), Err(StepError::Faulted(_))),
                "{bad_text}"
            );
            assert_eq!(fault.class, Class::BadInput);
        }
    }

    const FACTS: Facts = Facts {
        geometry: Geometry::Block,
        pdf: false,
        fetch: false,
        pages_left: 16,
    };

    fn body(doc: &str, extra: &str) -> Value {
        value(&format!("{{\"model\": \"m\", \"document\": {doc}{extra}}}"))
    }

    fn image_doc() -> String {
        let png = test_support::png(4, 3);
        format!(
            "{{\"type\": \"image_url\", \"image_url\": \"data:image/png;base64,{}\"}}",
            crate::image_progress::base64_encode(&png)
        )
    }

    #[test]
    fn explicit_nulls_mean_absent_and_each_document_form_decodes() {
        // upstream mistral_test.zig:67
        let mut fault = Fault::default();
        let nulls = ", \"pages\": null, \"include_image_base64\": null, \"image_limit\": null, \"image_min_size\": null, \"table_format\": null, \"extract_header\": null, \"extract_footer\": null, \"include_blocks\": null, \"confidence_scores_granularity\": null, \"bbox_annotation_format\": null, \"document_annotation_format\": null, \"document_annotation_prompt\": null, \"id\": \"x\"";
        let doc = image_doc();
        let r = decode(body(&doc, nulls), FACTS, &mut fault).unwrap();
        assert_eq!(r.options, Options::with_defaults());
        assert_eq!(r.source.kind, SourceKind::Image);
        assert_eq!(r.source.bytes.len(), r.doc_size);
        // image_url as {url, detail}, document_url with an image data URL,
        // and pages [0] or "0" on an image
        let start = doc.find("data:").unwrap();
        let url = &doc[start..doc.len() - 2];
        let docs = [
            format!(
                "{{\"type\": \"image_url\", \"image_url\": {{\"url\": \"{url}\", \"detail\": \"high\"}}}}"
            ),
            format!(
                "{{\"type\": \"document_url\", \"document_url\": \"{url}\", \"document_name\": \"scan\"}}"
            ),
        ];
        for d in &docs {
            for extra in ["", ", \"pages\": [0]", ", \"pages\": \"0\""] {
                let got = decode(body(d, extra), FACTS, &mut fault).unwrap();
                assert_eq!(got.source.bytes, r.source.bytes);
            }
        }
        let set = decode(
            body(
                &doc,
                ", \"table_format\": \"html\", \"extract_header\": true, \"include_blocks\": false, \"image_limit\": 2, \"image_min_size\": 9, \"confidence_scores_granularity\": \"word\"",
            ),
            FACTS,
            &mut fault,
        )
        .unwrap();
        assert_eq!(
            set.options,
            Options {
                tables: Some(reply::TableFormat::Html),
                header: true,
                blocks: false,
                image_limit: Some(2),
                image_min_size: Some(9),
                ..Default::default()
            }
        );
    }

    #[test]
    fn content_changing_and_malformed_fields_are_refused_with_their_loc() {
        // upstream mistral_test.zig:96
        let mut fault = Fault::default();
        let doc = image_doc();
        let pdf_doc = "{\"type\": \"document_url\", \"document_url\": \"data:application/pdf;base64,JVBERi0xLjQK\"}";
        let cases: [(String, &str, &str, &str); 15] = [
            (doc.clone(), ", \"bbox_annotation_format\": {\"type\": \"json_schema\"}", "bbox_annotation_format", "annotations are not supported"),
            (doc.clone(), ", \"document_annotation_prompt\": \"x\"", "document_annotation_prompt", "annotations are not supported"),
            (doc.clone(), ", \"table_format\": \"csv\"", "table_format", "table_format must be"),
            (doc.clone(), ", \"include_image_base64\": \"yes\"", "include_image_base64", "must be a boolean"),
            (doc.clone(), ", \"image_limit\": -1", "image_limit", "non-negative integer"),
            (doc.clone(), ", \"confidence_scores_granularity\": \"line\"", "confidence_scores_granularity", "must be"),
            (doc.clone(), ", \"pages\": [1]", "pages", "only page 0"),
            (doc.clone(), ", \"model\": 3", "model", "model must be"),
            ("{\"type\": \"file\", \"file_id\": \"f\"}".into(), "", "document", "file documents are not supported; send document_url with a data URL"),
            ("{\"type\": \"document_url\", \"document_url\": \"https://example.com/a.pdf\"}".into(), "", "document", "--vision-urls"),
            ("{\"type\": \"image_url\", \"image_url\": \"http://example.com/a.png\"}".into(), "", "document", "public HTTPS URLs"),
            ("{\"type\": \"image_url\", \"image_url\": \"data:image/png;base64,!!\"}".into(), "", "document", "invalid document data URL encoding"),
            ("{\"type\": \"image_url\", \"image_url\": \"data:text/plain,hello\"}".into(), "", "document", "not a PDF, PNG, JPEG or WebP"),
            ("{\"type\": \"video_url\"}".into(), "", "document", "document.type must be"),
            (pdf_doc.into(), "", "document", "--vision-pdf"),
        ];
        for (d, extra, field, says) in &cases {
            assert!(matches!(decode(body(d, extra), FACTS, &mut fault), Err(StepError::Faulted(_))));
            assert_eq!(fault.class, Class::BadInput);
            assert_eq!(fault.loc[0], "body");
            assert_eq!(fault.loc[1], *field);
            assert!(fault.message.contains(says), "{field}: {}", fault.message);
        }
        // a reader without geometry marks no headers or footers
        let none = Facts {
            geometry: Geometry::None,
            ..FACTS
        };
        assert!(matches!(
            decode(body(&doc, ", \"extract_footer\": true"), none, &mut fault),
            Err(StepError::Faulted(_))
        ));
        assert_eq!(fault.message, "this model does not mark page headers or footers");
        decode(body(&doc, ", \"extract_footer\": false"), none, &mut fault).unwrap();
        assert!(matches!(decode(value("[1]"), FACTS, &mut fault), Err(StepError::Faulted(_))));
        assert!(matches!(
            decode(value("{\"model\": null}"), FACTS, &mut fault),
            Err(StepError::Faulted(_))
        ));
        assert_eq!(fault.message, "document is required");
    }

    #[test]
    fn a_png_whose_text_chunk_says_pdf_is_an_image_not_a_pdf() {
        // upstream mistral_test.zig:218
        let png = test_support::png_with_pdf_text(4, 3);
        let doc = format!(
            "{{\"type\": \"image_url\", \"image_url\": \"data:image/png;base64,{}\"}}",
            crate::image_progress::base64_encode(&png)
        );
        let mut fault = Fault::default();
        // with --vision-pdf off a PDF would be refused; the image is read
        let req = decode(body(&doc, ""), FACTS, &mut fault).unwrap();
        assert_eq!(req.source.kind, SourceKind::Image);
        assert_eq!(req.source.bytes.len(), png.len());
    }
}
