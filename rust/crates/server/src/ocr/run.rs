//! The OCR page loop: sources to page images, one greedy generation a page,
//! parsed and validated blocks to a sink.
//!
//! Port of `zig/src/server/ocr/run.zig` (272 lines). The pure state machine
//! (`finished`, the gate, the user turn, image pixel sizing), the full page
//! loop (`run`/`run_salted`/`plan`/`one_page`) and the chat generation seam
//! (`Generator`, with `ChatGenerator` over `chat::prepare`/`generate_prepared`
//! and the server's vision expansion) are ported. PDF page rendering waits for
//! a PDFium worker (none in this crate); PDFs past the gate refuse with the
//! upstream phrasing "PDF page rendering is not ported yet".

use super::budget::{self, Encodes};
use super::geometry;
use super::size;
use super::types::{Class, Fault, Faulted, OcrPage, Source, StepError};
use serde_json::{json, Value};
use tensorfold_core::picture::{self, Rgb};
use tensorfold_engine::vision::Size;

/// What every OCR step returns: a fault (details in the request's `*Fault`),
/// a client that left, or no memory (Rust aborts on OOM, so the fault stays).
///
/// Upstream: `run.zig:26  pub const Step`.
pub type Step = StepError;

/// One generated page: the model's text and the tower frame it was parsed at.
///
/// Upstream: `run.zig:224  const Generated`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Generated {
    pub content: Vec<u8>,
    pub frame: Size,
}

/// The dialect's per-page encoder, called in page order.
///
/// Upstream: `run.zig:29  pub const PageSink`.
pub trait PageSink {
    /// Called once per page while its pixels live; `source` indexes `run`'s
    /// sources; encodes go into `enc`.
    fn page(
        &mut self,
        source: u32,
        page: &OcrPage,
        rgb: &Rgb,
        enc: &mut Encodes,
        fault: &mut Fault,
    ) -> Result<(), StepError>;
}

/// The gate's refusal for a model without a reader (docs/api.md OCR).
///
/// Upstream: `run.zig:38  pub const no_reader`.
pub const NO_READER: &str = "this model has no OCR reader; use POST /v1/chat/completions";
/// The gate's refusal for a server started without --vision.
///
/// Upstream: `run.zig:40  pub const no_vision`.
pub const NO_VISION: &str = "OCR needs image input; start the server with --vision";
/// The decoded-pixel limit of one page: GLM-OCR's processor input limit, the
/// larger of the two reader families'.
///
/// Upstream: `run.zig:42  pub const max_page_pixels`.
pub const MAX_PAGE_PIXELS: u64 = 32 << 20;

/// The gate's message when the engine has no OCR reader or the server reads
/// no images, else None.
///
/// Upstream: `run.zig:45  pub fn gateRefusal` (the server's `info.ocr` and
/// `info.vision` presence passed as booleans).
pub fn gate_refusal(has_ocr: bool, has_vision: bool) -> Option<&'static str> {
    if !has_ocr {
        return Some(NO_READER);
    }
    if !has_vision {
        return Some(NO_VISION);
    }
    None
}

/// Refuses as bad input unless the engine has an OCR reader and the server
/// reads images.
///
/// Upstream: `run.zig:52  pub fn gate`.
///
/// # Errors
/// [`StepError::Faulted`] with `fault` filled.
pub fn gate(
    has_ocr: bool,
    has_vision: bool,
    fault: &mut Fault,
) -> Result<(), StepError> {
    if let Some(m) = gate_refusal(has_ocr, has_vision) {
        return fault.fail(Class::BadInput, m);
    }
    Ok(())
}

/// Where a page's encoded image comes from: an image source's bytes, or a
/// measured PDF page rendered just before use.
///
/// Upstream: `run.zig:58  const Origin`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Origin<'a> {
    Image(&'a [u8]),
    Pdf {
        bytes: &'a [u8],
        width: u32,
        height: u32,
    },
}

/// One page to read: its source, its index in that source, where its image
/// comes from, its DPI and its pixel count.
///
/// Upstream: `run.zig:60  const Planned`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Planned<'a> {
    pub source: u32,
    pub index: u32,
    pub origin: Origin<'a>,
    pub dpi: u32,
    pub pixels: u64,
    pub doc_pages: u32,
}

/// An image's pixel count from its header, else from one decode within the
/// page limit.
///
/// Upstream: `run.zig:137  fn imagePixels`.
///
/// # Errors
/// [`StepError::Faulted`] with `fault` filled as bad input for undecodable
/// or oversized bytes.
pub fn image_pixels(bytes: &[u8], fault: &mut Fault) -> Result<u64, StepError> {
    // past the page limit the page's own decode refuses it, so no larger
    // count can fund another page's encodes
    if let Some(wh) = size::of(bytes) {
        return Ok((u64::from(wh[0]) * u64::from(wh[1])).min(MAX_PAGE_PIXELS));
    }
    match picture::decode_with_limits(
        bytes,
        tensorfold_core::picture::Limits {
            pixels: MAX_PAGE_PIXELS,
            ..Default::default()
        },
    ) {
        Ok(rgb) => Ok((rgb.width as u64 * rgb.height as u64).min(MAX_PAGE_PIXELS)),
        Err(e) => decode_fault(fault, e),
    }
}

/// Upstream: `run.zig:145  fn decodeFault`.
pub fn decode_fault(fault: &mut Fault, e: picture::Error) -> Result<u64, StepError> {
    match e {
        picture::Error::OutOfMemory => fault.fail(Class::Internal, "out of memory")?,
        other => fault.fail(Class::BadInput, picture::problem(other))?,
    }
    unreachable!()
}

/// Upstream: `run.zig:153  fn overBudget`.
pub fn over_budget(fault: &mut Fault, cap: u32) -> Result<(), StepError> {
    fault.fail(
        Class::BadInput,
        format!(
            "a request may read at most {cap} pages (TENSORFOLD_MAX_PDF_PAGES); this one selects more"
        ),
    )
}

/// `[{"role": "user", "content": [image part, text part]}]`, the text part
/// left out when `prompt` is empty.
///
/// Upstream: `run.zig:242  fn userTurn`.
pub fn user_turn(url: &str, prompt: &str) -> Value {
    let mut parts = vec![json!({
        "type": "image_url",
        "image_url": {"url": url},
    })];
    if !prompt.is_empty() {
        parts.push(json!({"type": "text", "text": prompt}));
    }
    json!([{"role": "user", "content": parts}])
}

/// Only a reply that stopped on its end token is a finished page; every
/// other finish fails the request.
///
/// Upstream: `run.zig:262  pub fn finished`.
///
/// # Errors
/// [`StepError::Faulted`] with `fault` filled, or [`StepError::Cancelled`].
pub fn finished(
    fault: &mut Fault,
    reason: &str,
    index: u32,
    gone: impl Fn() -> bool,
) -> Result<(), StepError> {
    if reason == "stop" {
        return Ok(());
    }
    if reason == "length" {
        return fault.fail(
            Class::Unreadable,
            format!("page {index}: the model's output was cut at the context limit"),
        );
    }
    if reason == crate::loop_stop::FINISH_REASON {
        return fault.fail(
            Class::Unreadable,
            format!("page {index}: the model's output repeated without end"),
        );
    }
    if reason == "cancelled" {
        if gone() {
            return Err(StepError::Cancelled);
        }
        fault.class = Class::Capacity;
        fault.message = "the engine stopped the page; retry".to_string();
        fault.loc.clear();
        fault.retry_after = Some(1);
        return Err(StepError::Faulted(Faulted));
    }
    fault.fail(
        Class::Internal,
        format!("page {index}: the engine ended the page with finish reason {reason}"),
    )
}

/// Port-added: how many pages of `sources` fit the request's page budget,
/// counting each image as one and refusing PDFs when `vision_pdf` is off.
///
/// Upstream: `run.zig:87`'s `plan` (the PDF renderer itself is a port gap).
pub fn plan_images<'a>(
    sources: &'a [Source],
    vision_pdf: bool,
    fault: &mut Fault,
) -> Result<Vec<Planned<'a>>, StepError> {
    let mut left = budget::Pages::init();
    let cap = left.left;
    let mut out = Vec::new();
    for (k, s) in sources.iter().enumerate() {
        match s.kind {
            super::types::SourceKind::Image => {
                if !left.take(1) {
                    over_budget(fault, cap)?;
                }
                let px = image_pixels(&s.bytes, fault)?;
                out.push(Planned {
                    source: k as u32,
                    index: 0,
                    origin: Origin::Image(&s.bytes),
                    dpi: 72,
                    pixels: px,
                    doc_pages: 1,
                });
            }
            super::types::SourceKind::Pdf => {
                if !vision_pdf {
                    fault.fail(Class::BadInput, crate::pdf::OFF_MESSAGE)?;
                }
                fault.fail(Class::Internal, "PDF page rendering is not ported yet")?;
                unreachable!();
            }
        }
    }
    Ok(out)
}

/// A page generation seam: the production path goes through the chat route's
/// prepare/generate with the engine's vision step; tests can script pages.
pub trait Generator {
    /// Generates one OCR page from its encoded image bytes (`mime` is
    /// `image/png`, `image/jpeg` or `image/webp`). `gone` reports a client
    /// that left.
    ///
    /// # Errors
    /// [`StepError::Faulted`] with `fault` filled, or [`StepError::Cancelled`].
    #[allow(clippy::too_many_arguments)]
    fn generate(
        &mut self,
        reader: &dyn tensorfold_engine::Ocr,
        p: &Planned<'_>,
        bytes: &[u8],
        mime: &str,
        salt: u64,
        fault: &mut Fault,
        gone: &dyn Fn() -> bool,
    ) -> Result<Generated, StepError>;
}

/// The production generator over the server's chat seam (upstream
/// `run.zig:243  fn generate`).
pub struct ChatGenerator<'a> {
    pub state: &'a crate::state::AppState,
}

fn chat_fault(fault: &mut Fault, refused: &crate::errors::Refused) -> StepError {
    let _ = fault.from_cx(refused);
    StepError::Faulted(crate::ocr::types::Faulted)
}

impl Generator for ChatGenerator<'_> {
    fn generate(
        &mut self,
        reader: &dyn tensorfold_engine::Ocr,
        p: &Planned<'_>,
        bytes: &[u8],
        mime: &str,
        salt: u64,
        fault: &mut Fault,
        gone: &dyn Fn() -> bool,
    ) -> Result<Generated, StepError> {
        let url = crate::pdf::make_data_url(mime, bytes);
        let turn = user_turn(&url, reader.prompt());
        // upstream builds the request's fields object directly with
        // enable_thinking false; the port's chat::prepare reads the same
        // switch through the kwargs' enable_thinking
        let body = json!({
            "messages": turn,
            "chat_template_kwargs": {"enable_thinking": false},
            "temperature": 0,
        });
        let mut prepared = match crate::chat::prepare(self.state, &body) {
            Ok(prepared) => prepared,
            Err(refused) => return Err(chat_fault(fault, &refused)),
        };
        if salt != 0 {
            let info = self.state.engine_info.as_ref();
            let supported = info.is_some_and(|i| i.cache_salt);
            let backend = info.map(|i| i.name.as_str()).unwrap_or("");
            match crate::cache_salt::key(
                prepared.request.cache_key(),
                salt,
                supported,
                backend,
            ) {
                Ok(key) => {
                    prepared.request.cache_key = Box::leak(key.into_boxed_slice());
                    prepared.request.salted = true;
                    prepared.request.cache_salt = salt;
                }
                Err(refused) => return Err(chat_fault(fault, &refused)),
            }
        }
        let Some(frame) = prepared.frames.first().copied().flatten() else {
            fault.fail(Class::Internal, "the model's image step reported no frame")?;
            unreachable!()
        };
        let reply = crate::chat::generate_prepared(self.state, prepared);
        if let Some(refused) = &reply.failed {
            return Err(chat_fault(fault, refused));
        }
        finished(fault, reply.finish_reason, p.index, gone)?;
        Ok(Generated {
            content: reply.content.into_bytes(),
            frame,
        })
    }
}

/// The gate over the app state's engine info (upstream `run.zig:45 gateRefusal`).
pub fn gate_refusal_state(state: &crate::state::AppState) -> Option<&'static str> {
    let info = state.engine_info.as_ref();
    let has_ocr = info.is_some_and(|i| i.ocr.is_some());
    let has_vision = info.is_some_and(|i| i.vision.is_some());
    gate_refusal(has_ocr, has_vision)
}

/// Refuses as bad input unless the engine has an OCR reader and the server
/// reads images (upstream `run.zig:52 gate`).
pub fn gate_state(state: &crate::state::AppState, fault: &mut Fault) -> Result<(), StepError> {
    if let Some(m) = gate_refusal_state(state) {
        return fault.fail(Class::BadInput, m);
    }
    Ok(())
}

/// Reads every page of `sources` in order into `sink`; upstream `run.zig:72 run`.
pub fn run(
    state: &crate::state::AppState,
    sources: &[Source],
    sink: &mut dyn PageSink,
    generator: &mut dyn Generator,
    fault: &mut Fault,
    gone: &dyn Fn() -> bool,
) -> Result<(), StepError> {
    run_salted(state, sources, sink, generator, fault, gone, 0)
}

/// The same page loop with the API key's prompt-cache salt (upstream
/// `run.zig:78 runSalted`).
pub fn run_salted(
    state: &crate::state::AppState,
    sources: &[Source],
    sink: &mut dyn PageSink,
    generator: &mut dyn Generator,
    fault: &mut Fault,
    gone: &dyn Fn() -> bool,
    salt: u64,
) -> Result<(), StepError> {
    gate_state(state, fault)?;
    let Some(reader) = state.engine_info.as_ref().and_then(|i| i.ocr.clone()) else {
        return fault.fail(Class::BadInput, NO_READER);
    };
    let id = crate::ids::make("ocr-", 24);
    if gone() {
        return Err(StepError::Cancelled);
    }
    let pages = plan(state, sources, fault, gone)?;
    let mut total: u64 = 0;
    for p in &pages {
        total = total.saturating_add(p.pixels);
    }
    // one limit for the whole request, from every page's pixels, so no encode
    // depends on the order of the pages
    let mut enc = budget::Encodes::init(total, pages.len());
    for p in &pages {
        if gone() {
            return Err(StepError::Cancelled);
        }
        one_page(
            reader.as_ref(), &id, p, sink, &mut enc, fault, gone, salt, generator,
        )?;
    }
    Ok(())
}

/// Every source's pages within one page budget; images are measured here, so
/// a bad page fails before any inference. Upstream `run.zig:87 plan` (PDFs
/// need the PDFium renderer, which this crate does not carry).
pub fn plan<'a>(
    state: &crate::state::AppState,
    sources: &'a [Source],
    fault: &mut Fault,
    gone: &dyn Fn() -> bool,
) -> Result<Vec<Planned<'a>>, StepError> {
    let vision_pdf = state.config.vision_pdf;
    let mut left = budget::Pages::init();
    let cap = left.left;
    let mut out = Vec::new();
    for (k, s) in sources.iter().enumerate() {
        match s.kind {
            super::types::SourceKind::Image => {
                if !left.take(1) {
                    over_budget(fault, cap)?;
                }
                let px = image_pixels(&s.bytes, fault)?;
                out.push(Planned {
                    source: k as u32,
                    index: 0,
                    origin: Origin::Image(&s.bytes),
                    dpi: 72,
                    pixels: px,
                    doc_pages: 1,
                });
            }
            super::types::SourceKind::Pdf => {
                if !vision_pdf {
                    fault.fail(Class::BadInput, crate::pdf::OFF_MESSAGE)?;
                }
                let pages = match &s.sel {
                    crate::pdf::Selection::AllWithin(n) => (*n).min(left.left),
                    crate::pdf::Selection::First(n) => (*n).min(left.left),
                    crate::pdf::Selection::List(l) => {
                        if l.len() as u32 > left.left {
                            over_budget(fault, cap)?;
                        }
                        l.len() as u32
                    }
                };
                // upstream measures pages with pdf.measurePages here before
                // choosing them; the renderer is a port gap.
                let _ = pages;
                if gone() {
                    return Err(StepError::Cancelled);
                }
                fault.fail(Class::Internal, "PDF page rendering is not ported yet")?;
            }
        }
    }
    Ok(out)
}

/// One page in its own arena: decode, generate, parse, validate, then the
/// sink while the pixels live. Upstream `run.zig:205 onePage`.
#[allow(clippy::too_many_arguments)]
fn one_page(
    reader: &dyn tensorfold_engine::Ocr,
    id: &str,
    p: &Planned<'_>,
    sink: &mut dyn PageSink,
    enc: &mut Encodes,
    fault: &mut Fault,
    gone: &dyn Fn() -> bool,
    salt: u64,
    generator: &mut dyn Generator,
) -> Result<(), StepError> {
    let bytes: &[u8] = match p.origin {
        Origin::Image(b) => b,
        Origin::Pdf { .. } => {
            fault.fail(Class::Internal, "PDF page rendering is not ported yet")?;
            unreachable!()
        }
    };
    let rgb = match picture::decode_with_limits(
        bytes,
        tensorfold_core::picture::Limits {
            pixels: MAX_PAGE_PIXELS,
            ..Default::default()
        },
    ) {
        Ok(rgb) => rgb,
        Err(e) => {
            decode_fault(fault, e)?;
            unreachable!()
        }
    };
    let w = rgb.width as u32;
    let h = rgb.height as u32;
    if (u64::from(w) * u64::from(h)).min(MAX_PAGE_PIXELS) != p.pixels {
        fault.fail(
            Class::BadInput,
            format!("page {}: the image's header and its pixels disagree", p.index),
        )?;
    }
    let mime = match crate::images::sniff(bytes) {
        crate::images::Format::Png => "image/png",
        crate::images::Format::Jpeg => "image/jpeg",
        crate::images::Format::Webp => "image/webp",
        _ => {
            fault.fail(Class::BadInput, picture::problem(picture::Error::Invalid))?;
            unreachable!()
        }
    };
    let got = generator.generate(reader, p, bytes, mime, salt, fault, gone)?;
    let parsed = match reader.parse(
        &got.content,
        Size {
            width: w,
            height: h,
        },
        got.frame,
    ) {
        Ok(blocks) => blocks,
        Err(e) => {
            let unreadable = e
                .downcast_ref::<tensorfold_engine::OcrError>()
                .is_some_and(|u| matches!(u, tensorfold_engine::OcrError::Unreadable));
            if unreadable {
                // upstream logs the model output here unless --confidential;
                // the port's log module keeps the line
                crate::log::line(&format!(
                    "{id}: page {}: the model's output does not follow its format: {}",
                    p.index,
                    String::from_utf8_lossy(&got.content)
                ));
                return fault.fail(
                    Class::Unreadable,
                    format!("page {}: the model's output does not follow its format", p.index),
                );
            }
            return fault.fail(
                Class::Internal,
                format!("page {}: the OCR reader failed ({e})", p.index),
            );
        }
    };
    let mut blocks = Vec::with_capacity(parsed.len());
    for b in parsed {
        let quad = match b.quad {
            Some(q) => match geometry::validate(q, w, h) {
                Ok(q) => Some(q),
                Err(_) => {
                    crate::log::line(&format!(
                        "{id}: page {}: a box is not finite: {}",
                        p.index,
                        String::from_utf8_lossy(&got.content)
                    ));
                    return fault.fail(
                        Class::Unreadable,
                        format!("page {}: the model's output has a box that is not finite", p.index),
                    );
                }
            },
            None => None,
        };
        blocks.push(tensorfold_engine::ocr::OcrBlock {
            content: b.content,
            quad,
            kind: b.kind,
        });
    }
    let page = OcrPage {
        index: p.index,
        width: w,
        height: h,
        dpi: p.dpi,
        blocks,
        doc_pages: p.doc_pages,
    };
    sink.page(p.source, &page, &rgb, enc, fault)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ocr::types::SourceKind;

    /// Upstream: `run_test.zig:23  const Gone`.
    struct Gone {
        left: bool,
    }
    impl Gone {
        fn check(&self) -> bool {
            self.left
        }
    }

    #[test]
    fn only_a_stopped_reply_is_a_page_length_loops_a_stop_and_other_ends_fail_by_class() {
        // upstream run_test.zig:26
        let mut fault = Fault::default();
        finished(&mut fault, "stop", 3, || false).unwrap();
        assert!(matches!(
            finished(&mut fault, "length", 3, || false),
            Err(StepError::Faulted(_))
        ));
        assert_eq!(fault.class, Class::Unreadable);
        assert_eq!(
            fault.message,
            "page 3: the model's output was cut at the context limit"
        );
        assert!(matches!(
            finished(&mut fault, "content_filter", 3, || false),
            Err(StepError::Faulted(_))
        ));
        assert_eq!(
            fault.message,
            "page 3: the model's output repeated without end"
        );
        assert_eq!(
            finished(&mut fault, "cancelled", 3, || Gone { left: true }.check()),
            Err(StepError::Cancelled)
        );
        assert!(matches!(
            finished(&mut fault, "cancelled", 3, || Gone { left: false }.check()),
            Err(StepError::Faulted(_))
        ));
        assert_eq!(fault.class, Class::Capacity);
        assert_eq!(fault.retry_after, Some(1));
        assert!(matches!(
            finished(&mut fault, "tool_calls", 3, || false),
            Err(StepError::Faulted(_))
        ));
        assert_eq!(fault.class, Class::Internal);
    }

    /// Port-added: the gate's refusal order matches docs/api.md OCR.
    #[test]
    fn the_gate_refuses_a_missing_reader_before_missing_vision() {
        assert_eq!(gate_refusal(false, false), Some(NO_READER));
        assert_eq!(gate_refusal(false, true), Some(NO_READER));
        assert_eq!(gate_refusal(true, false), Some(NO_VISION));
        assert_eq!(gate_refusal(true, true), None);
        let mut fault = Fault::default();
        assert!(matches!(
            gate(true, false, &mut fault),
            Err(StepError::Faulted(_))
        ));
        assert_eq!(fault.class, Class::BadInput);
        assert_eq!(fault.message, NO_VISION);
    }

    /// Port-added: the page turn places the image before the reader prompt
    /// and leaves the text part out when the prompt is empty.
    #[test]
    fn the_user_turn_is_an_image_then_the_reader_prompt() {
        let turn = user_turn("data:image/png;base64,AA==", "Text Recognition:");
        assert_eq!(
            turn,
            json!([{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
                    {"type": "text", "text": "Text Recognition:"},
                ],
            }])
        );
        let bare = user_turn("data:image/png;base64,AA==", "");
        assert_eq!(bare[0]["content"].as_array().unwrap().len(), 1);
    }

    /// Port-added: image pixels come from the PNG header, and junk bytes are
    /// a bad-input fault before generation.
    #[test]
    fn image_pixels_reads_the_header_and_refuses_undecodable_bytes() {
        let png = crate::ocr::test_support::png(40, 30);
        let mut fault = Fault::default();
        assert_eq!(image_pixels(&png, &mut fault).unwrap(), 1200);
        let junk = b"\x89PNG\r\n\x1a\nnope";
        assert!(matches!(
            image_pixels(junk, &mut fault),
            Err(StepError::Faulted(_))
        ));
        assert_eq!(fault.class, Class::BadInput);
    }

    /// Port-added: a request over the page budget refuses before any
    /// generation, naming TENSORFOLD_MAX_PDF_PAGES.
    #[test]
    fn the_page_budget_refuses_before_any_generation() {
        let png = crate::ocr::test_support::png(8, 8);
        let one = Source {
            name: "x".into(),
            bytes: png,
            kind: SourceKind::Image,
            sel: crate::pdf::Selection::AllWithin(1),
        };
        let many = vec![one.clone(); budget::Pages::init().left as usize + 1];
        let mut fault = Fault::default();
        assert!(matches!(
            plan_images(&many, false, &mut fault),
            Err(StepError::Faulted(_))
        ));
        assert_eq!(fault.class, Class::BadInput);
        assert!(fault.message.contains("TENSORFOLD_MAX_PDF_PAGES"));
        let doc = Source {
            name: "d".into(),
            bytes: b"%PDF-1.4\n".to_vec(),
            kind: SourceKind::Pdf,
            sel: crate::pdf::Selection::AllWithin(16),
        };
        assert!(matches!(
            plan_images(std::slice::from_ref(&doc), false, &mut fault),
            Err(StepError::Faulted(_))
        ));
        assert!(fault.message.contains("--vision-pdf"));
    }
}
