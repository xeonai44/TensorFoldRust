//! The OCR routes' shared types: a page's blocks, its plain-text lines, the
//! request's sources and its one fault.
//!
//! Port of `zig/src/server/ocr/types.zig` (63 lines). The arena slices become
//! owned vectors; `Fault::fail` returns [`StepError::Faulted`] after filling
//! the request's fault, as the Zig out-parameter does.

use crate::errors::{Kind, Refused};
use crate::pdf;
use tensorfold_engine::ocr::{OcrBlock, Quad};

/// One page of a request: its index in the source document, the pixel size
/// its quads refer to, and its blocks.
///
/// Upstream: `types.zig:9  pub const OcrPage`.
#[derive(Clone, Debug)]
pub struct OcrPage {
    /// 0-based page index in the source document.
    pub index: u32,
    pub width: u32,
    pub height: u32,
    /// Render DPI of a PDF page; 72 for an image.
    pub dpi: u32,
    /// Validated, reading order.
    pub blocks: Vec<OcrBlock>,
    /// Pages in the source document, read or not; 1 for an image.
    pub doc_pages: u32,
}

impl Default for OcrPage {
    fn default() -> Self {
        OcrPage {
            index: 0,
            width: 0,
            height: 0,
            dpi: 0,
            blocks: Vec::new(),
            doc_pages: 1,
        }
    }
}

/// One plain-text line of a page, never empty; `block` is the index of its
/// source block.
///
/// Upstream: `types.zig:19  pub const OcrLine`.
#[derive(Clone, Debug, PartialEq)]
pub struct OcrLine {
    pub text: Vec<u8>,
    /// `None` only when the reader's geometry is `.none`.
    pub quad: Option<Quad>,
    pub block: u32,
    /// 0..1; the MVP readers give no scores.
    pub score: f32,
}

impl OcrLine {
    pub fn new(text: Vec<u8>, quad: Option<Quad>, block: u32) -> OcrLine {
        OcrLine {
            text,
            quad,
            block,
            score: 1.0,
        }
    }
}

/// How a failed request ends; each dialect gives every class its own status
/// and body (docs/api.md OCR: Failures).
///
/// Upstream: `types.zig:28  pub const Class`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Class {
    BadInput,
    Unreadable,
    Capacity,
    #[default]
    Internal,
}

/// The error every OCR step returns; the details are in the request's
/// `*Fault` (here: the fault value or out-parameter).
///
/// Upstream: `types.zig:31  pub const Faulted`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Faulted;

impl std::fmt::Display for Faulted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Faulted")
    }
}
impl std::error::Error for Faulted {}

/// The step error: a filled fault or a client that left.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StepError {
    Faulted(Faulted),
    Cancelled,
}

/// Why a request failed; `message` and `loc` are owned.
///
/// Upstream: `types.zig:34  pub const Fault`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Fault {
    pub class: Class,
    pub message: String,
    pub loc: Vec<String>,
    pub retry_after: Option<u32>,
}

impl Fault {
    /// A default internal fault (Zig's `.class = .internal, .message = ""`).
    pub fn internal() -> Fault {
        Fault {
            class: Class::Internal,
            message: String::new(),
            loc: Vec::new(),
            retry_after: None,
        }
    }

    /// Fills `self` with `class` and a message; returns `StepError::Faulted`.
    ///
    /// Upstream: `types.zig:40  pub fn fail`.
    pub fn fail<F: Into<String>>(
        &mut self,
        class: Class,
        message: F,
    ) -> Result<(), StepError> {
        self.class = class;
        self.message = message.into();
        self.loc.clear();
        self.retry_after = None;
        Err(StepError::Faulted(Faulted))
    }

    /// Copies a refusal into `self`; returns `StepError::Faulted`.
    ///
    /// Upstream: `types.zig:46  pub fn fromCx`.
    pub fn from_cx(&mut self, refused: &Refused) -> Result<(), StepError> {
        let class = match refused.kind {
            Kind::Request | Kind::ContextLength | Kind::Unimplemented => Class::BadInput,
            Kind::Capacity => Class::Capacity,
            Kind::Other | Kind::Server => Class::Internal,
        };
        self.class = class;
        self.message = refused.message.clone();
        self.loc.clear();
        self.retry_after = if class == Class::Capacity { Some(1) } else { None };
        Err(StepError::Faulted(Faulted))
    }
}

/// The kind of a source document.
///
/// Upstream: `types.zig:57  kind: enum { image, pdf }`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceKind {
    Image,
    Pdf,
}

/// One document of a request: an image or a PDF and the pages chosen from it.
///
/// Upstream: `types.zig:55  pub const Source`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Source {
    pub name: String,
    pub bytes: Vec<u8>,
    pub kind: SourceKind,
    pub sel: pdf::Selection,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: pins the fault class mapping and that messages are owned.
    #[test]
    fn faults_copy_refusals_into_their_own_classes() {
        let cases = [
            (Kind::Request, Class::BadInput, None),
            (Kind::ContextLength, Class::BadInput, None),
            (Kind::Capacity, Class::Capacity, Some(1)),
            (Kind::Other, Class::Internal, None),
            (Kind::Server, Class::Internal, None),
        ];
        for (kind, class, retry) in cases {
            let mut text = String::from("engine said no");
            let refused = Refused {
                kind,
                message: text.clone(),
                code: None,
                handover_status: None,
            };
            let mut fault = Fault::default();
            assert_eq!(
                fault.from_cx(&refused),
                Err(StepError::Faulted(Faulted))
            );
            text.clear();
            assert_eq!(fault.class, class);
            assert_eq!(fault.retry_after, retry);
            assert_eq!(fault.message, "engine said no");
            assert!(fault.loc.is_empty());
        }
        let mut fault = Fault::default();
        assert_eq!(
            fault.fail(Class::Unreadable, "page 3: cut"),
            Err(StepError::Faulted(Faulted))
        );
        assert_eq!(fault.class, Class::Unreadable);
        assert_eq!(fault.message, "page 3: cut");
    }
}
