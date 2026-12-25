//! The OCR routes' shared machinery (port of `zig/src/server/ocr/`).
//!
//! Ported here: types, quad geometry, Markdown-to-lines, page-image sizes,
//! budgets, the dialect route selection, docTR/PaddleX/LiteParse/Mistral
//! decoders and reply encoders, and the page-loop state machine's pure
//! pieces. The existing `ocr_reader` (dots.mocr/GLM-OCR readers) and
//! `ocr_draw` (PaddleX outlines) are reused rather than duplicated.
//!
//! Gaps: the HTTP handlers and whole-request walks wait for the OCR routes
//! to join the axum router; `run`'s engine generation and PDF page renderer
//! wait for the vision/OCR seam and PDFium worker; the JPEG encode seam
//! (`jpeg_out`) is not ported, so PaddleX `visualize` and Mistral
//! `include_image_base64` answer upstream's missing-library refusals.

pub mod budget;
pub mod doctr;
pub mod fetch;
pub mod geometry;
pub mod lines;
pub mod liteparse;
pub mod markdown;
pub mod mistral;
pub mod mistral_reply;
pub mod paddlex;
pub mod paddlex_reply;
pub mod route;
pub mod run;
pub mod size;
pub mod types;

#[cfg(test)]
pub mod test_support;

/// The request-body limit the OCR URL/data decoders read (`http_body.limit`,
/// 32 MiB).
pub const HTTP_BODY_LIMIT: usize = 32 << 20;

/// The longest URL the document fetchers accept (`media_fetch.max_url_chars`,
/// 2048).
pub const MAX_URL_CHARS: usize = 2048;
