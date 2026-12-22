//! Unlimited-OCR-2's chat template, served when the checkpoint ships none
//! (the release has no template).
//!
//! Port of `zig/src/families/uocr/chat.zig` (3 lines).

/// Upstream: `chat.zig:2  pub const model_type`.
pub const MODEL_TYPE: &str = "unlimited-ocr";

/// Upstream: `chat.zig:3  pub const source` (the embedded template).
pub const SOURCE: &str = include_str!("../templates/chat_template.jinja");
