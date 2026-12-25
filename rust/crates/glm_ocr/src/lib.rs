//! GLM-OCR host side: config, processor, positions, tensor schema and OCR reader.
//!
//! Port of `zig/src/families/glm_ocr` (device-free host side).

pub mod config;
pub mod ocr;
pub mod positions;
pub mod processor;
pub mod schema;
