//! GLM-OCR host side: config, processor, positions, tensor schema, checkpoint
//! manifest and OCR reader, plus the HIP host admission/planning math.
//!
//! Port of `zig/src/families/glm_ocr` (device-free host side).

pub mod checkpoint;
pub mod config;
pub mod hip_bounds;
pub mod hip_plan;
pub mod ocr;
pub mod positions;
pub mod processor;
pub mod schema;
