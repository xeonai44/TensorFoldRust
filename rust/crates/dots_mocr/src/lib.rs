//! dots.mocr host side: config admission, the slow image processor and merge-ordered
//! positions, the checkpoint weight inventory, and the HIP serving allocation plan.
//!
//! Port of `zig/src/families/dots_mocr/` host modules (config, image, weights,
//! hip_plan, and the pure byte formulas of hip_text/hip_vision/hip_graph). The OCR
//! reader lives in `server/src/ocr_reader.rs::dots_mocr`; the image tower contract is
//! in `tensorfold-uocr::dots_tower`. Device kernels, HIP engine/backend and live
//! checkpoint directory walks are not part of this slice.

pub mod config;
pub mod cuda_tower;
pub mod error;
pub mod hip_plan;
pub mod image;
pub mod weights;
