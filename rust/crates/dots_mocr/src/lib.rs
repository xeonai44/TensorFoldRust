//! dots.mocr host side: config admission, the slow image processor and merge-ordered
//! positions, the checkpoint weight inventory, the HIP serving allocation plan and
//! the OCR reader.
//!
//! Port of `zig/src/families/dots_mocr/` host modules (config, image, weights,
//! hip_plan, ocr, and the pure byte formulas of hip_text/hip_vision/hip_graph). The
//! image tower contract is in `tensorfold-uocr::dots_tower`. Device kernels, HIP
//! engine/backend are not part of this slice; `weights::inspect` walks existing
//! checkpoint directories' headers only.

pub mod config;
pub mod cuda_recipe;
pub mod cuda_tower;
pub mod error;
pub mod hip_plan;
pub mod hip_weights;
pub mod image;
pub mod ocr;
pub mod tower_pad;
pub mod weights;
