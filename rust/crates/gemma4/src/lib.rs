//! tensorfold-gemma4: Gemma 4's admission and host side.
//!
//! Port of `zig/src/families/gemma4`, module by module; see
//! docs/ZIG-TO-RUST-MAP.md for status.

pub mod assistant;
pub mod assistant_weights;
pub mod attention_backward;
pub mod attention_backward_reference;
pub mod backend;
pub mod config;
pub mod cuda_argmax;
pub mod cuda_forward_host;
pub mod contracts;
pub mod cuda_affine;
pub mod cuda_assistant_weights;
pub mod cuda_backend_host;
pub mod cuda_dflash;
pub mod cuda_disk;
pub mod cuda_native;
pub mod cuda_pages;
pub mod cuda_shared;
pub mod cuda_snap;
pub mod cuda_solo;
pub mod cuda_shared_admit;
pub mod dflash_weights;
#[cfg(target_os = "macos")]
pub mod fused_lane;
pub mod image;
pub mod image_rows;
pub mod layer_input;
pub mod model;
pub mod model_parts;
pub mod plan;
pub mod prefill_steps;
pub mod residency;
pub mod snapshot;
pub mod state;
pub mod vision;
pub mod vision_unified;
pub mod weights;
pub mod widths;
pub mod xpu_config;
pub mod xpu_dev;
pub mod xpu_ple_check;
#[cfg(test)]
mod attention_backward_alias_walk;
