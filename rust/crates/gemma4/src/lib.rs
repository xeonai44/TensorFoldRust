//! tensorfold-gemma4: Gemma 4's admission and host side.
//!
//! Port of `zig/src/families/gemma4`, module by module; see
//! docs/ZIG-TO-RUST-MAP.md for status.

pub mod assistant;
pub mod assistant_weights;
pub mod attention_backward;
pub mod attention_backward_reference;
pub mod config;
pub mod dflash_weights;
#[cfg(target_os = "macos")]
pub mod fused_lane;
pub mod image;
pub mod layer_input;
pub mod plan;
pub mod state;
pub mod vision;
pub mod weights;
pub mod widths;
pub mod xpu_dev;
