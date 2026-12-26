//! tensorfold-hy4flash: Hy4-flash's host side.
//!
//! Port of `zig/src/families/hy4_flash`, module by module; see
//! docs/ZIG-TO-RUST-MAP.md for status.

pub mod attention_slots;
pub mod bf16_rows;
pub mod config;
pub mod dfly2_inputs;
pub mod dfly_config;
pub mod engram;
pub mod engram_rows;
pub mod engram_trellis;
pub mod exl3_weights;
pub mod forward;
pub mod ihc;
pub mod index_groups;
pub mod index_recall;
pub mod loader;
pub mod mla_attention;
pub mod mla_weights;
pub mod model_weights;
pub mod rank_weights;
pub mod rope;
pub mod route_window;
pub mod serve_snapshot_layout;
pub mod vision_config;

#[cfg(test)]
mod host_tests;
