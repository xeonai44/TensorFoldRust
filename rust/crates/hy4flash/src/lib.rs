//! tensorfold-hy4flash: Hy4-flash's host side.
//!
//! Port of `zig/src/families/hy4_flash`, module by module; see
//! docs/ZIG-TO-RUST-MAP.md for status.

pub mod bf16_rows;
pub mod dfly_config;
pub mod dfly2_inputs;
pub mod engram;
pub mod engram_trellis;
pub mod exl3_weights;
pub mod index_groups;
pub mod route_window;
pub mod serve_snapshot_layout;
pub mod vision_config;
