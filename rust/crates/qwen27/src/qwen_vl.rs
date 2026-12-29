//! Qwen-VL host tables.
//!
//! Port of `zig/src/core/qwen_vl/`.

pub mod config;
pub mod geometry;
pub mod grid;
pub mod video;
pub use config::{Config, ConfigError};
