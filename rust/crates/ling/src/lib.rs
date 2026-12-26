//! Ling: the host side (port of `zig/src/families/ling`).

pub mod config;
#[cfg(test)]
mod config_tests;
pub mod synth;
pub mod cpu_forward;
pub mod cpu_gguf_lanes;
pub mod cpu_mla;
pub mod cpu_rows;
pub mod cpu_state;
pub mod cpu_step_hash;
pub mod gguf_names;
pub mod kda;
pub mod route;
