//! Qwen3 dense host side: config, head declaration, reranker scoring and host checks.
//!
//! Port of `zig/src/families/qwen3` (host package; GPU/HIP/CUDA/Metal
//! execution is not ported).

pub mod checks;
pub mod config;
pub mod head;
pub mod names;
pub mod score;
