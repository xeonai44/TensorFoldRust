//! Shared mapped weight formats and exact value decoders without an engine
//! or graphics backend.
//!
//! Port of `zig/src/core/cpu_weights.zig` (5 lines): the format and decoder
//! re-exports.

pub use crate::bf16_round;
pub use crate::gguf;
pub use crate::gguf_repack_ref;
pub use tensorfold_safetensors as safetensors;
