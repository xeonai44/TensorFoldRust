//! Shared Qwen EXLR8 host side: dense tensor placement planning and owned
//! mapping checks.
//!
//! Port of `zig/src/families/qwen_shared/exlr8_plan.zig` and the pure helpers
//! of `exlr8_reader.zig` (`manifestFormat`, `verifyHash`, `tessa_head`, arena
//! bound formulas). `exlr8_shapes` lives in `tensorfold-core` and
//! `exlr8_host_values` in `tensorfold-qwen4`. The live `Reader` (device
//! safetensors mapping, dense matrix verification and file walks) needs a device
//! and checkpoint files on disk and is not part of this slice.

pub mod plan;
pub mod reader;
