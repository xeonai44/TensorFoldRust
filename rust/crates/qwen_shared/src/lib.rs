//! Shared Qwen EXLR8 host side: dense tensor placement planning and owned
//! mapping checks.
//!
//! Port of `zig/src/families/qwen_shared/exlr8_plan.zig` and
//! `exlr8_reader.zig` (manifest selection, owned host `Reader`, dense matrix
//! record/checksum verification, hash sidecars, the pinned Tessa head and the
//! reader identity digest). `exlr8_shapes` lives in `tensorfold-core` and
//! `exlr8_host_values` in `tensorfold-qwen4`. The reader holds owned file
//! bytes rather than an mmap (no device/NVMe/unsafe mapping); `matrix` hands
//! the verified matrix to a callback because the borrowed view cannot be
//! stored self-referentially safely.

pub mod plan;
pub mod reader;
