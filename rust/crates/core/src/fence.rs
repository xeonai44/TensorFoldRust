//! MTLFence: orders untracked work across encoders and command buffers of
//! one queue (each waits on the last update).
//!
//! The port keeps the fence itself in the metal crate (it is a Metal
//! object); this re-export keeps the family imports where upstream's
//! `@import("../../core/fence.zig")` puts them.

pub use tensorfold_metal::Fence;
