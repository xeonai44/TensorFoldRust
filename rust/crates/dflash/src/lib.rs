//! DFlash: the host side (port of `zig/src/families/dflash`).
//!
//! The module layout mirrors `zig/src/families/dflash/root.zig` (lines 2-19);
//! GPU-only modules (`round_gpu`, `runtime_frame`, `runtime_lattice`,
//! `caches`' device allocation) stay documented gaps. The callback-driven
//! `execution` dataflow and its session walks are host code over the `Ops`
//! protocol.

pub mod absorb_batch;
pub mod catchup;
pub mod config;
pub mod execution;
pub mod fixtures;
pub mod known;
pub mod operators;
pub mod runtime_head;
pub mod selector;
pub mod session;
pub mod weights;

#[cfg(test)]
mod absorb_batch_walks;
