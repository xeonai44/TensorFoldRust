//! DFlash: the host side (port of `zig/src/families/dflash`).
//!
//! The module layout mirrors `zig/src/families/dflash/root.zig` (lines 2-19);
//! GPU-only modules (`execution`, `round_gpu`, `runtime_frame`,
//! `runtime_lattice`, `caches`' device allocation) stay documented gaps.

pub mod absorb_batch;
pub mod catchup;
pub mod config;
pub mod fixtures;
pub mod known;
pub mod operators;
pub mod runtime_head;
pub mod selector;
pub mod session;
pub mod weights;
