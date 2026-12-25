//! LFM2 host side: config admission and the checkpoint weight planner.
//!
//! Port of `zig/src/families/lfm2/config.zig` and `weights.zig` (host side;
//! GPU upload is not ported).

pub mod config;
pub mod weights;
