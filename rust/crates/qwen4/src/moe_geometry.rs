//! The Qwen4 router's fixed geometry.
//!
//! Port of `zig/src/families/qwen4/moe_geometry.zig` (4 lines).

/// The routed experts the model declares.
pub const EXPERTS: usize = 256;

/// The experts one row picks.
pub const TOP: usize = 8;

/// The routed intermediate width the packed experts admit.
pub const INTERMEDIATE: usize = 512;
