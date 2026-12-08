//! The reduction accumulator a contract walk names.
//!
//! Partial port of `zig/src/core/contract/contract.zig` (its `Accum`), as
//! the modules that reference it land.

/// Where an accumulation rounds.
///
/// Upstream: `contract/contract.zig:5  pub const Accum`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Accum {
    F32,
    F16,
    Bf16,
    None,
}
