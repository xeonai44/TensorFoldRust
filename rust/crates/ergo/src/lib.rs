//! Native Amazon Ergo (1.1T MXFP4) family base, synthetic-only: config,
//! MXFP4 layout/reference and pair plan.
//!
//! Port of `zig/src/families/ergo` (host package, #5951).

pub mod config;
pub mod mxfp4;
pub mod parallel;

/// Synthetic-only: `Config::default` and `check_admission` are checked against
/// `config::SYNTHETIC_SAMPLE`, not a checkpoint.
pub const SYNTHETIC_ONLY: bool = true;
/// The label a report or a caller must carry for this family's config and admission.
pub const STATUS: &str = "synthetic-only";
