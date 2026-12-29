//! Maxwell host side: explicit component geometry, named checkpoint bindings
//! and the float64 reference operations for the Maxwell RFC.
//!
//! Port of `zig/src/families/maxwell` (`config.zig`, `loader.zig`,
//! `reference.zig`, `host_test.zig`). No inferred checkpoint schema or serving
//! registration is assumed; callers supply selection policy, tensor names and
//! composition order.

use tensorfold_core::checkpoint::CheckpointError;

pub mod config;
pub mod loader;
pub mod reference;

/// The Maxwell host refusals (upstream's inferred error names across
/// `config.zig`, `loader.zig` and `reference.zig`), plus checkpoint lookup
/// failures from `loader.read`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    BadMaxwellComponents,
    IncompleteMaxwellBindings,
    DuplicateMaxwellBinding,
    BadMaxwellAttention,
    BadMaxwellRoute,
    EmptyMaxwellRoute,
    BadMaxwellMhc,
    Checkpoint(CheckpointError),
}

impl Error {
    #[must_use]
    pub fn name(&self) -> &'static str {
        match self {
            Error::BadMaxwellComponents => "BadMaxwellComponents",
            Error::IncompleteMaxwellBindings => "IncompleteMaxwellBindings",
            Error::DuplicateMaxwellBinding => "DuplicateMaxwellBinding",
            Error::BadMaxwellAttention => "BadMaxwellAttention",
            Error::BadMaxwellRoute => "BadMaxwellRoute",
            Error::EmptyMaxwellRoute => "EmptyMaxwellRoute",
            Error::BadMaxwellMhc => "BadMaxwellMhc",
            Error::Checkpoint(_) => "Checkpoint",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Checkpoint(e) => write!(f, "{e}"),
            other => f.write_str(other.name()),
        }
    }
}

impl std::error::Error for Error {}

impl From<CheckpointError> for Error {
    fn from(e: CheckpointError) -> Error {
        Error::Checkpoint(e)
    }
}
