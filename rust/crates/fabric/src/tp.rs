//! Tensor-parallel bootstrap helpers.
//!
//! Partial port of `zig/src/fabric/tp/`.

pub mod collective;
pub mod config;
pub mod host;
pub mod reference;
pub mod sock;
pub mod stage;
pub mod tcp;
