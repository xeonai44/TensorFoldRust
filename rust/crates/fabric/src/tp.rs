//! Tensor-parallel bootstrap helpers.
//!
//! Partial port of `zig/src/fabric/tp/`.

pub mod collective;
pub mod config;
pub mod existing;
pub mod fate;
pub mod host;
pub mod hybrid;
pub mod reference;
pub mod roce_pick;
pub mod roce_suite_policy;
pub mod roce_verbs;
pub mod sock;
pub mod stage;
pub mod tcp;
