//! Clef's joint schema head, backend-neutral: config, tensors, loader, device
//! plan, and the FP64 reference.
//!
//! Port of `zig/src/core/joint_schema/joint_schema.zig` (22 lines). The
//! submodules land one by one; `tensors`, `load`, `reference`, `tiny`, `plan`
//! and `device` are not ported yet.

pub use config::{Config, Problem};

pub mod config;
pub mod device;
pub mod load;
pub mod plan;
pub mod reference;
pub mod reference_attn;
pub mod tensors;
pub mod tiny;
