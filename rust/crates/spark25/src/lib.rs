//! Spark-X2.5/2.6 host side: config admission and RoPE, Metal state/snapshot/budget
//! byte accounting, and CUDA snapshot run planning.
//!
//! Port of `zig/src/families/spark25/` host modules (config, metal_state pure bytes,
//! metal_snapshot pieces/bytes, metal_budget, snap pure tail/bytes/each, forward's
//! streamBytes). CUDA/Metal kernels, model loading and device copies are not part
//! of this slice.

pub mod backend;
pub mod config;
pub mod cuda_disk;
pub mod cuda_load_prefetch;
pub mod forward;
pub mod metal_backend;
pub mod metal_budget;
pub mod metal_forward;
pub mod metal_model;
pub mod metal_snapshot;
pub mod metal_state;
pub mod metal_weights;
pub mod native;
pub mod prompt_tail;
pub mod snap;
pub mod weights;
