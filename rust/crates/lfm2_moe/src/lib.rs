//! LFM2.5-24B-A2B MoE host side: config admission, cache snapshot bytes, state
//! layout, stepped prompt chunk planning, forward validation and CUDA
//! request-start chunk planning.
//!
//! Port of `zig/src/families/lfm2_moe/` host modules (config, snapshot, state
//! constants, prefill_steps chunk cuts and tap holds, forward host checks and
//! cuda_request_starts planning). Metal buffers, weights loading, prompt masks,
//! segment dispatch and the CUDA forward/backend need a device (or CUDA
//! driver) and are not part of this slice.

pub mod backend;
pub mod config;
pub mod cuda_host;
pub mod cuda_request_starts;
pub mod cuda_snap;
pub mod cuda_weights;
pub mod forward_host;
pub mod prefill_steps;
pub mod snapshot;
pub mod segments;
pub mod state;

#[cfg(test)]
mod cuda_request_starts_test;
