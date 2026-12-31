//! LFM2.5-24B-A2B MoE host side: config admission, cache snapshot bytes, state
//! layout and stepped prompt chunk planning.
//!
//! Port of `zig/src/families/lfm2_moe/` host modules (config, snapshot, state
//! constants, prefill_steps chunk cuts and tap holds). Metal buffers, weights
//! loading, prompt masks, segment dispatch and the CUDA forward/backend need a
//! device (or CUDA driver) and are not part of this slice.

pub mod backend;
pub mod config;
<<<<<<< HEAD
pub mod cuda_snap;
pub mod cuda_weights;
=======
pub mod cuda_host;
>>>>>>> main
pub mod prefill_steps;
pub mod snapshot;
pub mod segments;
pub mod state;
