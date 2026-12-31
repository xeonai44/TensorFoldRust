//! Ricursive (Ripple-65B) host side: config admission, DFlash2 drafter config,
//! state and snapshot layout, load budgets, TP cuts and the pure launch/plan
//! arithmetic of the CUDA backend (plus the CUDA native registry facts, CUDA
//! weight gate/byte accounting and the TP2 drafter config).
//!
//! Port of `zig/src/families/ricursive/` host modules (config, dflash2_config,
//! state, snapshot, budget, contracts, weights blend, tp2 share/admission/hello,
//! tp2_weights cuts, tp2_kernels blocks, tp2_stop, cuda_prep, cuda_kernels,
//! cuda_attn, cuda_snap, cuda_model, cuda_backend, cuda_checkpoint names,
//! model_host taps). Metal/CUDA kernels,
//! checkpoints, forward execution, CUDA graphs and live device walks need a
//! device and are not part of this slice.

pub mod budget;
pub mod config;
pub mod contracts;
pub mod cuda_attn;
pub mod cuda_backend;
pub mod cuda_checkpoint;
pub mod cuda_kernels;
pub mod cuda_model;
pub mod cuda_native;
pub mod cuda_prep;
pub mod cuda_snap;
pub mod cuda_weights;
pub mod dflash2_config;
pub mod model_host;
pub mod snapshot;
pub mod state;
pub mod tp2;
pub mod tp2_draft;
pub mod tp2_draft_load;
pub mod tp2_kernels;
pub mod tp2_native;
pub mod tp2_stop;
pub mod tp2_weights;
pub mod weights;

#[cfg(test)]
pub mod cuda_native_compile;
