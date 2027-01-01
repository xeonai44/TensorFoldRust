//! GLM-5.3 DSA host side: config admission, tensor-parallel splits, expert job
//! planning and the host command reader.
//!
//! Port of `zig/src/families/glm_dsa/` host modules (config, moe, and the pure
//! command word framing from follow). Metal buffers, layer kernels, weight
//! packing, the GPU engine and the pair link need a device and are not part of
//! this slice.

pub mod config;
pub mod follow;
pub mod gpu_host;
pub mod moe;
pub mod weights_host;
