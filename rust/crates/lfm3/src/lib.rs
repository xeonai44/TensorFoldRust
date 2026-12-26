//! LFM3 host side: config admission, tensor names, vision layout, weight schema,
//! greedy selection and image inputs.
//!
//! Port of `zig/src/families/lfm3/` host modules (config, names, vision_layout,
//! weights, greedy, image). Metal/XPU/CUDA forward, kernels, state buffers and model
//! loading need a device and are not part of this slice.

pub mod backend_host;
pub mod config;
pub mod greedy;
pub mod image;
pub mod names;
pub mod state_host;
pub mod vision_layout;
pub mod weights;
