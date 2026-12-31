//! LFM3 host side: config admission, tensor names, vision layout, weight schema,
//! greedy selection and image inputs.
//!
//! Port of `zig/src/families/lfm3/` host modules (config, names, vision_layout,
//! vision, weights, greedy, image, image_pass, image_fill, prefill_steps,
//! prefill_control). Metal/XPU/CUDA forward, kernels, state buffers and model
//! loading need a device and are not part of this slice.

pub mod backend_host;
pub mod config;
pub mod cuda_host;
pub mod cuda_snap;
pub mod cuda_weights;
pub mod forward_host;
pub mod greedy;
pub mod image;
pub mod image_fill;
pub mod image_pass;
pub mod names;
pub mod prefill_control;
pub mod prefill_steps;
pub mod snapshot;
pub mod state_host;
pub mod vision;
pub mod vision_layout;
pub mod vision_residency;
pub mod weights;
