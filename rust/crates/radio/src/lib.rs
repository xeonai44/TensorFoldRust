//! RADIO: the host side (port of `zig/src/families/radio`).
//!
//! Host modules: the position-row reference, the image-side config admission, the
//! image and video processors, prompt image-row planning and the weight layout
//! planner. CUDA tower/upload code and container decoding stay out of this slice.

pub mod config;
pub mod image;
pub mod position;
pub mod radio;
pub mod rows;
pub mod tower_host;
pub mod video;
#[cfg(test)]
mod video_host_test;
pub mod weights;
