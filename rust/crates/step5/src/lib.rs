//! Step-5 host side: config admission, snapshot piece planning, image patcher geometry
//! and vision tensor validation.
//!
//! Port of `zig/src/families/step5/` host modules (config, snapshot pieces/bytes,
//! state cache geometry, image window/crop geometry, vision host tensor validation).
//! Metal forward/kernels/model/weights, image resampling (float torch antialias weights
//! not exposed by core picture_resample) and container decoding are not part of this slice.

pub mod config;
pub mod image;
pub mod snapshot;
pub mod vision_host;
