//! LFM2 host side: config admission, checkpoint weight planner, image
//! preprocessing and vision host planning.
//!
//! Port of `zig/src/families/lfm2/` host modules (`config.zig`, `weights.zig`,
//! `image.zig`, and the host-testable parts of `vision.zig`). GPU upload and
//! forward are not ported.

pub mod config;
pub mod image;
pub mod vision_host;
pub mod weights;
