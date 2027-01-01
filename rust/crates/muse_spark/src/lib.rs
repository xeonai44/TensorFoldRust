//! Muse Spark host side: config admission, TP rank cuts, DFlash2 drafter config,
//! kept prompt-state pins, round planning, prompt chunks, plan-link hello and
//! host pack math.
//!
//! Port of `zig/src/families/muse_spark/` host modules (config, dflash2_config,
//! kept, rounds, prompt chunk planning, engine hello, pack bf16 rounding, exl3
//! plan). CUDA kernels, load, forward, engine execution, the pair link and
//! drafter device buffers need a device and are not part of this slice.

pub mod config;
pub mod dflash2_config;
pub mod engine;
pub mod exl3;
pub mod exl3_sizes;
pub mod forward;
pub mod kept;
pub mod native;
pub mod pack;
pub mod prompt;
pub mod rounds;
