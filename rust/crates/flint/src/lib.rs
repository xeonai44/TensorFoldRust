//! Flint host side: config admission, cache and scratch layout, snapshot state
//! pieces, load budget and affine shape checks.
//!
//! Port of `zig/src/families/flint/` host modules (config, state formulas,
//! snapshot piece planning, budget, weights shape checks). Metal pipelines,
//! model loading, forward, drafter and residency need a device and are not part
//! of this slice.

pub mod budget;
pub mod config;
pub mod snapshot;
pub mod state;
pub mod taps;
pub mod weights;
