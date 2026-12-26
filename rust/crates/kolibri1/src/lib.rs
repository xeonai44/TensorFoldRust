//! Kolibri-1 host side: config admission (1 and 1.1), sparse indexer policy,
//! tree plans, context pricing, counters, row costs, indexed splits, tap ring
//! pieces, snapshot planning and host pack math.
//!
//! Port of `zig/src/families/kolibri1/` host modules (config, config_v11,
//! sparse, tree, context, audit, row_costs, indexed's `Split`, taps' `pieces`,
//! snap's byte/run planning, pack's widen/linear stack). CUDA kernels, forwards,
//! live checkpoint mapping, the drafter/taps device buffers and reference
//! qualification need a device or checkpoint directory and are not part of this
//! slice.

pub mod audit;
pub mod config;
pub mod config_v11;
pub mod context;
pub mod drafter;
pub mod indexed;
pub mod names;
pub mod native;
pub mod pack;
pub mod row_costs;
pub mod rounds;
pub mod snap;
pub mod sparse;
pub mod taps;
pub mod tree;
