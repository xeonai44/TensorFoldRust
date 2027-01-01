//! Kolibri-1 host side: config admission (1 and 1.1), sparse indexer policy,
//! tree plans, context pricing, counters, row costs, indexed splits, tap ring
//! pieces, snapshot planning, host pack math, the float64 reference, the
//! fixture checkpoint writer and the logit/route bound gate.
//!
//! Port of `zig/src/families/kolibri1/` host modules (config, config_v11,
//! sparse, tree, context, audit, row_costs, indexed's `Split`, taps' `pieces`,
//! snap's byte/run planning, pack's widen/linear stack, ref's float64 forward,
//! fixture's seeded checkpoint writer/repack and bound's gate). CUDA kernels,
//! forwards, live checkpoint mapping and the drafter/taps device buffers need a
//! device and are not part of this slice.

pub mod audit;
pub mod backend_host;
pub mod backend_pages;
pub mod bound;
pub mod config;
pub mod config_v11;
pub mod context;
pub mod drafter;
pub mod forward;
pub mod fixture;
pub mod indexed;
pub mod metal_forward;
pub mod names;
pub mod native;
pub mod pack;
pub mod paging;
pub mod reference;
pub mod row_costs;
pub mod rounds;
pub mod snap;
pub mod sparse;
pub mod taps;
pub mod tree;
