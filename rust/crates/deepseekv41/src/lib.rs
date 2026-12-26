//! tensorfold-deepseekv41: DeepSeek-V4.1's host side.
//!
//! Port of `zig/src/families/deepseek_v41`, module by module; see
//! docs/ZIG-TO-RUST-MAP.md for status.

pub mod checkpoint_metadata;
pub mod kv_state;
pub mod graphs;
pub mod knob_types;
pub mod longpf;
pub mod serve_knobs;
pub mod session_budget;
pub mod config;
pub mod block;
pub mod block_calls;
pub mod ced;
pub mod model_supervisor;
pub mod round_progress;
pub mod calib;
pub mod engram_hash;
pub mod engram_rows;
pub mod progress;
pub mod piece_handoff;
pub mod config_number;
pub mod target_masks;
pub mod engram_discovery;
pub mod greedy;
pub mod kernels_shapes;
pub mod lockstep;
pub mod prefill_contract_ref;
pub mod draft_costs;
pub mod draft_depth;
pub mod draft_joint;
pub mod draft_lookup;
pub mod round_prof;
pub mod rowtab;
pub mod serve_line;
pub mod session_codec;
pub mod tool_scan;
pub mod env_validate;
pub mod partition;
pub mod names;
pub mod widths_listing;
pub mod rowmode;
