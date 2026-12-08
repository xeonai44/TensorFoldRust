//! Qwen4 admission: named config refusals and weight-only recipes.

pub mod arena;
pub mod attention_plan;
pub mod batch_state;
pub mod config;
pub mod cuda_gdn;
pub mod cuda_attention;
pub mod cuda_experts;
pub mod draw_inputs;
pub mod fields;
pub mod forward_graph;
pub mod gdn_contract;
pub mod gdn_control_source;
pub mod gdn_reference;
pub mod graph;
pub mod hc_act_reference;
pub mod hc_layout;
pub mod moe_contract;
pub mod moe_geometry;
pub mod load_cache;
pub mod metal_control;
pub mod moe_quant;
pub mod ple_reference;
pub mod mtp_fixture;
pub mod node_trace;
pub mod rounding_bound;
pub mod quant;
