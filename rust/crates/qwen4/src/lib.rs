//! Qwen4 admission: named config refusals and weight-only recipes.

pub mod arena;
pub mod attention_plan;
pub mod batch_state;
pub mod config;
pub mod cuda_draw;
pub mod cuda_gdn;
pub mod cuda_attention;
pub mod cuda_experts;
pub mod cuda_storage;
pub mod cuda_tfq6_pack;
pub mod device_fixture;
pub mod device_weights;
pub mod draw_inputs;
pub mod engine_plan;
pub mod fields;
pub mod gdn_contract;
pub mod gdn_control_source;
pub mod gdn_reference;
pub mod graph;
pub mod hc_act_reference;
pub mod hc_control_source;
pub mod ple_control_source;
pub mod ple_rows;
pub mod qsa_backward;
pub mod qsa_attn_contract;
pub mod qsa_backward_reference;
pub mod qsa_control_source;
pub mod hc_activation_cuda_impl;
pub mod hc_layout;
pub mod hc_native_contract;
pub mod hc_pointwise_cuda_impl;
pub mod input_embedding;
pub mod lanes_host;
pub mod moe_contract;
pub mod native_admission;
pub mod native_host;
pub mod native_host_plan;
pub mod moe_geometry;
pub mod load_cache;
pub mod metal_attention;
pub mod metal_attention_source;
pub mod mapped_admission;
pub mod metal_control;
pub mod metal_draw;
pub mod metal_plan;
#[cfg(target_os = "macos")]
pub mod metal_storage;
pub mod metal_tfq6;
pub mod metal_tfq6_layout;
pub mod moe_quant;
pub mod ple_reference;
pub mod ple_contract;
pub mod profile;
pub mod mtp_config;
pub mod mtp_drafter;
pub mod mtp_fixture;
pub mod mtp_host;
pub mod node_capture;
pub mod node_trace;
pub mod rotary_table;
pub mod rounding_bound;
pub mod serve_context;
pub mod snapshot;
pub mod state;
pub mod state_layout;
pub mod qsa_norm_reference;
pub mod qsa_norm_contract;
pub mod qsa_scores_contract;
pub mod qsa_select_contract;
pub mod quant;
pub mod qwen4;
pub mod reader;
#[cfg(test)]
mod reader_fixture;
pub mod vulkan_gdn;
pub mod vulkan_hc;
pub mod vulkan_ple;
pub mod vulkan_project;
pub mod vulkan_qsa;
pub mod vulkan_storage;
pub mod vulkan_tfp6;
pub mod weight_only_cuda_impl;
pub mod weights;
pub mod exlr8_experts;
pub mod exlr8_host_values;
pub mod exlr8_pack;
pub mod exlr8_release;
pub mod exlr8_jobs_contract;
pub mod exlr8_runtime;
#[cfg(test)]
mod exlr8_inventory;
#[cfg(test)]
mod exlr8_selection;
mod exlr8_walks;
#[cfg(target_os = "macos")]
pub mod limits_sources;
#[cfg(target_os = "macos")]
pub mod metal_exlr8;
#[cfg(target_os = "macos")]
pub mod metal_experts;
#[cfg(target_os = "macos")]
pub mod metal_source_inventory;
#[cfg(target_os = "macos")]
pub mod metal_hc;
#[cfg(target_os = "macos")]
pub mod metal_ple;
#[cfg(test)]
mod exlr8_corruption;
