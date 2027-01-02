//! tensorfold-inkling2: Inkling 2's host side.
//!
//! Port of `zig/src/families/inkling2`, module by module; see
//! docs/ZIG-TO-RUST-MAP.md for status.

pub mod attention_plan;
pub mod config;
pub mod plan;
pub mod metal_wave_plan;
pub mod prefill_warm;
pub mod attn;
pub mod attn_bound;
pub mod attn_order;
pub mod bf16_round;
pub mod loop_model;
pub mod dflash2_plan;
pub mod dflash2_probs;
pub mod cuda_dflash2_config;
pub mod dense_plan;
pub mod dflash2_fuse_plan;
pub mod experts_plan;
pub mod forward_final;
pub mod exl3_experts_plan;
pub mod glue_plan;
pub mod loop_plan;
pub mod prefill_steps;
pub mod prefill_rows;
pub mod gpu_tokens_policy;
pub mod reset_batch;
pub mod relbias_plan;
pub mod small_fuse_plan;
pub mod small_ops_plan;
pub mod tree_plan;
pub mod drafter_sidecar;
pub mod dflash2_tree;
pub mod dflash2_tree_coupled;
pub mod kept_state;
pub mod r#loop;
pub mod exl3_config;
pub mod exl3_pack;
pub mod exl3_loader;
#[cfg(test)]
mod v2_contract_test;
pub mod runtime_plan;
pub mod decode_depth;
pub mod prompt;
pub mod q8_pack;
pub mod dspark_kernels;
pub mod xpu_attention;
pub mod hip_device;
pub mod hip_snapshot;
pub mod names;
pub mod fp8_dense;
pub mod hip_engine;
pub mod hip_dense;
pub mod hip_logits;
pub mod hip_norms;
pub mod hip_conv;
pub mod hip_attention;
pub mod hip_loop;
pub mod hip_experts;
pub mod nvfp4_dense;
pub mod metal;
pub mod dense_units_plan;
pub mod hip_native;
pub mod vision;
pub mod ops;
pub mod dspark_ops;
pub mod dspark;
pub mod loop_round;
pub mod cuda_native;
pub mod modelopt;
pub mod weights;
pub mod hip_weights;
pub mod native_inkling2;
pub mod native_inkling2_exl3;
pub mod image;
pub mod experts;
pub mod proj_group;
pub mod dspark_fold;
pub mod dspark_head;
#[cfg(test)]
mod prefill_chunks_test;
#[cfg(test)]
mod attention_prep_fuse_test;
#[cfg(test)]
mod exl3_v3_test;
#[cfg(test)]
mod attn_oracle_test;
#[cfg(test)]
mod coupled_tree_walk;
#[cfg(test)]
mod plan_walks;
#[cfg(test)]
mod fp8_dense_config_walk;
pub mod loop_graphs;
pub mod loop_engine;
pub mod loop_backend;
pub mod dspark_lanes;
pub mod explain;
pub mod host_gpu;
pub mod host_profile;
pub mod mini_attention_plan;
pub mod stage_prof;
#[cfg(test)]
mod shared_kernels_test;
#[cfg(test)]
mod exl3_swiglu_rot_test;
#[cfg(test)]
mod dflash2_tree_gumbel_test;
#[cfg(test)]
mod prefill_host_walks;
#[cfg(test)]
mod kernel_parity_walks;
