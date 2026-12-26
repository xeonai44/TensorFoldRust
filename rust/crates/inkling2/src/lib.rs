//! tensorfold-inkling2: Inkling 2's host side.
//!
//! Port of `zig/src/families/inkling2`, module by module; see
//! docs/ZIG-TO-RUST-MAP.md for status.

pub mod config;
pub mod plan;
pub mod prefill_warm;
pub mod attn;
pub mod attn_bound;
pub mod attn_order;
pub mod bf16_round;
pub mod loop_model;
pub mod dflash2_plan;
pub mod dense_plan;
pub mod dflash2_fuse_plan;
pub mod experts_plan;
pub mod forward_final;
pub mod exl3_experts_plan;
pub mod glue_plan;
pub mod loop_plan;
pub mod prefill_steps;
pub mod prefill_rows;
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
pub mod hip_native;
pub mod modelopt;
pub mod weights;
pub mod hip_weights;
pub mod native_inkling2;
pub mod native_inkling2_exl3;
