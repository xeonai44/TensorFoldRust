//! tensorfold-core: what loads before any GPU work: the checkpoint's safetensors, the
//! tokenizer, and the model's config files.
//!
//! Each module names the Zig source it ports. See docs/ZIG-TO-RUST-MAP.md for status.
//! The safetensors rules themselves live in their own crate,
//! `tensorfold-safetensors`, shared with the Metal-resident checkpoint.

// The Metal kernel modules of upstream's core (frags, moe_route, affine_mm)
// exist on macOS alone, like the metal crate they bind (upstream compiles
// them only into the native Metal registry).
pub mod act_ref;
#[cfg(target_os = "macos")]
pub mod affine_mm;
pub mod attention_ref;
#[cfg(target_os = "macos")]
pub mod audio;
pub mod benchmark_info;
#[cfg(target_os = "macos")]
pub mod checkpoint_config;
pub mod checkpoint_fixture;
pub mod checkpoint_metal;
pub mod checkpoint_names;
pub mod chunked_write;
pub mod cuda_pool_sizing;
#[cfg(target_os = "macos")]
pub mod deltanet_kernels;
pub mod dense_ref;
pub mod dflash_affine;
pub mod embed_ref;
pub mod embedding_vector;
pub mod engine_cache_plan;
pub mod engine_decision;
pub mod engine_slide;
pub mod engine_witness;
pub mod exlr8_native_vectors;
pub mod exlr8_v4_vectors;
#[cfg(target_os = "macos")]
pub mod fence;
#[cfg(target_os = "macos")]
pub mod file_identity;
#[cfg(target_os = "macos")]
pub mod frags;
pub mod frame_rounds;
pub mod fsr_arena;
pub mod fsr_cache;
pub mod fsr_catalog;
pub mod fsr_commands;
#[cfg(target_os = "macos")]
pub mod fsr_commands_metal;
#[cfg(target_os = "macos")]
pub mod fsr_file;
#[cfg(target_os = "macos")]
pub mod fsr_io_macos;
#[cfg(target_os = "macos")]
pub mod fsr_plan;
pub mod fsr_read_ahead;
pub mod fsr_reader;
pub mod fsr_rows;
pub mod fsr_trace;
pub mod gdn_prep_ref;
#[cfg(target_os = "macos")]
pub mod hc;
pub mod hc_activation;
#[cfg(target_os = "macos")]
pub mod hc_activation_metal_impl;
pub mod hc_pointwise;
#[cfg(target_os = "macos")]
pub mod hc_pointwise_metal_impl;
pub mod image_rows;
pub mod json_depth;
pub mod kv_groups;
#[cfg(target_os = "macos")]
pub mod kv_ledger;
pub mod kv_reclaim;
#[cfg(target_os = "macos")]
pub mod lane_projection;
pub mod learned_plan;
pub mod load_budget;
pub mod mapped_tables;
pub mod modelopt;
pub mod moe_ref;
#[cfg(target_os = "macos")]
pub mod moe_route;
pub mod mxfp4;
pub mod norms_ref;
#[cfg(target_os = "macos")]
pub mod owned;
#[cfg(target_os = "macos")]
pub mod paced_read;
pub mod page_disk_manifest;
pub mod picture_identity;
pub mod picture_normalize;
pub mod picture_tags;
pub mod platform;
pub mod profile;
pub mod prompt_cache_fork;
pub mod prompt_cache_repeat;
pub mod prompt_rules;
pub mod prompt_tail;
pub mod qk_ref;
pub mod qmmw_source;
pub mod quant;
pub mod qwen_vl_rope;
pub mod qwen35_layers;
pub mod qwen35_rules;
pub mod rank_auth;
pub mod rank_key;
pub mod restore;
pub mod rope_config;
pub mod rope_freq;
pub mod rope_yarn;
pub mod route_ref;
pub mod row_cutover;
#[cfg(target_os = "macos")]
pub mod row_projection;
pub mod rows_chain;
pub mod rows_over;
pub mod rows_starts;
pub mod runtime_lora_target;
#[cfg(target_os = "macos")]
pub mod segments;
#[cfg(target_os = "macos")]
pub mod simd_qmm;
pub mod speech_guard;
pub mod stagger;
pub mod startup_receipt;
pub mod tfq_ranges;

pub mod affine4;
pub mod affine4_host;
#[cfg(target_os = "macos")]
pub mod affine4_lane;
pub mod bf16_round;
pub mod bf16_topk;
#[cfg(target_os = "macos")]
pub mod bf16_topk_gpu;
pub mod checkpoint;
pub mod config;
pub mod contract;
pub mod copy_index;
pub mod direct_io;
pub mod draft_depth;
#[cfg(target_os = "macos")]
pub mod draft_ops;
pub mod exl3_format;
pub mod heat;
pub mod ids_json;
pub mod keepalive;
pub mod npy;
pub mod recurrent_forks;
pub mod shard_edit;
#[cfg(target_os = "macos")]
pub mod shared_attention;
pub mod shared_kv;
pub mod snapshot_file;
pub mod template;
pub mod test_rng;
pub mod tfq3_format;
pub mod tfq3_row_signs;
pub mod tokenizer;
#[cfg(target_os = "macos")]
pub mod tree_commit_gpu;
pub mod tree_round;
#[cfg(target_os = "macos")]
pub mod tree_round_gpu;
pub mod tree_slots;
pub mod wait_reason;
pub mod weight_only;
#[cfg(target_os = "macos")]
pub mod weight_only_metal_impl;
pub mod wyhash;
pub mod xxhash64;

pub use checkpoint::{Checkpoint, OpenError as CheckpointOpenError, TensorInfo};
pub use config::{ConfigError, ModelConfig};
pub use template::{ChatTemplate, RenderOptions, TemplateError, render_ids};
pub use tensorfold_safetensors::{DType, MAX_RANK, SafeTensors, Tensor};
pub use tokenizer::{Tokenizer, TokenizerError};
