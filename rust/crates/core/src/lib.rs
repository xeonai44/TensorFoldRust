//! tensorfold-core: what loads before any GPU work: the checkpoint's safetensors, the
//! tokenizer, and the model's config files.
//!
//! Each module names the Zig source it ports. See docs/ZIG-TO-RUST-MAP.md for status.
//! The safetensors rules themselves live in their own crate,
//! `tensorfold-safetensors`, shared with the Metal-resident checkpoint.

// The Metal kernel modules of upstream's core (frags, moe_route, affine_mm)
// exist on macOS alone, like the metal crate they bind (upstream compiles
// them only into the native Metal registry).
#[cfg(target_os = "macos")]
pub mod audio;
pub mod dflash_affine;
pub mod act_ref;
pub mod affine_mm;
#[cfg(target_os = "macos")]
pub mod file_identity;
pub mod frags;
#[cfg(target_os = "macos")]
pub mod fence;
#[cfg(target_os = "macos")]
pub mod fsr_arena;
pub mod fsr_cache;
pub mod fsr_catalog;
pub mod fsr_commands;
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
pub mod hc;
pub mod hc_activation_metal_impl;
pub mod hc_pointwise;
pub mod hc_pointwise_metal_impl;
#[cfg(target_os = "macos")]
pub mod kv_ledger;
pub mod lane_projection;
#[cfg(target_os = "macos")]
pub mod modelopt;
pub mod load_budget;
pub mod mapped_tables;
pub mod moe_ref;
pub mod moe_route;
pub mod mxfp4;
#[cfg(target_os = "macos")]
pub mod norms_ref;
pub mod picture_tags;
pub mod qk_ref;
pub mod qmmw_source;
pub mod engine_slide;
pub mod benchmark_info;
pub mod embedding_vector;
pub mod qwen_vl_rope;
pub mod rank_auth;
pub mod rank_key;
pub mod restore;
pub mod row_cutover;
pub mod rows_chain;
pub mod rows_starts;
pub mod engine_decision;
pub mod hc_activation;
pub mod dense_ref;
pub mod cuda_pool_sizing;
pub mod engine_cache_plan;
pub mod page_disk_manifest;
pub mod checkpoint_names;
pub mod chunked_write;
pub mod frame_rounds;
pub mod gdn_prep_ref;
pub mod learned_plan;
pub mod embed_ref;
pub mod engine_witness;
pub mod exlr8_native_vectors;
pub mod exlr8_v4_vectors;
pub mod json_depth;
pub mod picture_normalize;
pub mod speech_guard;
pub mod startup_receipt;
pub mod tfq_ranges;
pub mod attention_ref;
pub mod kv_reclaim;
pub mod picture_identity;
pub mod image_rows;
pub mod prompt_cache_fork;
pub mod prompt_cache_repeat;
pub mod prompt_rules;
pub mod platform;
pub mod prompt_tail;
pub mod route_ref;
pub mod rows_over;
pub mod runtime_lora_target;
pub mod owned;
pub mod paced_read;
pub mod quant;
pub mod rope_config;
pub mod rope_freq;
pub mod rope_yarn;
#[cfg(target_os = "macos")]
pub mod checkpoint_config;
pub mod checkpoint_fixture;
pub mod checkpoint_metal;
#[cfg(target_os = "macos")]
pub mod row_projection;
#[cfg(target_os = "macos")]
pub mod simd_qmm;
#[cfg(target_os = "macos")]
pub mod deltanet_kernels;
pub mod stagger;
#[cfg(target_os = "macos")]
pub mod segments;

pub mod exl3_format;
pub mod ids_json;
pub mod keepalive;
pub mod recurrent_forks;
pub mod shared_kv;
pub mod npy;
pub mod checkpoint;
pub mod tfq3_format;
pub mod tfq3_row_signs;
pub mod shard_edit;
pub mod affine4;
pub mod affine4_host;
pub mod bf16_topk;
#[cfg(target_os = "macos")]
pub mod affine4_lane;
#[cfg(target_os = "macos")]
pub mod bf16_topk_gpu;
#[cfg(target_os = "macos")]
pub mod shared_attention;
#[cfg(target_os = "macos")]
pub mod draft_ops;
pub mod copy_index;
pub mod direct_io;
pub mod snapshot_file;
pub mod tree_slots;
pub mod weight_only;
pub mod weight_only_metal_impl;
pub mod wait_reason;
pub mod wyhash;
pub mod xxhash64;
pub mod draft_depth;
pub mod heat;
pub mod bf16_round;
pub mod config;
pub mod contract;
pub mod template;
pub mod test_rng;
pub mod tree_round;
#[cfg(target_os = "macos")]
pub mod tree_round_gpu;
#[cfg(target_os = "macos")]
pub mod tree_commit_gpu;
pub mod tokenizer;

pub use checkpoint::{Checkpoint, OpenError as CheckpointOpenError, TensorInfo};
pub use config::{ConfigError, ModelConfig};
pub use tensorfold_safetensors::{DType, SafeTensors, Tensor, MAX_RANK};
pub use template::{render_ids, ChatTemplate, RenderOptions, TemplateError};
pub use tokenizer::{Tokenizer, TokenizerError};
