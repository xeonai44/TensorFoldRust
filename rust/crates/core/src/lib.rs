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
pub mod attention_precision;
pub mod attention_range;
pub mod attention_ref;
pub mod atomic_file;
pub mod audio;
#[cfg(test)]
mod audit_ckpt_regressions_test;
#[cfg(test)]
mod kv_groups_walks;
pub mod wav;
pub mod benchmark_info;
#[cfg(target_os = "macos")]
pub mod checkpoint_config;
pub mod config_fields;
pub mod cache_budget;
pub mod cache_salt_key;
pub mod checkpoint_fixture;
pub mod checkpoint_metal;
pub mod checkpoint_names;
pub mod checkpoint_index;
pub mod checkpoint_identity;
pub mod runtime_sha256;
pub mod sha256_blocks;
pub mod checkpoint_weights;
pub mod chunked_write;
pub mod cuda_pool_sizing;
pub mod cuda_kv_pool;
pub mod cuda_kv_room;
pub mod cuda_kv_host;
pub mod cuda_ledger;
#[cfg(target_os = "macos")]
pub mod dfloat11_config;
#[cfg(target_os = "macos")]
pub mod checkpoint_coded;
#[cfg(test)]
mod checkpoint_coded_digest_test;
pub mod dfloat11_fixtures;
pub mod dfloat11;
pub mod day0_admit;
pub mod day0_loader;
pub mod deltanet_kernels;
pub mod dense_ref;
pub mod dflash_affine;
#[cfg(target_os = "macos")]
pub mod dflash_projection;
pub mod dflash_checkpoint;
#[cfg(all(test, unix))]
mod digest_fixture;
pub mod digest_key;
pub mod digest_lock;
pub mod digest_cache;
pub mod disk_identity;
pub mod embed_ref;
pub mod embedding_vector;
pub mod engine_admission;
pub mod engine_cache_plan;
pub mod engine_decision;
pub mod engine_slide;
pub mod engine_witness;
pub mod exlr8_native_vectors;
pub mod exlr8_release;
pub mod exl3_prepare;
pub mod exlr8_codebooks;
pub mod exlr8_contract_cases;
pub mod exlr8_codec;
pub mod exlr8_experts;
pub mod exlr8_layer;
pub mod exlr8_fixture;
pub mod exlr8_layer_fixture;
pub mod exlr8_job;
pub mod exlr8_dense;
pub mod exlr8_dense_decode;
pub mod exlr8_dense_files;
#[cfg(target_os = "macos")]
pub mod exlr8_dense_gpu;
pub mod exlr8_descriptions;
pub mod exlr8_dump;
pub mod exlr8_profile_file;
pub mod exlr8_shapes;
pub mod exlr8_slices;
pub mod exlr8_profiles;
pub mod exlr8_qheal;
pub mod exlr8_manifest;
pub mod exlr8_metadata;
pub mod exlr8_native;
pub mod exlr8_node;
pub mod exlr8_pack;
#[cfg(target_os = "macos")]
pub mod exlr8_prompt;
pub mod exlr8_unit_decode;
pub mod exlr8_v4_vectors;
#[cfg(target_os = "macos")]
pub mod fence;
pub mod environment;
pub mod environment_flags;
pub mod environment_read;
pub mod environment_rules;
pub mod environment_valid_cases;
pub mod environment_words;
#[cfg(test)]
mod environment_host_walks;
#[cfg(test)]
mod rank_auth_host_walks;
#[cfg(target_os = "macos")]
pub mod file_identity;
#[cfg(target_os = "macos")]
pub mod frags;
pub mod frame_rounds;
pub mod fsr_arena;
pub mod fsr_cache;
pub mod fsr_catalog;
pub mod fsr_commands;
pub mod engine_status;
pub mod gguf;
pub mod gguf_repack;
pub mod gguf_repack_blocks;
pub mod gguf_repack_ref;
pub mod cpu_weights;
#[cfg(test)]
pub mod gguf_repack_test;
pub mod gguf_tensor;
#[cfg(test)]
pub mod gguf_test;
#[cfg(test)]
pub mod gguf_test_fixture;
pub mod gguf_value;
pub mod gguf_views;
pub mod glp_container;
#[cfg(test)]
mod glp_container_test;
pub mod glp;
pub mod freeset;
pub mod gpu_memory;
pub mod handover_copy;
pub mod handover_bundle;
pub mod hybrid_offload;
pub mod index_rows;
pub mod memory_api;
pub mod memory_policy;
pub mod memory_pressure;
pub mod memory_pressure_linux;
#[cfg(unix)]
pub mod folder_lock;
pub mod myelin;
pub mod myelin_api;
pub mod nvfp4;
pub mod nvfp4_csf32;
pub mod nvfp4_csf;
pub mod ocr_html;
pub mod tfvideo;
pub mod nvfp4_store;
pub mod nvfp4_slice;
pub mod nvfp4_rows;
pub mod nvfp4_round;
pub mod rows_peak_allocator;
pub mod rows_image;
pub mod save_guard;
pub mod tfq5_vectors;
pub mod train_mode;
pub mod runtime_lora_config;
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
pub mod gpu_profile;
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
pub mod joint_schema;
pub mod json_depth;
pub mod kv_groups;
pub mod kv_ledger;
pub mod kv_reclaim;
pub mod kv_pool;
pub mod kv_prompts;
pub mod kv_pool_retire;
pub mod kv_tier;
pub mod kv_window;
pub mod l2_ref;
pub mod metal_kv_pages;
#[cfg(target_os = "macos")]
pub mod lane_compile;
#[cfg(target_os = "macos")]
pub mod lane_projection;
#[cfg(target_os = "macos")]
pub mod lane_projection_myelin;
pub mod learned_plan;
pub mod load_budget;
pub mod mapped_tables;
pub mod modelopt;
pub use crate::modelopt_part as part;
pub mod modelopt_part;
#[cfg(test)]
mod modelopt_walks;
#[cfg(test)]
mod keepalive_probe_test;
pub mod moe_ref;
#[cfg(target_os = "macos")]
pub mod moe_route;
pub mod mxfp4;
pub mod mapped_rows;
pub mod norms_ref;
#[cfg(target_os = "macos")]
pub mod owned;
#[cfg(target_os = "macos")]
pub mod paced_read;
pub mod page_disk_manifest;
pub mod persistence_policy;
pub mod parked_pages;
pub mod slide_adapter;
pub mod picture;
pub mod picture_codec;
pub mod picture_identity;
pub mod picture_normalize;
pub mod picture_patches;
pub mod picture_png;
pub mod picture_resample;
pub mod picture_tags;
pub mod platform;
pub mod profile;
pub mod prompt_cache_fork;
pub mod prompt_cache_repeat;
pub mod prompt_rules;
pub mod prompt_tail;
pub mod prompt_cache_note;
pub mod prompt_radix;
pub mod why;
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
pub mod rows_file;
pub mod rows_io;
pub mod rows_write_sync;
pub mod rows_over;
pub mod rows_starts;
pub mod rows_second_sight;
pub mod rows_read_cache;
pub mod runtime_lora_target;
pub mod runtime_lora_identity;
pub mod runtime_lora_overlay;
pub mod runtime_lora;
pub mod lora_merge;
pub mod lora_quant;
pub mod lora_shards;
pub mod lora_plan;
pub mod lora_gate;
pub mod lora_merge_dir;

#[cfg(test)]
pub(crate) mod lora_fixture;
#[cfg(test)]
mod lora_merge_dir_test;
#[cfg(test)]
mod lora_fold_test;
#[cfg(test)]
mod lora_vectors_test;
#[cfg(test)]
mod checkpoint_security_test;
#[cfg(all(test, target_os = "macos"))]
mod fsr_components_test;
#[cfg(test)]
mod nvfp4_fixture_test;
#[cfg(test)]
mod lora_gate_test;
#[cfg(test)]
mod lora_quantizer_test;
#[cfg(test)]
mod tfq_tp_test;
#[cfg(test)]
mod tfq3_arith_oracle_test;
#[cfg(test)]
pub mod runtime_lora_test;
#[cfg(target_os = "macos")]
pub mod segments;
#[cfg(target_os = "macos")]
pub mod simd_qmm;
pub mod session_format;
pub mod session_lanes;
pub mod session_disk;
pub mod session_disk_charge;
#[cfg(test)]
mod session_disk_test;
pub mod session_disk_pages;
pub mod session_pagestore;
pub mod session_pool;
pub mod session_reconcile;
pub mod session_jobs;
pub mod session_prefix;
pub mod session_radix;
pub mod session_store;
pub mod speech_guard;
pub mod stagger;
pub mod startup_receipt;
pub mod tfq_ranges;
pub mod tfq_tp;

pub mod affine4;
pub mod affine4_host;
pub mod affine4_fold;
#[cfg(target_os = "macos")]
pub mod affine4_lane;
pub mod bf16_round;
pub mod bf16_topk;
#[cfg(target_os = "macos")]
pub mod bf16_topk_gpu;
pub mod checkpoint;
pub mod checkpoint_cache;
pub mod checkpoint_drop;
pub mod checkpoint_file_cache;
pub mod config;
pub mod contract;
pub mod copy_index;
pub mod credential;
pub mod direct_io;
pub mod direct_gather;
pub mod checkpoint_direct;
pub mod disk_namespace;
pub mod draft_depth;
#[cfg(target_os = "macos")]
pub mod draft_ops;
pub mod drafter_layout;
pub mod drafter_published;
pub mod drafter_release;
pub mod dspine;
pub mod eaq_container;
pub mod exl3_format;
#[cfg(target_os = "macos")]
pub mod pair_rows_layout;
#[cfg(target_os = "macos")]
pub mod block_rows;
#[cfg(target_os = "macos")]
pub mod row_glue;
#[cfg(target_os = "macos")]
pub mod nvfp4_round_metal;
#[cfg(target_os = "macos")]
pub mod grammar_mask;
#[cfg(target_os = "macos")]
pub mod moe_sigmoid;
#[cfg(target_os = "macos")]
pub mod binned_projection;
#[cfg(target_os = "macos")]
pub mod qk_projection;
#[cfg(target_os = "macos")]
pub mod simd_qmm_bits;
#[cfg(target_os = "macos")]
pub mod tile_qmm;
#[cfg(target_os = "macos")]
pub mod exlr8_projection;
#[cfg(target_os = "macos")]
pub mod pair_rows_loopback;
pub mod explain;
pub mod load_ledger;
pub mod exl3_load;
pub mod exl3_layout;
pub mod exl3_projection_decode;
#[cfg(target_os = "macos")]
pub mod exl3_gate_up;
#[cfg(target_os = "macos")]
pub mod exl3_metal_load;
pub mod harmony_text;
#[cfg(target_os = "macos")]
pub mod exl3_projection;
#[cfg(target_os = "macos")]
pub mod exl3_projection_units;
pub mod exl3_projection_row_ref;
pub mod heat;
pub mod ids_json;
pub mod keepalive;
pub mod npy;
pub mod recurrent_forks;
pub mod recurrent_workspace;
pub mod shard_edit;
#[cfg(target_os = "macos")]
pub mod shared_attention;
pub mod shared_kv;
pub mod snapshot_file;
pub mod template;
pub mod test_rng;
pub mod tfq3_format;
pub mod tfq4_format;
pub mod tfq6_format;
pub mod tfq6_moe_layout;
pub mod torch_zip;
pub mod torch_pth;
pub mod tfq5_format;
#[cfg(test)]
pub mod chunked_write_test_file;
#[cfg(test)]
pub mod tfq5_fixtures;
pub mod tfq5_mixed;
#[cfg(target_os = "macos")]
pub mod tfq5_metal;
#[cfg(target_os = "macos")]
pub mod tfq5_metal_store;
pub mod tfq5_tables;
pub mod tfq3_row_signs;
pub mod tokenizer;
pub mod tokenizer_qwen2_slow;
pub mod tuning;
pub mod tune_catalog;
pub mod tune_profile;
pub mod tune_runner;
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
pub use sha2;
pub mod weights_witness;
pub mod wyhash;
pub mod xxhash64;

pub use checkpoint::{Checkpoint, OpenError as CheckpointOpenError, TensorInfo};
pub use config::{ConfigError, ModelConfig};
pub use template::{ChatTemplate, RenderOptions, TemplateError, render_ids};
pub use tensorfold_safetensors::{DType, MAX_RANK, SafeTensors, Tensor};
/// The safetensors header reader as the server's model view uses it
/// (upstream `@import("core").safetensors`).
pub use tensorfold_safetensors as safetensors;
pub use tokenizer::{Tokenizer, TokenizerError};
pub mod proposal_vocab;
pub mod proposal_legacy;
pub mod tfq_tp_mixed;
pub mod tfq_tp_shards;
pub mod proposal_rows;
pub mod proposal_row_storage;
pub mod checkpoint_prefetch;
pub mod checkpoint_read_ahead;
pub mod pipeline_registry;
pub mod sparse_index;
pub mod sparse_topology;
pub mod state_walk;
pub mod benchmark_group;
#[cfg(test)]
mod kv_tier_digest_walks;

pub mod accel;
