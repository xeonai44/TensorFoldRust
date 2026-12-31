//! tensorfold-hy4flash: Hy4-flash's host side.
//!
//! Port of `zig/src/families/hy4_flash`, module by module; see
//! docs/ZIG-TO-RUST-MAP.md for status.

pub mod attention_slots;
pub mod bf16_rows;
pub mod config;
pub mod cuda_exl3_linear;
pub mod dfly2_inputs;
pub mod dfly_config;
pub mod engram;
pub mod engram_rows;
pub mod engram_trellis;
pub mod exl3_weights;
pub mod forward;
pub mod fp8_batch;
pub mod fp8_cache;
pub mod fp8_config;
pub mod fp8_disk;
pub mod fp8_engram;
pub mod fp8_engram_hash;
pub mod fp8_engram_pack;
pub mod fp8_head;
pub mod fp8_logprobs;
pub mod fp8_media;
pub mod fp8_memory;
pub mod fp8_pages;
pub mod fp8_sample;
pub mod fp8_snap;
pub mod fp8_tp;
pub mod fp8_vision;
pub mod fp8_backend;
pub mod fp8_dfly;
pub mod fp8_dfly_run;
pub mod fp8_engram_nvme;
pub mod fp8_engram_reader;
pub mod fp8_follower;
pub mod fp8_forward;
pub mod fp8_index;
pub mod fp8_index_weights;
pub mod fp8_layer;
pub mod fp8_layer_virtual;
pub mod fp8_mla;
pub mod fp8_mla_weights;
pub mod fp8_mlp;
pub mod fp8_model;
pub mod fp8_native;
pub mod fp8_partition;
pub mod fp8_prof;
pub mod fp8_root;
pub mod fp8_map;
pub mod fp8_map_nvfp4;
pub mod fp8_text_partition;
pub mod fp8_weights;
pub mod fp8_weights_nvfp4;
pub mod ihc;
pub mod index_groups;
pub mod index_recall;
pub mod loader;
pub mod mla_attention;
pub mod mla_weights;
pub mod model_weights;
pub mod nvfp4_weights;
pub mod rank_weights;
pub mod rope;
pub mod route_window;
pub mod serve_snapshot_layout;
pub mod vision_config;

#[cfg(test)]
mod fp8_map_tests;
#[cfg(test)]
mod host_tests;
