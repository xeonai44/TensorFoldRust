//! FlashNext (model_type qwen4_exp): the family's foundation.
//!
//! Port of `zig/src/families/flashnext` — grown tranche by tranche. This
//! tranche: the affine specs, the config's declarations, the index
//! admission, and the load check (upstream's load_admission).

pub mod affine;
pub mod attn2;
pub mod backend;
pub mod batch_costs;
pub mod checkpoint_cache;
pub mod engine_generate;
pub mod follow;
pub mod fsr_ple_read;
pub mod fused_split;
pub mod gate;
pub mod geometry;
pub mod grammar;
pub mod gx;
pub mod gx_mb2;
pub mod host_sample;
pub mod lone_stream;
pub mod penalties;
pub mod ple_scale;
pub mod readout_fused;
#[cfg(target_os = "macos")]
pub mod ane_contract_math;
pub mod ane_policy;
pub mod batch_meta;
#[cfg(test)]
mod batch_meta_walks;
pub mod batch_budget;
pub mod cache_budget_auto;
pub mod call_log;
pub mod generated_sources;
pub mod tfq3_check;
pub mod tfq3_files;
pub mod tp_settings;
pub mod hip_cache;
pub mod hip_checkpoint;
pub mod hip_engine_choice;
pub mod hip_facts;
pub mod hip_gdn;
pub mod hip_load;
pub mod hip_model;
pub mod hip_snapshot;
pub mod hip_native;
pub mod hip_ngram;
pub mod hip_plan;
pub mod hip_tables;
pub mod hip_tensors;
pub mod hip_worker;
// The runner binds the Metal host, macOS alone.
pub mod config;
pub mod constraint_state;
pub mod constraint_run;
pub mod cuda_config;
pub mod cuda_graph_tail;
pub mod cuda_kv_arena;
pub mod cuda_kv_lanes;
pub mod cuda_modelopt_experts;
pub mod cuda_modelopt_threads;
pub mod cuda_projection_load;
pub mod cuda_widths;
pub mod cuda_zero_slice;
pub mod cuda_window_graph;
pub mod cuda_prompt_wt;
pub mod cuda_pocket_host;
pub mod cuda_head;
pub mod cuda_heads;
pub mod cuda_pages;
pub mod cuda_scratch_sizes;
pub mod cuda_seq_bytes;
pub mod cuda_host;
pub mod cuda_carve;
pub mod cuda_chunk;
pub mod cuda_prompt;
pub mod cuda_seq_parts;
pub mod cuda_gradient_gate;
pub mod cuda_hc;
pub mod cuda_mtp;
pub mod cuda_mtp_draw;
pub mod cuda_mtp_plan;
pub mod cuda_norms;
pub mod cuda_ple_fp8;
pub mod cuda_ple_gather;
pub mod cuda_ple_gather_lanes;
pub mod cuda_ple_ahead;
pub mod cuda_qmm;
pub mod cuda_mtp_bytes;
pub mod cuda_score;
pub mod cuda_rank_media;
pub mod cuda_rank_wire;
pub mod cuda_dense_split;
pub mod cuda_rank_memory;
pub mod cuda_rank_verify;
pub mod heads_cut;
#[cfg(target_os = "macos")]
pub mod dense;
pub mod drafts;
pub mod drafts_cost;
pub mod tp_seq;
pub mod tp_source;
pub mod verdict;
pub mod xpu_shape;
pub mod cuda_draft_affine;
pub mod cuda_draft_draw;
pub mod host_pages;
pub mod host_pool;
#[cfg(target_os = "macos")]
pub mod engine;
pub mod env_validate;
#[cfg(target_os = "macos")]
pub mod engine_warm;
#[cfg(target_os = "macos")]
pub mod engine_widths;
pub mod forward_graph;
#[cfg(target_os = "macos")]
pub mod experts4;
pub mod fsr_buffer;
pub mod fsr_prompt_source;
pub mod fsr_source;
pub mod fsr_xnew_source;
#[cfg(target_os = "macos")]
pub mod gdn;
pub mod gdn_source;
pub mod geometry_source;
pub mod gx_shared;
pub mod slots;
pub mod hybrid_hc_sources;
pub mod hybrid_ple_source;
pub mod hybrid_sources;
pub mod index;
pub mod living;
#[cfg(target_os = "macos")]
pub mod lane_w;
#[cfg(target_os = "macos")]
pub mod admission_host;
#[cfg(target_os = "macos")]
pub mod load_admission;
pub mod load_prefix;
pub mod replay_expert_source;
pub mod replay_glue_source;
pub mod load_memory;
pub mod load_weights;
#[cfg(target_os = "macos")]
pub mod marks;
pub mod ngram_geometry;
pub mod pack;
pub mod pack_cache;
pub mod pack_io;
pub mod pack_lane;
pub mod pack_raw;
pub mod pack_route;
pub mod pack_source_binding;
pub mod pack_widen;
pub mod prefill;
pub mod prefill_driver;
#[cfg(test)]
mod prefill_host_walks;
#[cfg(test)]
mod cleanup_host_walks;
pub mod prefill_metal_host;
#[cfg(target_os = "macos")]
pub mod prompt;
pub mod prompt_memory;
pub mod proposal_table;
#[cfg(target_os = "macos")]
pub mod prompt_index_source;
#[cfg(target_os = "macos")]
pub mod prompt_w;
pub mod replay;
pub mod replay_hc_source;
pub mod roles_gen;
pub mod rotary_cache;
pub mod rotary_config;
pub mod round_times;
#[cfg(target_os = "macos")]
pub mod rotary_accuracy;
#[cfg(target_os = "macos")]
pub mod rotary_domain;
#[cfg(target_os = "macos")]
pub mod rotary_interval;
pub mod rows_hc;
pub mod rows_w;
#[cfg(target_os = "macos")]
pub mod rotary_fixture;
#[cfg(target_os = "macos")]
pub mod scale_index;
pub mod scale_pairs;
pub mod shape;
pub mod shape_edit;
pub mod shape_sources;
pub mod shape_roles;
#[cfg(target_os = "macos")]
pub mod snapshot;
pub mod sources;
pub mod spec;
pub mod tp_job;
pub mod tp_poll;
pub mod tp_sync_stats;
pub mod vision_memory;
pub mod vis_prompt;
pub mod weights;
#[cfg(target_os = "macos")]
pub mod variants;
pub mod widths;
#[cfg(target_os = "macos")]
pub mod window_config;

pub mod fsr_layout;
pub mod replay_buffers;
pub mod session;
pub mod rows_load;
pub mod sample;
pub mod session_binding;
pub mod think;
pub mod think_check;
pub mod tp;
pub mod tp_host_wait;
pub mod tp_sync_exchange;
pub mod fsr_storage;
pub mod cuda_ple_reader;
pub mod tree;
pub mod vision_bounds;
pub mod vision_contract;
pub mod xpu_engine;
pub mod xpu_host_cache;
pub mod xpu_ple;
pub mod xpu_weights;

/// The host clock in mach ticks (upstream's `std.c.mach_absolute_time`;
/// Apple CPUs tick at 24 MHz — 125/3 ns a tick). A zero stub off macOS.
pub(crate) fn engine_mach_now() -> u64 {
    #[cfg(target_os = "macos")]
    {
        #[allow(deprecated)]
        unsafe {
            libc::mach_absolute_time()
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        0
    }
}

#[cfg(test)]
mod prefill_eos_walk;
