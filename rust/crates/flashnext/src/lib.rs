//! FlashNext (model_type qwen4_exp): the family's foundation.
//!
//! Port of `zig/src/families/flashnext` — grown tranche by tranche. This
//! tranche: the affine specs, the config's declarations, the index
//! admission, and the load check (upstream's load_admission).

pub mod affine;
pub mod ane_contract_math;
pub mod ane_policy;
pub mod batch_meta;
pub mod call_log;
pub mod generated_sources;
pub mod tfq3_check;
pub mod tfq3_files;
pub mod tp_settings;
// The runner binds the Metal host, macOS alone.
pub mod config;
pub mod cuda_gradient_gate;
pub mod cuda_mtp_plan;
pub mod cuda_norms;
#[cfg(target_os = "macos")]
pub mod dense;
pub mod drafts;
pub mod drafts_cost;
pub mod tp_seq;
pub mod tp_source;
pub mod verdict;
pub mod xpu_shape;
pub mod cuda_draft_affine;
pub mod host_pages;
pub mod host_pool;
#[cfg(target_os = "macos")]
pub mod engine;
pub mod env_validate;
pub mod engine_warm;
pub mod engine_widths;
pub mod forward_graph;
pub mod experts4;
pub mod fsr_buffer;
pub mod fsr_prompt_source;
pub mod fsr_source;
pub mod fsr_xnew_source;
#[cfg(target_os = "macos")]
pub mod gdn;
pub mod gdn_source;
pub mod geometry_source;
pub mod hybrid_hc_sources;
pub mod hybrid_ple_source;
pub mod hybrid_sources;
pub mod index;
pub mod lane_w;
pub mod load_admission;
pub mod load_prefix;
pub mod replay_expert_source;
pub mod replay_glue_source;
pub mod load_weights;
#[cfg(target_os = "macos")]
pub mod marks;
pub mod ngram_geometry;
pub mod pack;
pub mod pack_io;
pub mod pack_lane;
pub mod pack_raw;
pub mod pack_source_binding;
pub mod pack_widen;
#[cfg(target_os = "macos")]
pub mod prompt;
pub mod proposal_table;
#[cfg(target_os = "macos")]
pub mod prompt_index_source;
pub mod prompt_w;
pub mod replay;
pub mod replay_hc_source;
pub mod roles_gen;
pub mod rotary_config;
pub mod rotary_domain;
pub mod rows_w;
pub mod rotary_fixture;
pub mod scale_index;
pub mod scale_pairs;
pub mod shape;
pub mod shape_edit;
#[cfg(target_os = "macos")]
pub mod snapshot;
pub mod sources;
pub mod spec;
pub mod tp_job;
pub mod tp_poll;
pub mod tp_sync_stats;
pub mod vision_memory;
pub mod weights;
pub mod variants;
pub mod widths;
pub mod window_config;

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
