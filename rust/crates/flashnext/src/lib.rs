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
pub mod tp_settings;
pub mod tfq3_check;
pub mod tfq3_files;
// The runner binds the Metal host, macOS alone.
#[cfg(target_os = "macos")]
pub mod dense;
#[cfg(target_os = "macos")]
pub mod gdn;
pub mod geometry_source;
pub mod hybrid_hc_sources;
pub mod hybrid_sources;
pub mod hybrid_ple_source;
pub mod cuda_gradient_gate;
pub mod cuda_norms;
pub mod forward_graph;
pub mod fsr_source;
pub mod fsr_prompt_source;
pub mod fsr_xnew_source;
pub mod fsr_buffer;
pub mod gdn_source;
pub mod load_prefix;
pub mod proposal_table;
pub mod pack_source_binding;
pub mod rotary_config;
pub mod cuda_mtp_plan;
pub mod rotary_domain;
pub mod rotary_fixture;
pub mod scale_pairs;
pub mod shape_edit;
pub mod spec;
pub mod tp_job;
pub mod tp_poll;
pub mod tp_sync_stats;
pub mod vision_memory;
#[cfg(target_os = "macos")]
pub mod engine;
pub mod engine_widths;
#[cfg(target_os = "macos")]
pub mod marks;
pub mod ngram_geometry;
#[cfg(target_os = "macos")]
pub mod prompt;
#[cfg(target_os = "macos")]
pub mod snapshot;
#[cfg(target_os = "macos")]
pub mod replay;
pub mod replay_hc_source;
pub mod pack_io;
pub mod pack;
pub mod pack_widen;
pub mod pack_raw;
pub mod roles_gen;
pub mod sources;
pub mod weights;
pub mod window_config;
pub mod shape;
pub mod config;
pub mod index;
pub mod load_admission;
pub mod load_weights;

/// The host clock in mach ticks (upstream's `std.c.mach_absolute_time`;
/// Apple CPUs tick at 24 MHz — 125/3 ns a tick). A zero stub off macOS.
pub(crate) fn engine_mach_now() -> u64 {
    #[cfg(target_os = "macos")]
    {
        #[allow(deprecated)]
        unsafe { libc::mach_absolute_time() }
    }
    #[cfg(not(target_os = "macos"))]
    {
        0
    }
}
