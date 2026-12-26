//! GLM-5.3-Flash: the family crate — the config's exactly-pinned shape
//! and its qualification checks first (the engine, weights and checks
//! follow tranche by tranche).

pub mod cuda_mtp_chance;
pub mod cuda_mul1_oracle;
pub mod cuda_pair_layout;
pub mod cuda_decode_settings;
pub mod cuda_env;
pub mod cuda_kv8;
pub mod cuda_prompt_trace;
pub mod cuda_witness;
pub mod expiry;
pub mod gather;
pub mod pool_size;
pub mod prefill;
pub mod vision_names;
pub mod wide;
pub mod cuda_pages;
pub mod cuda_snapshot_layout;
pub mod cuda_latent;
pub mod cuda_capture;
pub mod cuda_glue;
pub mod cuda_mla;
pub mod cuda_mm;
pub mod cuda_b16;
pub mod cuda_proj;
pub mod cuda_sparse;
pub mod cuda_dsa_block;
pub mod cuda_share;
pub mod cuda_start;
pub mod prompt_images;
pub mod draw_dispatch;
pub mod draw_rule;
pub mod cuda_formats;
pub mod cuda_l2pf;
pub mod cuda_ranks;
pub mod cuda_shard;
pub mod cuda_exl3;
pub mod cuda_qpack;
pub mod cuda_shared_schedule;
pub mod cuda_warm_deadline;
pub mod config;
pub mod cuda_disk_image;
pub mod dsa_config;
pub mod dflash_candidates;
pub mod fit_candidates;
pub mod vision_config;
pub mod prompt_input;
pub mod glm_order;
pub mod tfq3_check;
pub mod ep_control;
pub mod learned_pair;
pub mod load_plan;
pub mod load_fit;
pub mod fit_reading;
pub mod round_prof;
pub mod affine;
pub mod metal_dflash_source;
pub mod cuda_mxfp8;
pub mod generated;
pub mod mirror;
#[cfg(test)]
pub(crate) mod test_checkpoint;
pub mod weights_fix;
// The Metal-bound layers (state; then weights, kernels, forward) are
// macOS-only, like the metal crate they bind.
#[cfg(target_os = "macos")]
pub mod attn_check;
#[cfg(target_os = "macos")]
pub mod checks;
#[cfg(target_os = "macos")]
pub mod ep;
#[cfg(target_os = "macos")]
pub mod forward;
#[cfg(target_os = "macos")]
pub mod kernels;
#[cfg(target_os = "macos")]
pub mod moe;
#[cfg(target_os = "macos")]
pub mod backend;
#[cfg(target_os = "macos")]
pub mod engine;
#[cfg(target_os = "macos")]
pub mod mtp;
#[cfg(target_os = "macos")]
pub mod plain_rounds;
#[cfg(target_os = "macos")]
pub mod prompt;
#[cfg(target_os = "macos")]
pub mod snapshot;
#[cfg(target_os = "macos")]
pub mod slots;
#[cfg(target_os = "macos")]
pub mod state;
#[cfg(target_os = "macos")]
pub mod weights;
pub mod snapshot_file;

pub use config::{Config, Kind, ATTN_SPAN, MAX_LAYERS};

#[cfg(test)]
mod family_root {
    //! The family root (upstream glm.zig, 28 lines): the module index plus
    //! its test aggregate — the family's modules and the core pieces its
    //! engine imports by name, compiled into the test binary. ep_control.zig
    //! (388) rides the two-Mac fabric (ep_control.rs, ported with the
    //! fake-transport tests); the single-Mac path is whole (ep.rs).

    use crate::config as _config;
    use crate::generated as _generated;
    use crate::learned_pair as _learned_pair;
    use crate::load_plan as _load_plan;
    use crate::mirror as _mirror;
    use crate::weights_fix as _weights_fix;
    // the core pieces the engine imports by name are Metal-bound upstream
    // too (the macos gates the core crate gates)
    #[cfg(target_os = "macos")]
    use tensorfold_core::{affine_mm as _affine_mm, hc as _hc, moe_route as _moe_route};

    #[cfg(target_os = "macos")]
    use crate::{ep as _ep, state as _state};

    /// The aggregate: one type touch per module (upstream's `_ = module`).
    #[test]
    fn the_family_root_aggregates() {
        let _ = _config::Config::default();
        #[cfg(target_os = "macos")]
        let _ = (
            std::any::type_name::<_affine_mm::Pipes>(),
            std::any::type_name::<_hc::Shape>(),
            std::any::type_name::<_moe_route::Ref<'_>>(),
        );
        let _ = (
            std::any::type_name::<_load_plan::Limit>(),
            std::any::type_name::<_mirror::Kind>(),
            std::any::type_name::<_generated::KernelDef>(),
            std::any::type_name::<_learned_pair::State>(),
            std::any::type_name::<_weights_fix::Fix>(),
        );
    }

    /// The Metal-bound modules (upstream's `_ = state; _ = ep; ...`;
    /// attn_check is tests-only — upstream's whole file is its tests).
    #[cfg(target_os = "macos")]
    #[test]
    fn the_family_root_names_the_metal_modules() {
        let _ = (
            std::any::type_name::<_state::State<'_>>(),
            std::any::type_name::<dyn _ep::Ep>(),
        );
    }
}
pub mod pool_move;
