//! Dense Qwen text configuration and checkpoint contracts. GPU forward
//! pieces follow separately.
//!
//! Port of `zig/src/families/qwen27/config.zig` (304 lines) — the qwen27
//! family's foundation: the text shapes, the layer schedule (explicit
//! layer_types or the full-attention interval), the rotary metadata, and
//! the ordered checkpoint EOS ids merged from config and generation_config.
//! The tests ride upstream's own fixture and edits.

pub mod prompt_marks;
pub mod submission;
pub mod prompt_tail;
pub mod attention_prepare;
pub mod yarn;
pub mod quant_source;
pub mod loop_affine;
pub mod sn_mtp_scratch;
pub mod prompt_memory;
pub mod gpu_draw;
pub mod geometry;
pub mod idle_release;
pub mod attention_input;
pub mod startup_line;
pub mod mtp_flags;
pub mod mtp_pick;
pub mod mtp_widths;
pub mod landing;
pub mod affine;
pub mod widths;
pub mod gguf_names;
pub mod gguf_config;
pub mod gguf;
#[cfg(test)]
pub mod gguf_fixture;
pub mod image_rows;
pub mod kv_slots;
pub mod partial_tap;
pub mod loop_host;
pub mod sn_mtp;
pub mod attention;
#[cfg(target_os = "macos")]
pub mod attention_plan;
#[cfg(target_os = "macos")]
pub mod attention_plan_masks;
#[cfg(target_os = "macos")]
pub mod attention_memory;
#[cfg(test)]
mod attention_wide_walks;
#[cfg(target_os = "macos")]
pub mod attention_join;
pub mod cache_fit;
pub mod share_fit;
pub mod qwen27_resume;
pub mod qwen27_served;
#[cfg(target_os = "macos")]
pub mod qwen27_witness;
pub mod checkpoint;
pub mod disk;
pub mod config;
pub mod projection;
pub mod prompt_glue;
pub mod prompt_gpu;
pub mod prompt_state;
pub mod prompt_taps;
pub mod qwen_vl;
pub mod prompt_state_gpu;
pub mod quant_gpu;
pub mod runtime_sources;
pub mod decode_round;
pub mod flight_fallback;
pub mod dflash;
#[cfg(target_os = "macos")]
pub use dflash::lanes_backend;
pub mod gdn_contract;
pub mod gdn_hook;
pub mod gdn_pool_gpu;
pub mod gdn;
pub mod gdn_plan;
#[cfg(test)]
mod gdn_schedule_walks;
pub mod glue;
pub mod glue_abi;
pub mod host;
pub mod model;
pub mod forward;
pub mod gpu_frame;
pub mod gpu_frame_layout;
pub mod glue_gpu;
pub mod gpu_weights;
pub mod round_plan;
pub mod snapshot;
pub mod session;
pub mod session_blocks;
pub mod simd_attention;
pub mod taps;
pub mod tap_ring;
pub mod state;
pub mod qwen_cuda_dequant;
pub mod qwen_cuda_weights;
pub mod qwen_cuda_media;
pub mod qwen_cuda_vision;
pub mod qwen_completion;
pub mod qwen_hip_ops;
pub mod qwen_hip_vision;
pub mod qwen_hip_weights;
pub mod vision_weights_fixture;
pub mod vision_weights_logs;
pub mod weights;

#[cfg(test)]
mod family_root {
    //! The family root (upstream qwen27.zig, 54 lines): the module index
    //! plus its test aggregate — the family's modules, compiled into the
    //! test binary. core's gpu_profile is Phase 3 (dropped like GLM's);
    //! gdn_test rides gdn_plan/gdn_contract's mirrored tests; weights_test
    //! rides tests/weights.rs; ane_mlp (208) is Phase 3 with the Neural
    //! Engine. Ported host modules: submission, prompt_tail, attention_prepare,
    //! yarn, loop_affine, sn_mtp_scratch, quant_source. Still device-bound:
    //! loop (its host bits ride loop_affine/config), gguf, state's GPU
    //! launches, gpu_draw, async_step, mtp's launches, sn_mtp, image_rows,
    //! moe_gpu, tap_ring, stage_planes, myelin_open. Still missing host
    //! modules from upstream: gguf/gguf_config, disk's sourceHash (needs kernel_sources; its texts rule is ported),
    //! image_rows (needs qwen_vl rope), sn_mtp, kv_pages/kv_slots, loop's
    //! remainder, partial_tap; quant_qk's bounded dispatch loop is ported
    //! host-side (quant_qk.rs) while its live GPU dispatch still rides
    //! quant_gpu. Geometry's safetensors-header test half and loop_affine's
    //! SenseNova admit test need the SenseNova config plan and widths.admit
    //! (also missing).

    #[test]
    fn the_family_root_aggregates() {
        let _ = (
            std::any::type_name::<crate::config::Config>(),
            std::any::type_name::<crate::affine::Spec>(),
            std::any::type_name::<crate::projection::Error>(),
            std::any::type_name::<crate::round_plan::Round>(),
            std::any::type_name::<crate::yarn::Resolved>(),
            std::any::type_name::<crate::prompt_tail::Facts>(),
            std::any::type_name::<crate::attention_prepare::QkNormRope>(),
            std::any::type_name::<crate::submission::Unsupported>(),
            std::any::type_name::<crate::quant_source::Key>(),
            std::any::type_name::<crate::sn_mtp_scratch::ScratchField>(),
            std::any::type_name::<crate::prompt_memory::Warning>(),
            std::any::type_name::<crate::gpu_draw::SampleRule>(),
            std::any::type_name::<crate::geometry::Shape>(),
            std::any::type_name::<crate::disk::Decl<'_>>(),
        );
    }

    /// The Metal-bound modules (upstream's `_ = glue; _ = state; ...`).
    #[cfg(target_os = "macos")]
    #[test]
    fn the_family_root_names_the_metal_modules() {
        let _ = (
            std::any::type_name::<crate::glue_gpu::Kernels>(),
            std::any::type_name::<crate::state::Window>(),
            std::any::type_name::<crate::model::Model>(),
            std::any::type_name::<crate::attention::Attention>(),
            std::any::type_name::<crate::prompt_glue::Qk>(),
            std::any::type_name::<crate::prompt_state_gpu::Kernels>(),
            std::any::type_name::<crate::simd_attention::Error>(),
            std::any::type_name::<crate::snapshot::State>(),
            std::any::type_name::<crate::session::TopTwo>(),
        );
    }
}

pub mod tied_head;
#[cfg(target_os = "macos")]
pub mod quant_schedule;
pub mod quant_qk;
#[cfg(target_os = "macos")]
pub mod prompt_rows;
pub mod round_fingerprint;
pub mod kv_grow;
pub mod tap_gather;
pub mod steer;
pub mod slot_pages;
pub mod ane_policy;
pub mod ane_mlp;
pub mod exlr8_weights;
pub mod sn_mtp_batch;
#[cfg(target_os = "macos")]
pub mod myelin_open;
