#![cfg(target_os = "macos")]
//! Native Metal Qwen3.5-2B, with its tied affine head and hybrid recurrent/attention
//! state.
//!
//! Port of `zig/src/families/qwen3_5/` (qwen3_5.zig's module list, in the same
//! order). The family leans on the shared Metal host layer (`tensorfold-metal`) and
//! the engine contract's sampler (`tensorfold-engine`); the lane-core vtable wiring
//! (backend.zig's Stream-typed half) arrives in Phase 1b with `lanes`, and the parts
//! that need it are marked below. Everything here cites its Zig source line by line.

// The lanes Backend trait carries the lane core's documented pointer invariants
// (tensorfold-lanes/src/lib.rs); this backend implements it, so the raw-pointer
// deref lint fires on the port's own shape.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

pub mod backend;
pub mod cache_arm;
pub mod config;
pub mod config_checks;
pub mod cpu_kernels;
pub mod cuda_host_embed;
pub mod cuda_mtp_contract;
pub mod cuda_weights;
pub mod cuda_request_starts;
pub mod cuda_slide;
pub mod cuda_launch_trace;
pub mod cuda_draft_trace;
pub mod cuda_mtp_absorb;
pub mod cuda_draft_absorb;
pub mod cuda_mtp_dense;
pub mod cuda_mtp_dense_file;
pub mod cuda_mtp_weights;
pub mod cuda_mtp_prompt;
pub mod cuda_pages;
pub mod cuda_prompt_tail;
pub mod cuda_prompt_split;
pub mod cuda_prompt_coop;
pub mod cuda_projection_many;
pub mod cuda_pdl;
pub mod cuda_prefill;
pub mod cuda_signatures;
pub mod checkpoint;
pub mod draft_prior;
pub mod draw;
pub mod forward;
pub mod host;
pub mod memory_adapter;
pub mod prefill;
pub mod twin;
pub mod cuda_sm110;
pub mod cuda_geometry;
pub mod cuda_rope;
pub mod cuda_drafter;
pub mod cuda_draft_config;
pub mod cuda_draft_ql_span;
pub mod cuda_draft_weights;
pub mod cuda_draft_tree;
pub mod cuda_drafter_open;
pub mod cuda_mtp_memory;
pub mod cuda_native_plan;
pub mod cuda_host;
pub mod cuda_spares;
pub mod cuda_reuse;
pub mod cuda_disk;
pub mod cuda_native;
pub mod cuda_native_moe;
pub mod cuda_native_mtp_state;
pub mod cuda_modelopt;
pub mod cuda_mt2;
pub mod loader;
pub mod kernels;
pub mod loop_arith;
pub mod loop_config;
pub mod loop_schedule;
pub mod loop_weights;
pub mod looped_adapter;
pub mod looped_config;
pub mod looped_dims;
pub mod looped_identity;
pub mod looped_memory;
pub mod looped_schedule;
pub mod cuda_dspine_config;
pub mod cuda_dspine_weights;
pub mod cuda_explain;
pub mod explain;
pub mod cuda_attention;
pub mod cuda_bytehinge;
pub mod hip_costs;
pub mod hip_draft_config;
pub mod hip_draft_host;
pub mod hip_draft_context;
pub mod hip_draft_select;
pub mod hip_draft_weights;
pub mod hip_memory;
pub mod hip_model_view;
pub mod hip_native;
pub mod hip_plan;
pub mod hip_prefix;
pub mod hip_vision;
pub mod hip_prompt_rows;
pub mod hip_prompt_tail;
pub mod round_shape;
pub mod model;
pub mod paged;
pub mod qualify;
pub mod snapshot;
pub mod shard;
pub mod slicing;
pub mod spec;
pub mod projection;
pub mod table;
pub mod weights_config;
pub mod weights_modelopt;
pub mod state;
pub mod cuda_shard;
pub mod cuda_shapes;
pub mod cuda_shard_plan;
pub mod cuda_train_init;
pub mod stages;
pub mod cuda_wide;
pub mod cuda_learn_shape;
pub mod cuda_draft_precision;
pub mod cuda_cost_identity;
pub mod cuda_merge_wide;
pub mod cuda_solo;
pub mod cuda_mtp_budget;
pub mod cuda_startup_profile;
pub mod cuda_window_costs;
pub mod cuda_cost_adapter;
pub mod cuda_bf16_bytes;
pub mod cuda_kv_host;
pub mod cuda_scratch;
pub mod cuda_draft_support;
pub mod cuda_modelopt_experts;
pub mod cuda_native_explain;
pub mod cuda_decide;
pub mod cuda_round_timing;
pub mod weights;
pub mod cuda_mtp_draw;
pub mod cuda_mtp_bf16;
pub mod cuda_expert_pack;
pub mod cuda_pocket;
pub mod cuda_prefix;
pub mod cuda_exl3_admit;
pub mod cuda_exl3_load;
pub mod model_pack;
pub mod paged_layout;
pub mod vulkan_plan;
pub mod vulkan_state;
pub mod vulkan_weights;
pub mod cuda_read_cost_host;
pub mod cuda_warm_turns;

#[cfg(test)]
mod cuda_modelopt_moe_test;
#[cfg(test)]
mod explain_test;
#[cfg(test)]
mod mesh_decl_test;
#[cfg(test)]
mod pocket_shards_test;

/// The family's errors, one flat set like the Zig error unions it mirrors. The
/// kernel variant carries the compile or lookup message; the rest are exact names.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    BadQwenConfig,
    UnsupportedQwenConfig,
    UnsupportedQwenGeometry,
    BadLoopConfig,
    BadLoops,
    BadLayerTypes,
    BadStageRange,
    ScheduleTooLarge,
    UnsupportedQwenQuantization,
    UnsupportedQwenRotary,
    SenseNovaPocket,
    SenseNovaMoe,
    SenseNovaMtp,
    UnsupportedLearningFormat,
    UnsupportedLearningGeometry,
    QwenYarnNoLearner,
    BadChunkSolo,
    QwenSoloStage,
    UnsupportedSenseNovaMhc,
    UnexpectedQwenTensor,
    QwenHeadTiednessMismatch,
    QwenSnapshotPosition,
    InvalidQwenPrompt,
    InvalidQwenPosition,
    InvalidQwenToken,
    InvalidQwenWindows,
    UnsupportedQwenWindow,
    UnsupportedQwenTree,
    InvalidQwenSegments,
    QwenRowsExceeded,
    QwenContextFull,
    NothingToKeep,
    QwenCacheLengthMismatch,
    QwenCommittedLogitsMismatch,
    QwenRecurrenceMismatch,
    QwenAttentionCacheMismatch,
    QwenWindowLogitsMismatch,
    QwenCheckpointHasNoDraftHead,
    GpuFailed,
    NoMetalDevice,
    /// A kernel the family's registry does not hold, or a compile failure with the
    /// message kept in the log (the Zig engine logs and errors; the port carries the
    /// text here so callers can print it).
    QwenKernel(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::BadQwenConfig => f.write_str("malformed Qwen config"),
            Error::UnsupportedQwenConfig => f.write_str("unsupported Qwen config"),
            Error::UnsupportedQwenGeometry => f.write_str("unsupported Qwen geometry"),
            Error::BadLoopConfig => f.write_str("BadLoopConfig"),
            Error::BadLoops => f.write_str("BadLoops"),
            Error::BadLayerTypes => f.write_str("BadLayerTypes"),
            Error::BadStageRange => f.write_str("BadStageRange"),
            Error::ScheduleTooLarge => f.write_str("ScheduleTooLarge"),
            Error::UnsupportedQwenQuantization => f.write_str("unsupported Qwen quantization"),
            Error::UnsupportedQwenRotary => f.write_str("unsupported Qwen rotary layout"),
            Error::SenseNovaPocket => f.write_str("SenseNova pocket"),
            Error::SenseNovaMoe => f.write_str("SenseNova MoE"),
            Error::SenseNovaMtp => f.write_str("SenseNova MTP"),
            Error::UnsupportedLearningFormat => f.write_str("unsupported learning format"),
            Error::UnsupportedLearningGeometry => f.write_str("UnsupportedLearningGeometry"),
            Error::QwenYarnNoLearner => f.write_str("QwenYarnNoLearner"),
            Error::BadChunkSolo => f.write_str("BadChunkSolo"),
            Error::QwenSoloStage => f.write_str("QwenSoloStage"),
            Error::UnsupportedSenseNovaMhc => f.write_str("unsupported SenseNova mHC"),
            Error::UnexpectedQwenTensor => f.write_str("unexpected Qwen tensor dtype or shape"),
            Error::QwenHeadTiednessMismatch => {
                f.write_str("the checkpoint's head tiedness disagrees with config.json")
            }
            Error::QwenSnapshotPosition => f.write_str("the snapshot's position or length does not match the cache"),
            Error::InvalidQwenPrompt => f.write_str("invalid Qwen prompt"),
            Error::InvalidQwenPosition => f.write_str("invalid Qwen position"),
            Error::InvalidQwenToken => f.write_str("invalid Qwen token"),
            Error::InvalidQwenWindows => f.write_str("invalid Qwen verify windows"),
            Error::UnsupportedQwenWindow => f.write_str("unsupported Qwen verify window"),
            Error::UnsupportedQwenTree => f.write_str("unsupported Qwen tree"),
            Error::InvalidQwenSegments => f.write_str("invalid Qwen segments"),
            Error::QwenRowsExceeded => f.write_str("the forward's rows exceed the scratch"),
            Error::QwenContextFull => f.write_str("the stream's context is full"),
            Error::NothingToKeep => f.write_str("no recorded round to keep rows of"),
            Error::QwenCacheLengthMismatch => f.write_str("the caches disagree on length"),
            Error::QwenCommittedLogitsMismatch => f.write_str("the caches disagree on committed logits"),
            Error::QwenRecurrenceMismatch => f.write_str("the caches disagree on recurrence state"),
            Error::QwenAttentionCacheMismatch => f.write_str("the caches disagree on attention rows"),
            Error::QwenWindowLogitsMismatch => f.write_str("a wide row's logits differ from one-row execution"),
            Error::QwenCheckpointHasNoDraftHead => f.write_str("the Qwen checkpoint has no draft head"),
            Error::GpuFailed => f.write_str("the GPU forward failed"),
            Error::NoMetalDevice => f.write_str("no Metal device"),
            Error::QwenKernel(message) => write!(f, "{}", message),
        }
    }
}

impl std::error::Error for Error {}

#[cfg(target_os = "macos")]
pub mod metal_witness;
pub mod cuda_cache_host;
