//! Nemotron-H on an Intel GPU in Zig (Level Zero, OpenCL C): plain decode,
//! 1..16-row windows, prompt rows, MTP.
//!
//! Port of `zig/src/families/nemotron/xpu.zig` (14 lines): the host surface
//! and module index. The Level Zero runtime, kernels and buffers stay
//! device-bound gaps; the pure host planning lives in `xpu_host`,
//! `xpu_config`, `prefill_w` and `prefill_steps`. `train_forward.zig` is
//! entirely Metal launch sequencing over `prefill.Chunk`/`weights` with no
//! host-only arithmetic, so it stays a device/runtime gap.

pub use crate::config::Config;
pub use crate::xpu_config as cfg;

/// Host planning from `xpu_model.zig` (device checkFormat admission in
/// `xpu_host::check_format`, split-K constants and scratch sizing).
pub mod model {
    pub use crate::xpu_host::{
        admit_capacity, attention_row_block, attn_chunks, check_format, dec_shape,
        embedding_shapes_ok, kv_cache_bytes, kv_snapshot_bytes, layer_counts, mamba_scratch_bytes,
        mamba_state_bytes, max_chunks, CapacityError, LayerCounts, MambaScratchBytes,
        ARGMAX_PARTS, ATTN_CHUNK, MAX_CTX, MIN_CHUNKS, TOP_K,
    };
}

/// Host planning from `xpu_win.zig` (row buckets, window checks, prompt
/// groups and expert groups).
pub mod win {
    pub use crate::xpu_host::{
        attention_row_block, attn_chunks, check_tokens, check_window, expert_groups,
        norm_rows_offset, pdense_groups, plan_commit, prompt_groups, row_bucket, window_top_k,
        CommitAction, CommitPlan, WindowError, DEFAULT_ROWS, MAX_ROWS, P_ROWS,
    };
}

/// Host planning from `xpu_mtp.zig` (stats, EOS rule and draft budget).
pub mod mtp {
    pub use crate::xpu_host::{
        accepted_prefix, draft_count, draft_room, drafts_after_first, initial_drafts, is_eos,
        mtp_prefill_chain, mtp_prefill_stage, mtp_prefill_windows, round_wants_more, MtpStats,
        PrefillWindow,
    };
}

/// Host planning from `xpu_engine.zig` (options, median, snapshot bytes and
/// sequence window defaults).
pub mod engine {
    pub use crate::xpu_host::{
        absorb_rows, absorb_step_count, chain_rows, decode_win_record, encode_win_record,
        is_eos, median, prefill_head_windows, prefill_span_windows, snap_bytes, train_ssd_steps,
        train_take_gather, Options, SpanWindow, WinRecord, SEQ_WIN_DEFAULT,
    };
}

/// Upstream's `Engine` is the runtime's whole device value; the port keeps
/// it as a device-tranche gap. This marker names the host-side engine plan.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Engine;

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors xpu.zig:12: the root aggregates config and xpu_config.
    #[test]
    fn the_xpu_root_aggregates_config_and_cfg() {
        let _ = std::any::type_name::<Config>();
        let _ = std::any::type_name::<cfg::Config>();
        let _ = std::any::type_name::<engine::Options>();
        let _ = std::any::type_name::<Engine>();
        let c = crate::xpu_config::parse(
            br#"{"hidden_size":2688,"vocab_size":1,"num_hidden_layers":1,"layers_block_type":["mamba"],
            "mamba_num_heads":64,"mamba_head_dim":64,"ssm_state_size":128,"n_groups":8,"conv_kernel":4,
            "num_attention_heads":32,"num_key_value_heads":2,"head_dim":128,"n_routed_experts":128,
            "num_experts_per_tok":6,"moe_intermediate_size":1,"moe_shared_expert_intermediate_size":1,
            "routed_scaling_factor":1,"norm_eps":1e-5,"layer_norm_epsilon":1e-5,"eos_token_id":[]}"#,
        )
        .unwrap();
        assert_eq!(cfg::Kind::Mamba, c.kind(0));
        assert_eq!(2688, c.hidden_size);
    }
}
