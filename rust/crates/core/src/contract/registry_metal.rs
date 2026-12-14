//! Metal pipeline records, by family.

//!
//! Port of Metal record files under `zig/src/core/contract/`. The tables are
//! functions because Rust's `Default` is not const, and they were copied by
//! generator from the Zig sources.

use super::limits::MetalLaunch;

/// Upstream: `penalties_records.zig`.
pub mod penalties_records {
    use super::*;

    /// Upstream: `penalties_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 1] {
        [MetalLaunch {
            name: "flashnext penalties fz_penalize_rows",
            threads: 256,
            tg_memory: 0,
            m1: 1024,
            m2: 1024,
            ..MetalLaunch::default()
        }]
    }
}

/// Upstream: `q27_out_sums_records.zig`.
pub mod q27_out_sums_records {
    use super::*;

    /// Upstream: `q27_out_sums_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 2] {
        [
            MetalLaunch {
                name: "q27 out sums tf_delta_gdn_post_sums",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "q27 out sums q27_attn_merge_single_sums",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                offline: false,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `spark25_records.zig`.
pub mod spark25_records {
    use super::*;

    /// Upstream: `spark25_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 2] {
        [
            MetalLaunch {
                name: "spark25 attention sliding sp_prompt_attention",
                threads: 128,
                tg_memory: 17920,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "spark25 attention full sp_prompt_attention",
                threads: 128,
                tg_memory: 17920,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `q27_mixed_records.zig`.
pub mod q27_mixed_records {
    use super::*;

    /// Upstream: `q27_mixed_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 3] {
        [
            MetalLaunch {
                name: "q27 mixed norm q27_head_norm",
                threads: 64,
                tg_memory: 144,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "q27 mixed append q27_attn_append",
                threads: 128,
                tg_memory: 0,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "q27 mixed paged append q27_attn_append",
                threads: 128,
                tg_memory: 0,
                offline: false,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `q27_qk_records.zig`.
pub mod q27_qk_records {
    use super::*;

    /// Upstream: `q27_qk_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 3] {
        [
            MetalLaunch {
                name: "q27 qk q27_qk_norm_rope",
                threads: 64,
                tg_memory: 656,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "q27 cache flat q27_qk_cache_rope",
                threads: 64,
                tg_memory: 656,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "q27 cache paged q27_qk_cache_rope",
                threads: 64,
                tg_memory: 656,
                offline: false,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `flashnext_ane_records.zig`.
pub mod flashnext_ane_records {
    use super::*;

    /// Upstream: `flashnext_ane_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 2] {
        [
            MetalLaunch {
                name: "flashnext ane fnext_ane_pack",
                threads: 128,
                tg_memory: 0,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext ane fnext_ane_merge",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `flashnext_attention_records.zig`.
pub mod flashnext_attention_records {
    use super::*;

    /// Upstream: `flashnext_attention_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 2] {
        [
            MetalLaunch {
                name: "flashnext prompt attention tf_sattn_nax",
                threads: 128,
                tg_memory: 8192,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext prompt attention tf_attn256_nax",
                threads: 128,
                tg_memory: 0,
                offline: false,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `scale_index_records.zig`.
pub mod scale_index_records {
    use super::*;

    /// Upstream: `scale_index_records.zig` `pub const metal`.
    pub fn metal() -> [MetalLaunch; 2] {
        [
            MetalLaunch {
                name: "flashnext index recorded custom_kernel_qa_expert_gateup_fd30a642315017a8_bfloat16_t_float_uint32_t_bfloat16_t_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_bfloat16_t_uint32_t_float",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext index recorded custom_kernel_qa_expert_down_y_346a3e7c6008e1ac_bfloat16_t_uint32_t_uint32_t_bfloat16_t_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_int32_tc_bfloat16_t",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `tree_round_metal_records.zig`.
pub mod tree_round_metal_records {
    use super::*;

    /// Upstream: `tree_round_metal_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 2] {
        [
            MetalLaunch {
                name: "tree round picks tf_round_pick_chunks",
                threads: 32,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "tree round picks tf_round_pick_rows",
                threads: 32,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The upstream check is `registry.checkMetal` (unported); this one pins every table's size.
    #[test]
    fn the_metal_tables_are_whole() {
        assert_eq!(penalties_records::records().len(), 1);
        assert_eq!(q27_out_sums_records::records().len(), 2);
        assert_eq!(spark25_records::records().len(), 2);
        assert_eq!(q27_mixed_records::records().len(), 3);
        assert_eq!(q27_qk_records::records().len(), 3);
        assert_eq!(flashnext_ane_records::records().len(), 2);
        assert_eq!(flashnext_attention_records::records().len(), 2);
        assert_eq!(scale_index_records::metal().len(), 2);
        assert_eq!(tree_round_metal_records::records().len(), 2);
    }
}

/// Upstream: `grouped_records.zig`.
pub mod grouped_records {
    use super::*;

    /// Upstream: `grouped_records.zig` `pub const metal`.
    pub fn metal() -> [MetalLaunch; 5] {
        [
            MetalLaunch {
                name: "flashnext grouped gx_pick",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext grouped gx_list",
                threads: 512,
                tg_memory: 7488,
                reserved: 512,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext grouped gx_gateup",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext grouped gx_down_one",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext grouped gx_down_tile",
                threads: 64,
                tg_memory: 1280,
                reserved: 64,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `ling_route_records.zig`.
pub mod ling_route_records {
    use super::*;

    /// Upstream: `ling_route_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 1] {
        [MetalLaunch {
            name: "metal ling route tf_ling_route",
            threads: 32,
            tg_memory: 0,
            m1: 1024,
            m2: 1024,
            ..MetalLaunch::default()
        }]
    }
}

/// Upstream: `flashnext_pending.zig`.
pub mod flashnext_pending {
    use super::*;

    /// Upstream: `flashnext_pending.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 7] {
        [
            MetalLaunch {
                name: "flashnext vision fz_mask_rows",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext vision fn_attn_prep_mrope",
                threads: 256,
                tg_memory: 1056,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext rotary target custom_kernel_q4_attn_prep_63a42a6cd8e0434a_bfloat16_t_int32_t_float_float_float_floatc_floatc_bfloat16_t_bfloat16_t_bfloat16_t",
                threads: 256,
                tg_memory: 1056,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext rotary mtp custom_kernel_q4_attn_prep_63a42a6cd8e0434a_bfloat16_t_int32_t_float_float_float_floatc_floatc_bfloat16_t_bfloat16_t_bfloat16_t",
                threads: 256,
                tg_memory: 1056,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext rotary pooled custom_kernel_q4_idx_pool_6d826f5ebecec197_bfloat16_t_int32_tc_float_floatc_floatc_bfloat16_t",
                threads: 128,
                tg_memory: 528,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext rotary absolute fz_idx_pool_abs",
                threads: 128,
                tg_memory: 528,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext rotary positioned fz_idx_pool_pos",
                threads: 128,
                tg_memory: 528,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `gemma_attention_records.zig`.
pub mod gemma_attention_records {
    use super::*;

    /// Upstream: `gemma_attention_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 6] {
        [
            MetalLaunch {
                name: "gemma4 31B attention sliding gemma_prompt_attention",
                threads: 128,
                tg_memory: 17920,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "gemma4 31B attention global gemma_prompt_attention",
                threads: 256,
                tg_memory: 18432,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "gemma4 31B attention global gemma_decode_attention",
                threads: 128,
                tg_memory: 8192,
                reserved: 128,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "gemma4 12B attention sliding gemma_prompt_attention",
                threads: 128,
                tg_memory: 17920,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "gemma4 12B attention global gemma_prompt_attention",
                threads: 256,
                tg_memory: 18432,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "gemma4 12B attention global gemma_decode_attention",
                threads: 128,
                tg_memory: 8192,
                reserved: 128,
                offline: false,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `glm_tap_records.zig`.
pub mod glm_tap_records {
    use super::*;

    /// Upstream: `glm_tap_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 1] {
        [MetalLaunch {
            name: "glm tap glm_tap_mean_ring",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            m1: 256,
            m2: 256,
            ..MetalLaunch::default()
        }]
    }
}

/// Upstream: `inkling2_sample_metal_records.zig`.
pub mod inkling2_sample_metal_records {
    use super::*;

    /// Upstream: `inkling2_sample_metal_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 7] {
        [
            MetalLaunch {
                name: "metal inkling2 sample tf_sample_full_f32",
                threads: 1024,
                tg_memory: 9760,
                reserved: 1024,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 sample tf_sample_full_ids_f32",
                threads: 1024,
                tg_memory: 9760,
                reserved: 1024,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 sample tf_topk_slices_f32",
                threads: 512,
                tg_memory: 12304,
                reserved: 512,
                m1: 512,
                m2: 512,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 sample tf_ink2_topk_rule_f32",
                threads: 64,
                tg_memory: 17168,
                reserved: 64,
                m1: 64,
                m2: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 sample tf_ink2_topk_rule_ids_f32",
                threads: 64,
                tg_memory: 17168,
                reserved: 64,
                m1: 64,
                m2: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 sample tf_ink2_rule_1024_f32",
                threads: 1024,
                tg_memory: 13472,
                reserved: 1024,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 sample tf_ink2_rule_1024_ids_f32",
                threads: 1024,
                tg_memory: 13472,
                reserved: 1024,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `inkling2_small_metal_records.zig`.
pub mod inkling2_small_metal_records {
    use super::*;

    /// Upstream: `inkling2_small_metal_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 7] {
        [
            MetalLaunch {
                name: "metal inkling2 small embed_norm tf_ink2_small_embed_norm",
                threads: 256,
                tg_memory: 48,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 small ar tf_ink2_small_ar",
                threads: 256,
                tg_memory: 656,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 small conv_dynamic tf_ink2_small_conv_dynamic",
                threads: 256,
                tg_memory: 128,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 small router tf_ink2_small_router",
                threads: 256,
                tg_memory: 4688,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 small logits tf_ink2_small_logits",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 small attention_partial tf_ink2_small_attention_partial",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 small capture_tap tf_ink2_small_capture_tap",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `ling_mla_records.zig`.
pub mod ling_mla_records {
    use super::*;

    /// Upstream: `ling_mla_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 3] {
        [
            MetalLaunch {
                name: "metal ling mla tf_ling_mla_rope_cache",
                threads: 32,
                tg_memory: 256,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal ling mla tf_ling_mla_rope_q",
                threads: 32,
                tg_memory: 256,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal ling mla tf_ling_mla_gate_expand",
                threads: 128,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `inkling2_loop_metal_records.zig`.
pub mod inkling2_loop_metal_records {
    use super::*;

    /// Upstream: `inkling2_loop_metal_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 9] {
        [
            MetalLaunch {
                name: "metal inkling2 loop messages tf_inkling2_loop_messages",
                threads: 256,
                tg_memory: 144,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 loop gates tf_inkling2_loop_gates",
                threads: 256,
                tg_memory: 9552,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 loop norm tf_inkling2_loop_norm",
                threads: 256,
                tg_memory: 80,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 loop down tf_inkling2_loop_down",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 loop apply tf_inkling2_loop_apply",
                threads: 256,
                tg_memory: 256,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 loop roles_norm tf_inkling2_loop_roles_norm",
                threads: 256,
                tg_memory: 80,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 loop roles_zeta tf_inkling2_loop_roles_zeta",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 loop roles_blend tf_inkling2_loop_roles_blend",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 loop gates roles tf_inkling2_loop_gates_roles",
                threads: 256,
                tg_memory: 9552,
                reserved: 256,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `glm_mtp_records.zig`.
pub mod glm_mtp_records {
    use super::*;

    /// Upstream: `glm_mtp_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 4] {
        [
            MetalLaunch {
                name: "glm mtp glm_mtp_prep_4b",
                threads: 1024,
                tg_memory: 512,
                reserved: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm mtp glm_mtp_prep_8b",
                threads: 1024,
                tg_memory: 512,
                reserved: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm mtp glm_head_top1_4b_one",
                threads: 128,
                tg_memory: 64,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm mtp glm_reduce_top1",
                threads: 1024,
                tg_memory: 256,
                reserved: 1024,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `inkling2_tree_metal_records.zig`.
pub mod inkling2_tree_metal_records {
    use super::*;

    /// Upstream: `inkling2_tree_metal_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 4] {
        [
            MetalLaunch {
                name: "metal inkling2 tree conv_static tf_ink2_conv_static_tree",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 tree conv_dynamic tf_ink2_conv_dynamic_tree",
                threads: 256,
                tg_memory: 128,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 tree keep_kv tf_ink2_keep_kv",
                threads: 128,
                tg_memory: 0,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 tree keep_conv tf_ink2_keep_conv",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `inkling2_dflash2_metal_records.zig`.
pub mod inkling2_dflash2_metal_records {
    use super::*;

    /// Upstream: `inkling2_dflash2_metal_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 11] {
        [
            MetalLaunch {
                name: "metal inkling2 dflash2 embed tf_ink2_df2_embed",
                threads: 256,
                tg_memory: 32,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 dflash2 norm tf_ink2_df2_norm",
                threads: 256,
                tg_memory: 32,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 dflash2 norm16 tf_ink2_df2_norm16",
                threads: 256,
                tg_memory: 32,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 dflash2 conv tf_ink2_df2_conv",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 dflash2 ctx_kv tf_ink2_df2_ctx_kv",
                threads: 32,
                tg_memory: 512,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 dflash2 block_qkv tf_ink2_df2_block_qkv",
                threads: 32,
                tg_memory: 512,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 dflash2 attend tf_ink2_df2_attend",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 dflash2 attend_merge tf_ink2_df2_attend_merge",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 dflash2 silu_mul tf_ink2_df2_silu_mul",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 dflash2 topk16 tf_ink2_df2_topk16",
                threads: 512,
                tg_memory: 10080,
                reserved: 512,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 dflash2 walk tf_ink2_df2_walk",
                threads: 256,
                tg_memory: 528,
                reserved: 256,
                ..MetalLaunch::default()
            },
        ]
    }
}

#[cfg(test)]
mod metal_grouped_records {
    use super::*;

    #[test]
    fn the_metal_batch_is_whole() {
        assert_eq!(grouped_records::metal().len(), 5);
        assert_eq!(ling_route_records::records().len(), 1);
        assert_eq!(flashnext_pending::records().len(), 7);
        assert_eq!(gemma_attention_records::records().len(), 6);
        assert_eq!(glm_tap_records::records().len(), 1);
        assert_eq!(inkling2_sample_metal_records::records().len(), 7);
        assert_eq!(inkling2_small_metal_records::records().len(), 7);
        assert_eq!(ling_mla_records::records().len(), 3);
        assert_eq!(inkling2_loop_metal_records::records().len(), 9);
        assert_eq!(glm_mtp_records::records().len(), 4);
        assert_eq!(inkling2_tree_metal_records::records().len(), 4);
        assert_eq!(inkling2_dflash2_metal_records::records().len(), 11);
    }
}

/// Upstream: `inkling2_runtime_metal_records.zig`.
pub mod inkling2_runtime_metal_records {
    use super::*;

    /// Upstream: `inkling2_runtime_metal_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 11] {
        [
            MetalLaunch {
                name: "metal inkling2 runtime copy_bf16 tf_ink2_copy_bf16",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 runtime copy_f32 tf_ink2_copy_f32",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 runtime widen tf_ink2_widen",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 runtime attention_partial tf_ink2_attention_partial",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 runtime mlp_partial tf_ink2_mlp_partial",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 runtime capture_tap tf_ink2_capture_tap",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 runtime stage_conv tf_ink2_stage_conv",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 runtime stage_conv_segs tf_ink2_stage_conv_segs",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 runtime stage_conv_static tf_ink2_stage_conv_static",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 runtime commit_histories tf_ink2_commit_histories",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 runtime copy_bf16_rows tf_ink2_copy_bf16_rows",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `inkling2_dspark_metal_records.zig`.
pub mod inkling2_dspark_metal_records {
    use super::*;

    /// Upstream: `inkling2_dspark_metal_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 12] {
        [
            MetalLaunch {
                name: "metal inkling2 dspark init_rows tf_ink2_dspark_init_rows",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 dspark fuse_taps tf_ink2_dspark_fuse_taps",
                threads: 256,
                tg_memory: 48,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 dspark block_qkv tf_ink2_dspark_block_qkv",
                threads: 128,
                tg_memory: 16,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 dspark context_kv tf_ink2_dspark_context_kv",
                threads: 128,
                tg_memory: 16,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 dspark attention tf_ink2_dspark_attention",
                threads: 768,
                tg_memory: 20736,
                reserved: 768,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 dspark residual_norm tf_ink2_dspark_residual_norm",
                threads: 256,
                tg_memory: 32,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 dspark swiglu tf_ink2_dspark_swiglu",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 dspark kappa tf_ink2_dspark_kappa",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 dspark recurrent tf_ink2_dspark_recurrent",
                threads: 256,
                tg_memory: 1024,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 dspark base tf_ink2_dspark_base",
                threads: 256,
                tg_memory: 5120,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 dspark logits tf_ink2_dspark_logits",
                threads: 256,
                tg_memory: 4224,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 dspark logits_q4 tf_ink2_dspark_logits_q4",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `qwen27_moe_records.zig`.
pub mod qwen27_moe_records {
    use super::*;

    /// Upstream: `qwen27_moe_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 7] {
        [
            MetalLaunch {
                name: "qwen27 moe rows q4 q27_rows_extra_q4",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen27 moe rows q8 q27_rows_extra_q8",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen27 moe route q27_route",
                threads: 256,
                tg_memory: 512,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen27 moe sort q27_route_sort",
                threads: 256,
                tg_memory: 1024,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen27 moe gather q27_route_gather",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen27 moe SwiGLU q27_expert_glu",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen27 moe combine q27_expert_combine",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `glm_dflash_records.zig`.
pub mod glm_dflash_records {
    use super::*;

    /// Upstream: `glm_dflash_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 8] {
        [
            MetalLaunch {
                name: "glm dflash2 attention glm_draft_attend",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm dflash2 attention glm_draft_attend_merge",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm dflash2 topk glm_draft_topk",
                threads: 512,
                tg_memory: 10080,
                reserved: 512,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm dflash2 accept glm_draft_accept",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm dflash2 follow glm_draft_follow",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm dflash2 opt glm_dflash_kv_append",
                threads: 32,
                tg_memory: 256,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm dflash2 opt glm_dflash_qkv_prep",
                threads: 32,
                tg_memory: 256,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm dflash2 opt glm_dflash_conv_norm",
                threads: 1024,
                tg_memory: 256,
                reserved: 1024,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `idol_dino_records.zig`.
pub mod idol_dino_records {
    use super::*;

    /// Upstream: `idol_dino_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 8] {
        [
            MetalLaunch {
                name: "idol dino dn_linear_0",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "idol dino dn_linear_1",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "idol dino dn_norm",
                threads: 256,
                tg_memory: 144,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "idol dino dn_final",
                threads: 256,
                tg_memory: 5264,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "idol dino dn_heads",
                threads: 128,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "idol dino dn_scale_add",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "idol dino dn_swiglu",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "idol dino dn_attention",
                threads: 128,
                tg_memory: 0,
                reserved: 128,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `inkling2_dspark_units_metal_records.zig`.
pub mod inkling2_dspark_units_metal_records {
    use super::*;

    /// Upstream: `inkling2_dspark_units_metal_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 2] {
        [
            MetalLaunch {
                name: "metal inkling2 dspark_units tf_ink2_dspark_attn_units",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 dspark_units tf_ink2_dspark_attn_merge",
                threads: 128,
                tg_memory: 32,
                reserved: 128,
                offline: false,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `lfm2_records.zig`.
pub mod lfm2_records {
    use super::*;

    /// Upstream: `lfm2_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 9] {
        [
            MetalLaunch {
                name: "lfm2 masked prompt lfm2_attn_masked",
                threads: 128,
                tg_memory: 18432,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm2 masked prompt lfm2_prompt_scan",
                threads: 128,
                tg_memory: 0,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm2 masked prompt lfm2_prompt_pick",
                threads: 1,
                tg_memory: 0,
                reserved: 1,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal lfm2 argmax lfm2_argmax",
                threads: 1024,
                tg_memory: 384,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal lfm2 stream conv lfm2_conv_segs",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal lfm2 stream attention qk lfm2_qk_segs",
                threads: 32,
                tg_memory: 0,
                m1: 832,
                m2: 832,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal lfm2 stream attention lfm2_attn_segs",
                threads: 128,
                tg_memory: 18688,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal lfm2 stream attention merge lfm2_attn_merge_segs",
                threads: 32,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal lfm2 tap lfm2_tap",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `affine_gather_records.zig`.
pub mod affine_gather_records {
    use super::*;

    /// Upstream: `affine_gather_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 10] {
        [
            MetalLaunch {
                name: "affine_mm q8 g64 tf_affine_row_sums",
                threads: 64,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "affine_mm q8 g64 tf_affine_mm",
                threads: 128,
                tg_memory: 9728,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "affine_mm q4 g64 tf_affine_gather_32",
                threads: 128,
                tg_memory: 9728,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "affine_mm q4 g64 tf_affine_gather_64",
                threads: 128,
                tg_memory: 9728,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "affine_mm q4 g64 tf_affine_gather_scatter_32",
                threads: 128,
                tg_memory: 9728,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "affine_mm q4 g64 tf_affine_gather_scatter_64",
                threads: 128,
                tg_memory: 9728,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "affine_mm q8 g64 tf_affine_gather_32",
                threads: 128,
                tg_memory: 9728,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "affine_mm q8 g64 tf_affine_gather_64",
                threads: 128,
                tg_memory: 9728,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "affine_mm q8 g64 tf_affine_gather_scatter_32",
                threads: 128,
                tg_memory: 9728,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "affine_mm q8 g64 tf_affine_gather_scatter_64",
                threads: 128,
                tg_memory: 9728,
                offline: false,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `simd_half_records.zig`.
pub mod simd_half_records {
    use super::*;

    /// Upstream: `simd_half_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 3] {
        [
            MetalLaunch {
                name: "simd_qmm tf_sq_mmh_8_4_1",
                threads: 256,
                tg_memory: 8192,
                m1: 512,
                m2: 512,
                adapts: true,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "simd_qmm tf_sq_mmh_8_4_2",
                threads: 256,
                tg_memory: 16384,
                m1: 576,
                m2: 576,
                adapts: true,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "simd_qmm tf_sq_prep_h",
                threads: 32,
                tg_memory: 0,
                m1: 640,
                m2: 640,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `core_blocks_records.zig`.
pub mod core_blocks_records {
    use super::*;

    /// Upstream: `core_blocks_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 11] {
        [
            MetalLaunch {
                name: "core rows tf_block_rows",
                threads: 128,
                tg_memory: 0,
                reserved: 128,
                m1: 128,
                m2: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "core rows tf_block_glu",
                threads: 128,
                tg_memory: 0,
                reserved: 128,
                m1: 128,
                m2: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "core rows tf_block_down",
                threads: 128,
                tg_memory: 0,
                reserved: 128,
                m1: 128,
                m2: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "core glue tf_glue_embed",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "core glue tf_glue_rms",
                threads: 256,
                tg_memory: 32,
                reserved: 256,
                m1: 256,
                m2: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "core glue tf_glue_add_rms",
                threads: 256,
                tg_memory: 32,
                reserved: 256,
                m1: 256,
                m2: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "core glue tf_glue_qk",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "core glue tf_moe_select",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "core glue tf_moe_plan",
                threads: 1,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "core glue tf_moe_combine",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "core fp4 tf_nvfp4_round",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `simd_pairs_records.zig`.
pub mod simd_pairs_records {
    use super::*;

    /// Upstream: `simd_pairs_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 4] {
        [
            MetalLaunch {
                name: "simd_qmm tf_sq_mmp_16_4_2_2",
                threads: 256,
                tg_memory: 16384,
                m1: 224,
                m2: 224,
                adapts: true,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "simd_qmm tf_sq_mmx_16_4_2_2",
                threads: 256,
                tg_memory: 16384,
                m1: 224,
                m2: 224,
                adapts: true,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "simd_qmm tf_sq_mmxh_16_4_2_2",
                threads: 256,
                tg_memory: 16384,
                m1: 224,
                m2: 224,
                adapts: true,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "simd_qmm tf_sq_prep_s",
                threads: 32,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `steer_records.zig`.
pub mod steer_records {
    use super::*;

    /// Upstream: `steer_records.zig` `pub const metal`.
    pub fn metal() -> [MetalLaunch; 1] {
        [MetalLaunch {
            name: "qwen27 norm steer custom_kernel_q27_norm_steer_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_t_bfloat16_t_bfloat16_t_float_float_float",
            ..MetalLaunch::default()
        }]
    }
}

#[cfg(test)]
mod metal_inkling2_runtime_metal_records {
    use super::*;

    #[test]
    fn the_metal_batch_is_whole() {
        assert_eq!(inkling2_runtime_metal_records::records().len(), 11);
        assert_eq!(inkling2_dspark_metal_records::records().len(), 12);
        assert_eq!(qwen27_moe_records::records().len(), 7);
        assert_eq!(glm_dflash_records::records().len(), 8);
        assert_eq!(idol_dino_records::records().len(), 8);
        assert_eq!(inkling2_dspark_units_metal_records::records().len(), 2);
        assert_eq!(lfm2_records::records().len(), 9);
        assert_eq!(affine_gather_records::records().len(), 10);
        assert_eq!(simd_half_records::records().len(), 3);
        assert_eq!(core_blocks_records::records().len(), 11);
        assert_eq!(simd_pairs_records::records().len(), 4);
        assert_eq!(steer_records::metal().len(), 1);
    }
}

/// Upstream: `inkling2_dense_metal_records.zig`.
pub mod inkling2_dense_metal_records {
    use super::*;

    /// Upstream: `inkling2_dense_metal_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 7] {
        [
            MetalLaunch {
                name: "metal inkling2 dense tf_ink2_dense_tiled",
                threads: 256,
                tg_memory: 8192,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 dense tf_ink2_visit_matvec_1",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 dense tf_ink2_visit_matvec_2",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 dense tf_ink2_visit_matvec_4",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 dense tf_ink2_visit_matvec_8",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 dense tf_ink2_visit_matvec_16",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 dense tf_ink2_visit_matvec_32",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `inkling2_mma_metal_records.zig`.
pub mod inkling2_mma_metal_records {
    use super::*;

    /// Upstream: `inkling2_mma_metal_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 8] {
        [
            MetalLaunch {
                name: "metal inkling2 mma tf_ink2_mma_group",
                threads: 128,
                tg_memory: 0,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 mma tf_ink2_nvfp4_gu_mma",
                threads: 256,
                tg_memory: 24576,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 mma tf_ink2_nvfp4_down_mma",
                threads: 256,
                tg_memory: 24576,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 mma tf_ink2_mxfp8_gu_mma",
                threads: 256,
                tg_memory: 24576,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 mma tf_ink2_mxfp8_down_mma",
                threads: 256,
                tg_memory: 24576,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 mma tf_ink2_dense_mma",
                threads: 128,
                tg_memory: 4096,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 mma tf_inkling2_loop_gates_mma",
                threads: 256,
                tg_memory: 5696,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 mma tf_ink2_group_wide",
                threads: 256,
                tg_memory: 8192,
                reserved: 256,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `metal_pair_records.zig`.
pub mod metal_pair_records {
    use super::*;

    /// Upstream: `metal_pair_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 4] {
        [
            MetalLaunch {
                name: "metal pair stage pair_stage",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal pair gather pair_gather",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal pair argmax pair_argmax",
                threads: 1024,
                tg_memory: 384,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal pair pick pair_pick",
                threads: 32,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `nemotron_pages_records.zig`.
pub mod nemotron_pages_records {
    use super::*;

    /// Upstream: `nemotron_pages_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 8] {
        [
            MetalLaunch {
                name: "nemotron paged write nemotron_kv_write_paged",
                threads: 128,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "nemotron paged compact nemotron_kv_compact_paged",
                threads: 128,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "nemotron paged put nemotron_kv_put_paged",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "nemotron paged tail nemotron_tree_tail_paged",
                threads: 32,
                tg_memory: 18432,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "nemotron paged prompt nemotron_attention_paged_n_n",
                threads: 128,
                tg_memory: 0,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "nemotron paged prompt nemotron_attention_paged_n_t",
                threads: 128,
                tg_memory: 0,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "nemotron paged prompt nemotron_attention_paged_t_n",
                threads: 128,
                tg_memory: 0,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "nemotron paged prompt nemotron_attention_paged_t_t",
                threads: 128,
                tg_memory: 0,
                reserved: 128,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `inkling2_experts_metal_records.zig`.
pub mod inkling2_experts_metal_records {
    use super::*;

    /// Upstream: `inkling2_experts_metal_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 12] {
        [
            MetalLaunch {
                name: "metal inkling2 experts tf_ink2_nvfp4_gu",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 experts tf_ink2_nvfp4_down",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 experts tf_ink2_mxfp8_gu",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 experts tf_ink2_mxfp8_down",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 experts tf_ink2_nvfp4_quantize",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 experts tf_ink2_mxfp8_quantize",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 experts tf_ink2_combine",
                threads: 128,
                tg_memory: 80,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 experts tf_ink2_expert_group",
                threads: 128,
                tg_memory: 2096,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 experts tf_ink2_nvfp4_gu_grouped",
                threads: 64,
                tg_memory: 5824,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 experts tf_ink2_nvfp4_down_grouped",
                threads: 64,
                tg_memory: 6848,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 experts tf_ink2_mxfp8_gu_grouped",
                threads: 64,
                tg_memory: 4928,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 experts tf_ink2_mxfp8_down_grouped",
                threads: 64,
                tg_memory: 5440,
                reserved: 64,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `nemotron_experts_records.zig`.
pub mod nemotron_experts_records {
    use super::*;

    /// Upstream: `nemotron_experts_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 20] {
        [
            MetalLaunch {
                name: "nemotron experts up w3 tf_xup_w3",
                threads: 128,
                tg_memory: 0,
                m1: 576,
                m2: 576,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "nemotron experts up rows2 tf_xup_rows2",
                threads: 64,
                tg_memory: 0,
                m1: 448,
                m2: 448,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "nemotron experts up rows4 tf_xup_rows4",
                threads: 64,
                tg_memory: 0,
                m1: 512,
                m2: 512,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "nemotron experts up rows2r8 tf_xup_rows2r8",
                threads: 64,
                tg_memory: 0,
                m1: 448,
                m2: 448,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "nemotron experts down w3 tf_xdown_w3",
                threads: 128,
                tg_memory: 0,
                m1: 576,
                m2: 576,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "nemotron experts down rows2 tf_xdown_rows2",
                threads: 64,
                tg_memory: 0,
                m1: 448,
                m2: 448,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "nemotron experts down rows4 tf_xdown_rows4",
                threads: 64,
                tg_memory: 0,
                m1: 512,
                m2: 512,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "nemotron experts down rows2r8 tf_xdown_rows2r8",
                threads: 64,
                tg_memory: 0,
                m1: 448,
                m2: 448,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "nemotron geometry up 2x2 tf_xup_2_2",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                m1: 64,
                m2: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "nemotron geometry up 8x2 tf_xup_8_2",
                threads: 64,
                tg_memory: 0,
                m1: 640,
                m2: 640,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "nemotron geometry up 4x4 tf_xup_4_4",
                threads: 128,
                tg_memory: 0,
                m1: 768,
                m2: 768,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "nemotron geometry up 8x4 tf_xup_8_4",
                threads: 128,
                tg_memory: 0,
                m1: 640,
                m2: 640,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "nemotron geometry up 4x1 tf_xup_4_1",
                threads: 32,
                tg_memory: 0,
                m1: 768,
                m2: 768,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "nemotron geometry up 2x4 tf_xup_2_4",
                threads: 128,
                tg_memory: 0,
                reserved: 128,
                m1: 128,
                m2: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "nemotron geometry down 2x2 tf_xdown_2_2",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                m1: 64,
                m2: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "nemotron geometry down 8x2 tf_xdown_8_2",
                threads: 64,
                tg_memory: 0,
                m1: 640,
                m2: 640,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "nemotron geometry down 4x4 tf_xdown_4_4",
                threads: 128,
                tg_memory: 0,
                m1: 768,
                m2: 768,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "nemotron geometry down 8x4 tf_xdown_8_4",
                threads: 128,
                tg_memory: 0,
                m1: 640,
                m2: 640,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "nemotron geometry down 4x1 tf_xdown_4_1",
                threads: 32,
                tg_memory: 0,
                m1: 768,
                m2: 768,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "nemotron geometry down 2x4 tf_xdown_2_4",
                threads: 128,
                tg_memory: 0,
                reserved: 128,
                m1: 128,
                m2: 128,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `bolt_records.zig`.
pub mod bolt_records {
    use super::*;

    /// Upstream: `bolt_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 16] {
        [
            MetalLaunch {
                name: "bolt gemv tf_gemv_bf16_bm4_tm4",
                threads: 128,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "bolt gemv tf_gemv_bf16_bm8_tm4",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "bolt route tf_route_topk",
                threads: 496,
                tg_memory: 8448,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "bolt combine tf_moe_combine_rows_lanes8",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "bolt group norm tf_nemotron_group_norm_xs_bolt_16",
                threads: 256,
                tg_memory: 2080,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "bolt group norm tf_nemotron_group_norm_xs_bolt_32",
                threads: 256,
                tg_memory: 2080,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "bolt group norm tf_nemotron_group_norm_xs_bolt_48",
                threads: 256,
                tg_memory: 2080,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "bolt group norm tf_nemotron_group_norm_xs_bolt_64",
                threads: 256,
                tg_memory: 2080,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "bolt group norm tf_nemotron_group_norm_xs_bolt_80",
                threads: 256,
                tg_memory: 2080,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "bolt group norm tf_nemotron_group_norm_xs_bolt_96",
                threads: 256,
                tg_memory: 2080,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "bolt group norm tf_nemotron_group_norm_xs_bolt_112",
                threads: 256,
                tg_memory: 2080,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "bolt group norm tf_nemotron_group_norm_xs_bolt_128",
                threads: 256,
                tg_memory: 2080,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "bolt add norm tf_nemotron_add_norm_xs_bolt",
                threads: 512,
                tg_memory: 8256,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "bolt add norm tf_nemotron_add_norm_moe_xs_bolt",
                threads: 512,
                tg_memory: 8256,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "bolt mamba conv tf_tree_conv_bolt",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "bolt mamba scan tf_tree_scan_bolt",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `inkling2_attention_metal_records.zig`.
pub mod inkling2_attention_metal_records {
    use super::*;

    /// Upstream: `inkling2_attention_metal_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 21] {
        [
            MetalLaunch {
                name: "metal inkling2 attention prep tf_ink2_prep",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 attention prep tree tf_ink2_prep_tree",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 attention prep batched tf_ink2_prep_batched",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 attention scalar tf_ink2_attn_scalar",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 attention decode fast tf_ink2_attn_decode_fast",
                threads: 128,
                tg_memory: 512,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 attention decode fast cached tf_ink2_attn_decode_fast_cached",
                threads: 128,
                tg_memory: 512,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 attention scalar tree tf_ink2_attn_scalar_tree",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 attention scalar gqa tf_ink2_attn_scalar_gqa",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 attention scalar gqa batched tf_ink2_attn_scalar_gqa_batched",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 attention sliding prompt tf_ink2_attn_sliding_prompt",
                threads: 256,
                tg_memory: 16384,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 attention merge tf_ink2_merge",
                threads: 128,
                tg_memory: 0,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 prompt m5 tf_ink2_attn_prompt",
                threads: 256,
                tg_memory: 32768,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 prompt pre-m5 tf_ink2_attn_prompt",
                threads: 256,
                tg_memory: 32768,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 prompt m5 depth raw tf_ink2_attn_depth_raw",
                threads: 256,
                tg_memory: 32768,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 prompt m5 depth fold tf_ink2_attn_depth_fold",
                threads: 128,
                tg_memory: 0,
                reserved: 128,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 prompt pre-m5 depth raw tf_ink2_attn_depth_raw",
                threads: 256,
                tg_memory: 32768,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 prompt pre-m5 depth fold tf_ink2_attn_depth_fold",
                threads: 128,
                tg_memory: 0,
                reserved: 128,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 prompt m5 tree prefix tf_ink2_attn_prompt_tree_prefix",
                threads: 256,
                tg_memory: 32768,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 prompt pre-m5 tree prefix tf_ink2_attn_prompt_tree_prefix",
                threads: 256,
                tg_memory: 32768,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 prompt m5 tree tail tf_ink2_attn_prompt_tree_tail",
                threads: 256,
                tg_memory: 32768,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 prompt pre-m5 tree tail tf_ink2_attn_prompt_tree_tail",
                threads: 256,
                tg_memory: 32768,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `flint_records.zig`.
pub mod flint_records {
    use super::*;

    /// Upstream: `flint_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 22] {
        [
            MetalLaunch {
                name: "flint glue tap fl_tap",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flint glue embed fl_embed",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flint glue norm fl_norm",
                threads: 256,
                tg_memory: 128,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flint glue swiglu fl_swiglu",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flint glue add fl_add",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flint glue moe_add fl_moe_add",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flint glue sort fl_sort",
                threads: 1024,
                tg_memory: 4096,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flint glue rows fl_rows_by_order",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flint glue route pick fl_route_pick",
                threads: 32,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flint glue decode partials fl_decode_vec",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flint glue decode merge fl_merge_vec",
                threads: 1024,
                tg_memory: 4096,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flint glue add_norm fl_add_norm",
                threads: 256,
                tg_memory: 128,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flint glue moe_add_norm fl_moe_add_norm",
                threads: 256,
                tg_memory: 128,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flint glue prep fl_prep",
                threads: 32,
                tg_memory: 1024,
                m1: 928,
                m2: 928,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flint glue swiglu_gu fl_swiglu_gu",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flint glue argmax fl_argmax",
                threads: 1024,
                tg_memory: 256,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flint nax attention sliding fl_prompt_attention",
                threads: 64,
                tg_memory: 9472,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flint nax attention full fl_prompt_attention",
                threads: 64,
                tg_memory: 9472,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "moe_route logits flint tf_route_logits",
                threads: 256,
                tg_memory: 512,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "moe_route logits glm tf_route_logits",
                threads: 256,
                tg_memory: 512,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "moe_route logits glm igate tf_route_logits",
                threads: 256,
                tg_memory: 512,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "moe_route logits step5 tf_route_logits",
                threads: 256,
                tg_memory: 512,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `h3_image_records.zig`.
pub mod h3_image_records {
    use super::*;

    /// Upstream: `h3_image_records.zig` `pub const encoder`.
    pub fn encoder() -> [MetalLaunch; 4] {
        [
            MetalLaunch {
                name: "minimax image encoder hie_conv",
                threads: 256,
                tg_memory: 16384,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "minimax image encoder hie_group_part",
                threads: 1024,
                tg_memory: 0,
                reserved: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "minimax image encoder hie_group_finish",
                threads: 1024,
                tg_memory: 0,
                reserved: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "minimax image encoder hie_norm_silu",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
        ]
    }

    /// Upstream: `h3_image_records.zig` `pub const prompt`.
    pub fn prompt() -> [MetalLaunch; 7] {
        [
            MetalLaunch {
                name: "minimax image prompt hp_gemm",
                threads: 128,
                tg_memory: 10240,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "minimax image prompt hp_norm",
                threads: 256,
                tg_memory: 32,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "minimax image prompt hp_heads",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "minimax image prompt hp_attention",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "minimax image prompt hp_glu",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "minimax image prompt hp_add",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "minimax image prompt hp_scatter_add",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
        ]
    }

    /// Upstream: `h3_image_records.zig` `pub const decoder`.
    pub fn decoder() -> [MetalLaunch; 8] {
        [
            MetalLaunch {
                name: "minimax image decoder h3d_post_quant",
                threads: 192,
                tg_memory: 0,
                reserved: 192,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "minimax image decoder h3d_embed",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "minimax image decoder h3d_rms_norm",
                threads: 256,
                tg_memory: 32,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "minimax image decoder h3d_layer_norm",
                threads: 256,
                tg_memory: 64,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "minimax image decoder h3d_gemm",
                threads: 128,
                tg_memory: 18432,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "minimax image decoder h3d_heads",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "minimax image decoder h3d_attention",
                threads: 256,
                tg_memory: 11264,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "minimax image decoder h3d_swiglu",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `glm_rows_records.zig`.
pub mod glm_rows_records {
    use super::*;

    /// Upstream: `glm_rows_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 26] {
        [
            MetalLaunch {
                name: "glm rows q2 glm_rows_q2",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm rows wide q2 glm_rows_wide_q2",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm rows q3 glm_rows_q3",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm rows wide q3 glm_rows_wide_q3",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm rows q4 glm_rows_q4",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm rows wide q4 glm_rows_wide_q4",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm rows q5 glm_rows_q5",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm rows wide q5 glm_rows_wide_q5",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm rows q6 glm_rows_q6",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm rows wide q6 glm_rows_wide_q6",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm rows q8 glm_rows_q8",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm rows wide q8 glm_rows_wide_q8",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm moe rows u q2 glm_moe_rows_u_q2_s8",
                threads: 512,
                tg_memory: 0,
                reserved: 512,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm moe rows glu u q2 glm_moe_rows_glu_u_q2_s8",
                threads: 512,
                tg_memory: 0,
                reserved: 512,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm moe rows u q3 glm_moe_rows_u_q3_s8",
                threads: 512,
                tg_memory: 0,
                reserved: 512,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm moe rows glu u q3 glm_moe_rows_glu_u_q3_s8",
                threads: 512,
                tg_memory: 0,
                reserved: 512,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm moe rows u q4 glm_moe_rows_u_q4_s8",
                threads: 512,
                tg_memory: 0,
                reserved: 512,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm moe rows glu u q4 glm_moe_rows_glu_u_q4_s8",
                threads: 512,
                tg_memory: 0,
                reserved: 512,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm moe rows u q5 glm_moe_rows_u_q5_s8",
                threads: 512,
                tg_memory: 0,
                reserved: 512,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm moe rows glu u q5 glm_moe_rows_glu_u_q5_s8",
                threads: 512,
                tg_memory: 0,
                reserved: 512,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm moe rows u q6 glm_moe_rows_u_q6_s8",
                threads: 512,
                tg_memory: 0,
                reserved: 512,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm moe rows glu u q6 glm_moe_rows_glu_u_q6_s8",
                threads: 512,
                tg_memory: 0,
                reserved: 512,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm moe rows u q8 glm_moe_rows_u_q8_s8",
                threads: 512,
                tg_memory: 0,
                reserved: 512,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm moe rows glu u q8 glm_moe_rows_glu_u_q8_s8",
                threads: 512,
                tg_memory: 0,
                reserved: 512,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm moe rows u f8 glm_moe_rows_u_f8_s8",
                threads: 512,
                tg_memory: 0,
                reserved: 512,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm moe rows glu u f8 glm_moe_rows_glu_u_f8_s8",
                threads: 512,
                tg_memory: 0,
                reserved: 512,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `moss_image_records.zig`.
pub mod moss_image_records {
    use super::*;

    /// Upstream: `moss_image_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 28] {
        [
            MetalLaunch {
                name: "moss image gemm custom_kernel_tf_gemm_splitk_nax_bf16_n_t_n_t_64_64_256_2_2_bfloat16_t_bfloat16_t_int32_t_float",
                threads: 128,
                tg_memory: 0,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "moss image gemm custom_kernel_tf_gemm_splitk_nax_bf16_n_t_t_t_64_64_256_2_2_bfloat16_t_bfloat16_t_int32_t_float",
                threads: 128,
                tg_memory: 0,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "moss image mi_norm",
                threads: 256,
                tg_memory: 144,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "moss image mi_qk",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "moss image mi_situ",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "moss image mi_gate_add",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "moss image mi_bias",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "moss image mi_attention_00",
                threads: 128,
                tg_memory: 0,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "moss image mi_attention_01",
                threads: 128,
                tg_memory: 0,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "moss image mi_attention_11",
                threads: 128,
                tg_memory: 0,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "moss image me_norm",
                threads: 256,
                tg_memory: 144,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "moss image me_head",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "moss image me_attention",
                threads: 256,
                tg_memory: 144,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "moss image me_gate",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "moss image me_silu_mul",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "moss image me_conv",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "moss image me_gdn_prep",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "moss image me_gdn",
                threads: 128,
                tg_memory: 1024,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "moss image me_gated_norm",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "moss image decoder md_unpack",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "moss image decoder md_conv",
                threads: 128,
                tg_memory: 26624,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "moss image decoder md_wino",
                threads: 512,
                tg_memory: 32768,
                reserved: 512,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "moss image decoder md_wino_32",
                threads: 512,
                tg_memory: 32768,
                reserved: 512,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "moss image decoder md_norm",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "moss image decoder md_group_part",
                threads: 384,
                tg_memory: 1536,
                reserved: 384,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "moss image decoder md_group_finish",
                threads: 1024,
                tg_memory: 0,
                reserved: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "moss image decoder md_attention",
                threads: 128,
                tg_memory: 5168,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "moss image decoder md_pixels",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
        ]
    }
}

#[cfg(test)]
mod metal_inkling2_dense_metal_records {
    use super::*;

    #[test]
    fn the_metal_batch_is_whole() {
        assert_eq!(inkling2_dense_metal_records::records().len(), 7);
        assert_eq!(inkling2_mma_metal_records::records().len(), 8);
        assert_eq!(metal_pair_records::records().len(), 4);
        assert_eq!(nemotron_pages_records::records().len(), 8);
        assert_eq!(inkling2_experts_metal_records::records().len(), 12);
        assert_eq!(nemotron_experts_records::records().len(), 20);
        assert_eq!(bolt_records::records().len(), 16);
        assert_eq!(inkling2_attention_metal_records::records().len(), 21);
        assert_eq!(flint_records::records().len(), 22);
        assert_eq!(h3_image_records::encoder().len(), 4);
        assert_eq!(h3_image_records::prompt().len(), 7);
        assert_eq!(h3_image_records::decoder().len(), 8);
        assert_eq!(glm_rows_records::records().len(), 26);
        assert_eq!(moss_image_records::records().len(), 28);
    }
}

/// Upstream: `fsr_records.zig`.
pub mod fsr_records {
    use super::*;

    /// Upstream: `fsr_records.zig:3  pub const route_memory`.
    pub const ROUTE_MEMORY: u32 = 2 * 320 * 4;
    /// Upstream: `fsr_records.zig:4  pub const gather_memory`.
    pub const GATHER_MEMORY: u32 = 64 * (64 + 16 / 2) * 2;

    /// Upstream: `fsr_records.zig:5  pub const metal`.
    pub fn metal() -> [MetalLaunch; 15] {
        [
            MetalLaunch {
                name: "flashnext FSR recorded custom_kernel_qa_expert_gateup_fd30a642315017a8_bfloat16_t_float_uint32_t_bfloat16_t_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_bfloat16_t_uint32_t_float",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext FSR recorded custom_kernel_qa_expert_down_y_346a3e7c6008e1ac_bfloat16_t_uint32_t_uint32_t_bfloat16_t_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_int32_tc_bfloat16_t",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext FSR fz_xgu",
                threads: 128,
                tg_memory: 0,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext FSR fz_xdown",
                threads: 128,
                tg_memory: 0,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext FSR fz_route",
                threads: 512,
                tg_memory: 2560,
                reserved: 512,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext FSR tf_gather_qmm6_nax_32",
                threads: 128,
                tg_memory: 9216,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext FSR tf_gather_qmm6_nax_64",
                threads: 128,
                tg_memory: 9216,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext FSR tf_gather_qmm6_nax_128",
                threads: 128,
                tg_memory: 9216,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext FSR tf_gather_gu6_nax_32",
                threads: 128,
                tg_memory: 18432,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext FSR tf_gather_gu6_nax_64",
                threads: 128,
                tg_memory: 18432,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext FSR tf_gather_qmmw_nax_32",
                threads: 128,
                tg_memory: 9216,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext FSR tf_gather_qmmw_nax_64",
                threads: 128,
                tg_memory: 9216,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext FSR tf_gather_qmmw_nax_128",
                threads: 128,
                tg_memory: 9216,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext FSR tf_gather_guw_nax_32",
                threads: 128,
                tg_memory: 18432,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext FSR tf_gather_guw_nax_64",
                threads: 128,
                tg_memory: 18432,
                reserved: 128,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `prompt_index_records.zig`.
pub mod prompt_index_records {
    use super::*;

    /// Upstream: `prompt_index_records.zig:4  pub const metal`.
    pub fn metal() -> [MetalLaunch; 10] {
        [
            MetalLaunch {
                name: "flashnext prompt index tf_gather_qmmw_nax_32",
                threads: 128,
                tg_memory: 9216,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext prompt index tf_gather_qmmw_nax_64",
                threads: 128,
                tg_memory: 9216,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext prompt index tf_gather_qmmw_nax_128",
                threads: 128,
                tg_memory: 9216,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext prompt index tf_gather_guw_nax_32",
                threads: 128,
                tg_memory: 18432,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext prompt index tf_gather_guw_nax_64",
                threads: 128,
                tg_memory: 18432,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext grouped index gx_pick",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext grouped index gx_list",
                threads: 512,
                tg_memory: 7488,
                reserved: 512,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext grouped index gx_gateup",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext grouped index gx_down_one",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext grouped index gx_down_tile",
                threads: 64,
                tg_memory: 1280,
                reserved: 64,
                ..MetalLaunch::default()
            },
        ]
    }
}

#[cfg(test)]
mod fsr_tests {
    use super::*;

    /// The derived shared-memory constants and both tables.
    #[test]
    fn the_gather_tables_are_whole() {
        assert_eq!(fsr_records::GATHER_MEMORY, 9216);
        assert_eq!(fsr_records::ROUTE_MEMORY, 2560);
        assert_eq!(fsr_records::metal().len(), 15);
        assert_eq!(prompt_index_records::metal().len(), 10);
        assert_eq!(
            prompt_index_records::metal()[0].tg_memory,
            fsr_records::GATHER_MEMORY
        );
    }
}
