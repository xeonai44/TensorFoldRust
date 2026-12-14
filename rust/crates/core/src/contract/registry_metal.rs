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

    /// Upstream: `h3_image_records.zig:29  pub const records`.
    pub fn records() -> Vec<MetalLaunch> {
        let mut out = encoder().to_vec();
        out.extend_from_slice(&prompt());
        out.extend_from_slice(&decoder());
        out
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

/// Upstream: `qwen27_prompt_records.zig`.
pub mod qwen27_prompt_records {
    use super::*;

    /// Upstream: `qwen27_prompt_records.zig` `pub const causal_records`.
    pub fn causal_records() -> [MetalLaunch; 4] {
        [
            MetalLaunch {
                name: "qwen27 prompt tensor q27_attn_prompt_8",
                threads: 256,
                tg_memory: 16384,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen27 prompt tensor q27_attn_prompt_masked_8",
                threads: 256,
                tg_memory: 16384,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen27 prompt paged tensor q27_attn_prompt_8",
                threads: 256,
                tg_memory: 16384,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "qwen27 prompt paged tensor q27_attn_prompt_masked_8",
                threads: 256,
                tg_memory: 16384,
                offline: false,
                ..MetalLaunch::default()
            },
        ]
    }

    /// The 32 matrix-pipeline launches, two functions a form.
    ///
    /// Upstream: `qwen27_prompt_records.zig:16  fn build`.
    fn build() -> [MetalLaunch; 32] {
        [
        MetalLaunch {
            name: "qwen27 prompt sg contiguous g6h4 q27_attn_prompt_sg_8",
            threads: 256,
            tg_memory: 16384,
            offline: true,
            adapts: true,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen27 prompt sg contiguous g6h4 q27_attn_prompt_sg_masked_8",
            threads: 256,
            tg_memory: 16384,
            offline: true,
            adapts: true,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen27 prompt sg contiguous g6h2 q27_attn_prompt_sg_8",
            threads: 256,
            tg_memory: 16384,
            offline: true,
            adapts: true,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen27 prompt sg contiguous g6h2 q27_attn_prompt_sg_masked_8",
            threads: 256,
            tg_memory: 16384,
            offline: true,
            adapts: true,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen27 prompt sg contiguous g16h2 q27_attn_prompt_sg_8",
            threads: 256,
            tg_memory: 16384,
            offline: true,
            adapts: true,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen27 prompt sg contiguous g16h2 q27_attn_prompt_sg_masked_8",
            threads: 256,
            tg_memory: 16384,
            offline: true,
            adapts: true,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen27 prompt sg contiguous g4h4 q27_attn_prompt_sg_8",
            threads: 256,
            tg_memory: 16384,
            offline: true,
            adapts: true,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen27 prompt sg contiguous g4h4 q27_attn_prompt_sg_masked_8",
            threads: 256,
            tg_memory: 16384,
            offline: true,
            adapts: true,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen27 prompt sg paged g6h4 q27_attn_prompt_sg_8",
            threads: 256,
            tg_memory: 16384,
            offline: true,
            adapts: true,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen27 prompt sg paged g6h4 q27_attn_prompt_sg_masked_8",
            threads: 256,
            tg_memory: 16384,
            offline: true,
            adapts: true,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen27 prompt sg paged g6h2 q27_attn_prompt_sg_8",
            threads: 256,
            tg_memory: 16384,
            offline: true,
            adapts: true,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen27 prompt sg paged g6h2 q27_attn_prompt_sg_masked_8",
            threads: 256,
            tg_memory: 16384,
            offline: true,
            adapts: true,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen27 prompt sg paged g16h2 q27_attn_prompt_sg_8",
            threads: 256,
            tg_memory: 16384,
            offline: true,
            adapts: true,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen27 prompt sg paged g16h2 q27_attn_prompt_sg_masked_8",
            threads: 256,
            tg_memory: 16384,
            offline: true,
            adapts: true,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen27 prompt sg paged g4h4 q27_attn_prompt_sg_8",
            threads: 256,
            tg_memory: 16384,
            offline: true,
            adapts: true,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen27 prompt sg paged g4h4 q27_attn_prompt_sg_masked_8",
            threads: 256,
            tg_memory: 16384,
            offline: true,
            adapts: true,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen27 prompt m5 contiguous g6h4 q27_attn_prompt_8",
            threads: 256,
            tg_memory: 16384,
            offline: false,
            adapts: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen27 prompt m5 contiguous g6h4 q27_attn_prompt_masked_8",
            threads: 256,
            tg_memory: 16384,
            offline: false,
            adapts: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen27 prompt m5 contiguous g6h2 q27_attn_prompt_8",
            threads: 256,
            tg_memory: 16384,
            offline: false,
            adapts: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen27 prompt m5 contiguous g6h2 q27_attn_prompt_masked_8",
            threads: 256,
            tg_memory: 16384,
            offline: false,
            adapts: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen27 prompt m5 contiguous g16h2 q27_attn_prompt_8",
            threads: 256,
            tg_memory: 16384,
            offline: false,
            adapts: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen27 prompt m5 contiguous g16h2 q27_attn_prompt_masked_8",
            threads: 256,
            tg_memory: 16384,
            offline: false,
            adapts: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen27 prompt m5 contiguous g4h4 q27_attn_prompt_8",
            threads: 256,
            tg_memory: 16384,
            offline: false,
            adapts: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen27 prompt m5 contiguous g4h4 q27_attn_prompt_masked_8",
            threads: 256,
            tg_memory: 16384,
            offline: false,
            adapts: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen27 prompt m5 paged g6h4 q27_attn_prompt_8",
            threads: 256,
            tg_memory: 16384,
            offline: false,
            adapts: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen27 prompt m5 paged g6h4 q27_attn_prompt_masked_8",
            threads: 256,
            tg_memory: 16384,
            offline: false,
            adapts: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen27 prompt m5 paged g6h2 q27_attn_prompt_8",
            threads: 256,
            tg_memory: 16384,
            offline: false,
            adapts: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen27 prompt m5 paged g6h2 q27_attn_prompt_masked_8",
            threads: 256,
            tg_memory: 16384,
            offline: false,
            adapts: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen27 prompt m5 paged g16h2 q27_attn_prompt_8",
            threads: 256,
            tg_memory: 16384,
            offline: false,
            adapts: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen27 prompt m5 paged g16h2 q27_attn_prompt_masked_8",
            threads: 256,
            tg_memory: 16384,
            offline: false,
            adapts: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen27 prompt m5 paged g4h4 q27_attn_prompt_8",
            threads: 256,
            tg_memory: 16384,
            offline: false,
            adapts: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "qwen27 prompt m5 paged g4h4 q27_attn_prompt_masked_8",
            threads: 256,
            tg_memory: 16384,
            offline: false,
            adapts: false,
            ..MetalLaunch::default()
        },
        ]
    }

    /// Upstream: `qwen27_prompt_records.zig:7  pub const records`.
    pub fn records() -> Vec<MetalLaunch> {
        let mut out = build().to_vec();
        out.extend_from_slice(&causal_records());
        out
    }
}

/// Upstream: `ricursive_records.zig`.
pub mod ricursive_records {
    use super::*;

    /// Upstream: `ricursive_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 29] {
        [
            MetalLaunch {
                name: "ricursive glue rc_embed",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "ricursive glue rc_add_norm",
                threads: 256,
                tg_memory: 256,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "ricursive glue rc_prep",
                threads: 32,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "ricursive glue rc_gate",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "ricursive glue rc_silu_clamp",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "ricursive glue rc_decode_vec",
                threads: 320,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "ricursive attention rc_prompt_attention",
                threads: 64,
                tg_memory: 9472,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "ricursive fp4 rc_fp4_matvec_1",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "ricursive fp4 rc_fp4_matvec_2",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "ricursive fp4 rc_fp4_matvec_4",
                threads: 256,
                tg_memory: 0,
                m1: 768,
                m2: 768,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "ricursive fp4 rc_fp4_matvec_8",
                threads: 256,
                tg_memory: 0,
                m1: 512,
                m2: 512,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "ricursive fp4 rc_fp4_matvec_16",
                threads: 256,
                tg_memory: 0,
                m1: 448,
                m2: 448,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "ricursive fp4 rc_fp4_matvec_32",
                threads: 256,
                tg_memory: 0,
                m1: 448,
                m2: 448,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "ricursive fp4 rc_fp4_dequant",
                threads: 256,
                tg_memory: 0,
                m1: 832,
                m2: 832,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "ricursive fp4 gemm rc_fp4_gemm_00",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "ricursive fp4 gemm rc_fp4_gemm_01",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "ricursive fp4 gemm rc_fp4_gemm_10",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "ricursive fp4 gemm rc_fp4_gemm_11",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "ricursive sample tf_sample_full",
                threads: 1024,
                tg_memory: 9760,
                reserved: 1024,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "ricursive dflash2 rc_tap",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "ricursive dflash2 rc_df_norm",
                threads: 256,
                tg_memory: 128,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "ricursive dflash2 rc_df_norm16",
                threads: 256,
                tg_memory: 128,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "ricursive dflash2 rc_df_embed",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "ricursive dflash2 rc_df_prep",
                threads: 32,
                tg_memory: 512,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "ricursive dflash2 rc_df_conv",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "ricursive dflash2 rc_df_silu",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "ricursive dflash2 rc_df_vec",
                threads: 320,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "ricursive dflash2 rc_df_topk",
                threads: 1024,
                tg_memory: 16384,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "ricursive dflash2 rc_df_walk",
                threads: 256,
                tg_memory: 1040,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `inkling2_glue_metal_records.zig`.
pub mod inkling2_glue_metal_records {
    use super::*;

    /// Upstream: `inkling2_glue_metal_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 38] {
        [
            MetalLaunch {
                name: "metal inkling2 glue embed_norm tf_inkling2_embed_norm",
                threads: 256,
                tg_memory: 48,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 glue ar tf_inkling2_ar",
                threads: 256,
                tg_memory: 368,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 glue cached_ar tf_inkling2_cached_ar",
                threads: 256,
                tg_memory: 240,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 glue block_inv_rms tf_inkling2_block_inv_rms",
                threads: 256,
                tg_memory: 32,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 glue attn_partial_ar tf_inkling2_attn_partial_ar",
                threads: 256,
                tg_memory: 272,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 glue mlp_partial_ar tf_inkling2_mlp_partial_ar",
                threads: 256,
                tg_memory: 240,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 glue norm_bf16 tf_inkling2_norm_bf16",
                threads: 256,
                tg_memory: 32,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 glue attn_partial_ar_norm tf_inkling2_attn_partial_ar_norm",
                threads: 256,
                tg_memory: 272,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 glue mlp_partial_ar_norm tf_inkling2_mlp_partial_ar_norm",
                threads: 256,
                tg_memory: 240,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 glue conv_static tf_inkling2_conv_static",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 glue conv_dynamic tf_inkling2_conv_dynamic",
                threads: 256,
                tg_memory: 128,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 glue kv_conv_static tf_inkling2_kv_conv_static",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 glue kv_conv_dynamic tf_inkling2_kv_conv_dynamic",
                threads: 256,
                tg_memory: 128,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 glue router tf_inkling2_router",
                threads: 256,
                tg_memory: 1616,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 glue swiglu tf_inkling2_swiglu",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 glue logits tf_inkling2_logits",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 glue expert_pick tf_inkling2_expert_pick",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 glue expert_combine tf_inkling2_expert_combine",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 glue argmax tf_ink2_argmax",
                threads: 1024,
                tg_memory: 256,
                reserved: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 glue route_scores tf_inkling2_route_scores",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 glue route_select tf_inkling2_route_select",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 glue dense4_1 tf_ink2_dense4_1",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 glue dense4_2 tf_ink2_dense4_2",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 glue dense4_4 tf_ink2_dense4_4",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 glue dense4_8 tf_ink2_dense4_8",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 glue dense4_16 tf_ink2_dense4_16",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 glue dense4_32 tf_ink2_dense4_32",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 glue dense6_1 tf_ink2_dense6_1",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 glue dense6_2 tf_ink2_dense6_2",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 glue dense6_4 tf_ink2_dense6_4",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 glue dense6_8 tf_ink2_dense6_8",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 glue dense6_16 tf_ink2_dense6_16",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 glue dense6_32 tf_ink2_dense6_32",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 glue logits_r4 tf_inkling2_coalesced_logits_r4",
                threads: 128,
                tg_memory: 5248,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 glue logits_r8 tf_inkling2_coalesced_logits_r8",
                threads: 128,
                tg_memory: 6272,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 glue logits_r16 tf_inkling2_coalesced_logits_r16",
                threads: 128,
                tg_memory: 8320,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 glue logits_r32 tf_inkling2_coalesced_logits_r32",
                threads: 256,
                tg_memory: 12416,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 glue conv_dynamic_segs tf_inkling2_conv_dynamic_segs",
                threads: 256,
                tg_memory: 128,
                reserved: 256,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `flashnext_35b_records.zig`.
pub mod flashnext_35b_records {
    use super::*;

    /// Upstream: `flashnext_35b_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 43] {
        [
            MetalLaunch {
                name: "flashnext 35b decode qa_embed_rows 8b/g64 custom_kernel_qa_embed_rows_ff07df15b2c8240b_uint32_t_uint32_t_bfloat16_t_bfloat16_t_bfloat16_t",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext 35b decode qa_ple_lookup 8b/g64 custom_kernel_qa_ple_lookup_c9861329fad34fa4_uint32_t_uint32_t_uint32_t_bfloat16_t_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_bfloat16_t",
                threads: 128,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext 35b decode q4_ple_gate custom_kernel_q4_ple_gate_6b4b48a5b2338042_bfloat16_t_bfloat16_t_float_float_float_floatc_bfloat16_t_bfloat16_t",
                threads: 256,
                tg_memory: 96,
                m1: 896,
                m2: 896,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext 35b decode q4_ple_conv custom_kernel_q4_ple_conv_f30f7bbf4be76b4e_bfloat16_t_float_bfloat16_t_bfloat16_t_bfloat16_t",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext 35b decode q4_hc_norm_none custom_kernel_q4_hc_norm_none_4e0640a899baccfe_bfloat16_t_bfloat16_t_float",
                threads: 256,
                tg_memory: 128,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext 35b decode q4_hc_norm_plain custom_kernel_q4_hc_norm_plain_5c1ff86fb3418a23_bfloat16_t_bfloat16_t_bfloat16_t_bfloat16_t_float",
                threads: 256,
                tg_memory: 128,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext 35b decode q4_hc_norm_grouped custom_kernel_q4_hc_norm_grouped_07247b697e2950aa_bfloat16_t_bfloat16_t_bfloat16_t_float_float_bfloat16_t_float",
                threads: 256,
                tg_memory: 128,
                m1: 928,
                m2: 928,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext 35b decode qa_hc_down_row ahc 8b/g64 custom_kernel_qa_hc_down_row_c0844985c18debc0_bfloat16_t_float_float_uint32_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float",
                threads: 1024,
                tg_memory: 9344,
                reserved: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext 35b decode qa_hc_down_row mix 8b/g64 custom_kernel_qa_hc_down_row_85069d94acd4e9c1_bfloat16_t_float_float_uint32_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float",
                threads: 1024,
                tg_memory: 9344,
                reserved: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext 35b decode qa_hc_down_mma ahc 8b/g64 custom_kernel_qa_hc_down_mma_8109b1736382e7e0_bfloat16_t_float_float_uint32_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float",
                threads: 256,
                tg_memory: 2176,
                m1: 896,
                m2: 896,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext 35b decode qa_hc_down_mma mix 8b/g64 custom_kernel_qa_hc_down_mma_95e91baff920cd60_bfloat16_t_float_float_uint32_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float",
                threads: 256,
                tg_memory: 2176,
                m1: 896,
                m2: 896,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext 35b decode qa_hc_up_row ahc 8b/g64 custom_kernel_qa_hc_up_row_1e87f3c82e93adaa_bfloat16_t_float_float_float_uint32_t_bfloat16_t_bfloat16_t_floatc_int32_tc_bfloat16_t_bfloat16_t",
                threads: 256,
                tg_memory: 2208,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext 35b decode qa_hc_up_row mix 8b/g64 custom_kernel_qa_hc_up_row_bc634afbd2016a85_bfloat16_t_float_float_float_uint32_t_bfloat16_t_bfloat16_t_floatc_int32_tc_bfloat16_t_bfloat16_t",
                threads: 256,
                tg_memory: 2208,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext 35b decode qa_hc_up_mma ahc 3-4 rows 8b/g64 custom_kernel_qa_hc_up_mma_5dcbb2ccf20c6d91_bfloat16_t_float_float_float_uint32_t_bfloat16_t_bfloat16_t_floatc_int32_tc_bfloat16_t_bfloat16_t",
                threads: 128,
                tg_memory: 9344,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext 35b decode qa_hc_up_mma ahc 5-16 rows 8b/g64 custom_kernel_qa_hc_up_mma_29397929facfdff7_bfloat16_t_float_float_float_uint32_t_bfloat16_t_bfloat16_t_floatc_int32_tc_bfloat16_t_bfloat16_t",
                threads: 128,
                tg_memory: 10368,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext 35b decode qa_hc_up_mma mix 3-4 rows 8b/g64 custom_kernel_qa_hc_up_mma_baf373fed50f01d7_bfloat16_t_float_float_float_uint32_t_bfloat16_t_bfloat16_t_floatc_int32_tc_bfloat16_t_bfloat16_t",
                threads: 128,
                tg_memory: 9344,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext 35b decode qa_hc_up_mma mix 5-16 rows 8b/g64 custom_kernel_qa_hc_up_mma_68e89dda67027c57_bfloat16_t_float_float_float_uint32_t_bfloat16_t_bfloat16_t_floatc_int32_tc_bfloat16_t_bfloat16_t",
                threads: 128,
                tg_memory: 10368,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext 35b decode q4_gdn_pipe custom_kernel_q4_gdn_pipe_bf57ffcc8e75e07f_bfloat16_t_bfloat16_t_float_bfloat16_t_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_bfloat16_t_bfloat16_t_float",
                threads: 1024,
                tg_memory: 8240,
                reserved: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext 35b decode q4_gdn_step custom_kernel_q4_gdn_step_af87f500308a9afb_bfloat16_t_bfloat16_t_float_bfloat16_t_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_bfloat16_t_bfloat16_t_float",
                threads: 1024,
                tg_memory: 2064,
                reserved: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext 35b decode q4_attn_prep custom_kernel_q4_attn_prep_63a42a6cd8e0434a_bfloat16_t_int32_t_float_float_float_floatc_floatc_bfloat16_t_bfloat16_t_bfloat16_t",
                threads: 256,
                tg_memory: 1056,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext 35b decode q4_attn_parts custom_kernel_q4_attn_parts_f6b4ffe8e2609998_bfloat16_t_bfloat16_t_bfloat16_t_int32_t_int32_t_int32_t_floatc_float_float",
                threads: 256,
                tg_memory: 8256,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext 35b decode q4_attn_merge_gate custom_kernel_q4_attn_merge_gate_7070840cd3c22e98_float_float_bfloat16_t_bfloat16_t",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext 35b decode q4_router_float custom_kernel_q4_router_float_68e59b1069c61a07_bfloat16_t_bfloat16_t_int32_tc_float",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext 35b decode qa_expert_gateup 8b/g64 custom_kernel_qa_expert_gateup_fd30a642315017a8_bfloat16_t_float_uint32_t_bfloat16_t_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_bfloat16_t_uint32_t_float",
                threads: 64,
                tg_memory: 0,
                m1: 832,
                m2: 832,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext 35b decode qa_expert_down_y 8b/g64 custom_kernel_qa_expert_down_y_346a3e7c6008e1ac_bfloat16_t_uint32_t_uint32_t_bfloat16_t_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_int32_tc_bfloat16_t",
                threads: 64,
                tg_memory: 0,
                m1: 832,
                m2: 832,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext 35b decode fz_gdn",
                threads: 1024,
                tg_memory: 16704,
                reserved: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext 35b decode fz_kv_write",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext 35b decode fz_bcast_add",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext 35b prefill pf_hc_normed",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext 35b prefill pf_hc_act",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext 35b prefill pf_hc_mix",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext 35b prefill pf_router",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext 35b prefill pf_route",
                threads: 32,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext 35b prefill pf_offsets",
                threads: 256,
                tg_memory: 1024,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext 35b prefill pf_gather_rows",
                threads: 64,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext 35b prefill pf_scatter_y",
                threads: 64,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext 35b prefill pf_gdn_pre",
                threads: 128,
                tg_memory: 528,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext 35b prefill pf_gdn_scan",
                threads: 1024,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext 35b prefill pf_gdn_scan4",
                threads: 256,
                tg_memory: 0,
                m1: 640,
                m2: 640,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext 35b prefill pf_gdn_scan8",
                threads: 256,
                tg_memory: 0,
                m1: 384,
                m2: 384,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext 35b prefill pf_gdn_post",
                threads: 128,
                tg_memory: 528,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext 35b prefill attention tf_sattn_nax",
                threads: 128,
                tg_memory: 8192,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "flashnext 35b prefill attention tf_attn256_nax",
                threads: 128,
                tg_memory: 0,
                offline: false,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `glm_launch_records.zig`.
pub mod glm_launch_records {
    use super::*;

    /// Upstream: `glm_launch_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 34] {
        [
            MetalLaunch {
                name: "glm launch select glm_select_mark",
                threads: 256,
                tg_memory: 8240,
                m1: 832,
                m2: 832,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm launch select glm_select_merge",
                threads: 512,
                tg_memory: 26768,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm launch kda glm_kda_window",
                threads: 1024,
                tg_memory: 14464,
                reserved: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm launch kda glm_kda_window_tp",
                threads: 1024,
                tg_memory: 14464,
                reserved: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm launch kda glm_kda_parts",
                threads: 512,
                tg_memory: 9312,
                reserved: 512,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm launch kda glm_kda_norm",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm launch attn glm_latent_scores_rows",
                threads: 32,
                tg_memory: 0,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm launch attn glm_latent_values_rows",
                threads: 32,
                tg_memory: 0,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm launch softmax glm_softmax_rows",
                threads: 512,
                tg_memory: 256,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm launch hc tf_hc_expand_mix",
                threads: 256,
                tg_memory: 800,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm launch hc tf_hc_first_mix",
                threads: 256,
                tg_memory: 800,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm launch hc tf_hc_expand_mix_parts",
                threads: 256,
                tg_memory: 160,
                m1: 928,
                m2: 928,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm launch hc tf_hc_first_mix_parts",
                threads: 256,
                tg_memory: 160,
                m1: 928,
                m2: 928,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm launch hc tf_hc_expand_inplace",
                threads: 1024,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm launch hc tf_hc_expand_mix_moe",
                threads: 256,
                tg_memory: 800,
                m1: 832,
                m2: 832,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm launch hc tf_hc_expand_mix_parts_moe",
                threads: 256,
                tg_memory: 160,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm launch hc tf_hc_split",
                threads: 1024,
                tg_memory: 128,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm launch experts two glm_moe_gateup_0",
                threads: 128,
                tg_memory: 0,
                m1: 704,
                m2: 704,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm launch experts two glm_moe_down_0",
                threads: 32,
                tg_memory: 0,
                m1: 896,
                m2: 896,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm launch experts four glm_moe_gateup_0",
                threads: 512,
                tg_memory: 0,
                m1: 704,
                m2: 704,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm launch experts four glm_moe_down_0",
                threads: 512,
                tg_memory: 0,
                m1: 832,
                m2: 832,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm launch experts pick glm_moe_gateup_0",
                threads: 32,
                tg_memory: 0,
                m1: 704,
                m2: 704,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm launch experts pick glm_moe_down_0",
                threads: 32,
                tg_memory: 0,
                m1: 896,
                m2: 896,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm launch route router glm_route_logits_one",
                threads: 256,
                tg_memory: 128,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm launch route igate glm_route_logits_one",
                threads: 256,
                tg_memory: 128,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm launch picks glm tf_route_select",
                threads: 512,
                tg_memory: 5312,
                m1: 896,
                m2: 896,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm launch picks step5 tf_route_select",
                threads: 512,
                tg_memory: 6336,
                m1: 832,
                m2: 832,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm launch mla norms glm_mla_norms",
                threads: 384,
                tg_memory: 144,
                m1: 928,
                m2: 928,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm launch prompt experts glm_gather_glu_32",
                threads: 128,
                tg_memory: 9728,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm launch prompt experts glm_gather_glu_64",
                threads: 128,
                tg_memory: 9728,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm launch prompt experts glm_gather_scatter_32",
                threads: 128,
                tg_memory: 9728,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm launch prompt experts glm_gather_scatter_64",
                threads: 128,
                tg_memory: 9728,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm launch prompt dense glm_mm_grouped",
                threads: 128,
                tg_memory: 9728,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "glm launch index glm_index_scores_nax",
                threads: 256,
                tg_memory: 18432,
                offline: false,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `inkling2_exl3_units_metal_records.zig`.
pub mod inkling2_exl3_units_metal_records {
    use super::*;

    /// Upstream: `inkling2_exl3_units_metal_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 33] {
        [
            MetalLaunch {
                name: "metal inkling2 exl3_units tf_exl3_down_units",
                threads: 256,
                tg_memory: 16384,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 exl3_units tf_exl3_gu_units",
                threads: 256,
                tg_memory: 16384,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 exl3_units tf_exl3_matmul_route32",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 exl3_units tf_exl3_pre_m5_gu",
                threads: 128,
                tg_memory: 6272,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 exl3_units tf_exl3_pre_m5_matmul",
                threads: 128,
                tg_memory: 6272,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 exl3_units tf_exl3_prefill_2d_m128_n32",
                threads: 256,
                tg_memory: 8192,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 exl3_units tf_exl3_prefill_2d_m128_n64",
                threads: 512,
                tg_memory: 16384,
                reserved: 512,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 exl3_units tf_exl3_prefill_w6",
                threads: 256,
                tg_memory: 8192,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 exl3_units tf_exl3_slc_cold_down_bf16",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 exl3_units tf_exl3_slc_combine_bf16",
                threads: 128,
                tg_memory: 0,
                reserved: 128,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 exl3_units tf_exl3_slc_deq_rm",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 exl3_units tf_exl3_slc_down_bf16_m64",
                threads: 256,
                tg_memory: 32768,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 exl3_units tf_exl3_slc_gate_m64",
                threads: 256,
                tg_memory: 32768,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 exl3_units tf_exl3_slc_gather_batch",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 exl3_units tf_exl3_slc_plan_batches",
                threads: 128,
                tg_memory: 3104,
                reserved: 128,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 exl3_units tf_exl3_slc_up_swiglu_m64",
                threads: 256,
                tg_memory: 32768,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 exl3_units tf_exl3_units_combine",
                threads: 256,
                tg_memory: 4096,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 exl3_units tf_exl3_units_combine_pfast",
                threads: 128,
                tg_memory: 0,
                reserved: 128,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 exl3_units tf_exl3_units_combine_vec4_sorted_f32",
                threads: 128,
                tg_memory: 0,
                reserved: 128,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 exl3_units tf_exl3_units_combine_zero",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 exl3_units tf_exl3_units_compact",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 exl3_units tf_exl3_units_compact_2d_m128",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 exl3_units tf_exl3_units_compact_w6",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 exl3_units tf_exl3_units_swiglu",
                threads: 64,
                tg_memory: 1024,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 exl3_units tf_exl3_units_swiglu_rot",
                threads: 64,
                tg_memory: 1280,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 exl3_units tf_exl3_units_swiglu_rot_pfast",
                threads: 128,
                tg_memory: 0,
                reserved: 128,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 exl3_units tf_exl3_units_swiglu_rot_vec4_f32",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 exl3_units tf_exl3_units_swiglu_rot_zero",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 exl3_units tf_exl3_units_v3_8kb",
                threads: 256,
                tg_memory: 8192,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 exl3_units tf_exl3_units_v3_m1_1kb",
                threads: 256,
                tg_memory: 1024,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 exl3_units tf_exl3_units_v3_m2_2kb",
                threads: 256,
                tg_memory: 2048,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 exl3_units tf_exl3_units_v3_m4_4kb",
                threads: 256,
                tg_memory: 4096,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2 exl3_units tf_exl3_units_v3_m8_8kb",
                threads: 256,
                tg_memory: 8192,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `inkling2_exl3_draft_metal_records.zig`.
pub mod inkling2_exl3_draft_metal_records {
    use super::*;

    /// Upstream: `inkling2_exl3_draft_metal_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 82] {
        [
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_base df_conv",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_fuse df_conv0_xsum",
                threads: 64,
                tg_memory: 128,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_fuse df_conv1_norm",
                threads: 256,
                tg_memory: 128,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_fuse df_conv1_norm_trim_xsum",
                threads: 256,
                tg_memory: 4736,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_fuse df_conv1_norm_xsum",
                threads: 256,
                tg_memory: 4736,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_attn_fast df_draft_direct1_batch_xsum",
                threads: 128,
                tg_memory: 1024,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_attn_fast df_draft_direct1_xsum",
                threads: 128,
                tg_memory: 1024,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_base df_draft_vec",
                threads: 128,
                tg_memory: 0,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_base df_draft_vec_batch",
                threads: 128,
                tg_memory: 0,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_attn_fast df_draft_vec_batch_r2",
                threads: 128,
                tg_memory: 0,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_attn_fast df_draft_vec_r2",
                threads: 128,
                tg_memory: 0,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_base df_edges",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_base df_edges_quant",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_base df_embed",
                threads: 256,
                tg_memory: 128,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_base df_embed_fp8",
                threads: 256,
                tg_memory: 128,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_base df_embed_quant",
                threads: 256,
                tg_memory: 128,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_base df_embed_quant_norm",
                threads: 256,
                tg_memory: 128,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_fuse df_embed_fp8_norm",
                threads: 256,
                tg_memory: 128,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_fuse df_embed_norm",
                threads: 256,
                tg_memory: 128,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_fuse df_gather_taps_xsum",
                threads: 64,
                tg_memory: 128,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_base df_merge_vec",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_base df_merge_vec_batch",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_fuse df_merge_vec_batch_xsum",
                threads: 32,
                tg_memory: 256,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_fuse df_merge_vec_xsum",
                threads: 32,
                tg_memory: 256,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_base df_norm",
                threads: 256,
                tg_memory: 128,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_base df_norm16",
                threads: 256,
                tg_memory: 128,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_fuse df_norm16_xsum",
                threads: 256,
                tg_memory: 4736,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_base df_prep",
                threads: 32,
                tg_memory: 512,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_base df_prep_batch",
                threads: 32,
                tg_memory: 512,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_attn_fast df_prep_batch_fast",
                threads: 32,
                tg_memory: 512,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_fuse df_prep_ctx_batch",
                threads: 32,
                tg_memory: 512,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_attn_fast df_prep_fast",
                threads: 32,
                tg_memory: 512,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_base df_silu",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_fuse df_silu_xsum",
                threads: 64,
                tg_memory: 128,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_base df_topk",
                threads: 1024,
                tg_memory: 16384,
                reserved: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_base df_topk_merge",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_base df_topk_shard",
                threads: 256,
                tg_memory: 2048,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_base df_walk",
                threads: 256,
                tg_memory: 1040,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_fuse df_walk_batch",
                threads: 256,
                tg_memory: 1040,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_fuse df_walk_batch_sample",
                threads: 256,
                tg_memory: 1040,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_base df_walk_quant",
                threads: 256,
                tg_memory: 1040,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_base df_walk_sample",
                threads: 256,
                tg_memory: 1040,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_q4_fast tf_df2_q4_head_pf_r16",
                threads: 128,
                tg_memory: 0,
                reserved: 128,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_q4_fast tf_df2_q4_head_pf_r32",
                threads: 128,
                tg_memory: 0,
                reserved: 128,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_q4_fast tf_df2_q4_head_pf_r64",
                threads: 128,
                tg_memory: 0,
                reserved: 128,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_q4_wide tf_df2_q4_head_r16",
                threads: 128,
                tg_memory: 0,
                reserved: 128,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_q4_wide tf_df2_q4_head_r32",
                threads: 128,
                tg_memory: 0,
                reserved: 128,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_q4_wide tf_df2_q4_head_r64",
                threads: 128,
                tg_memory: 0,
                reserved: 128,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_q4_fast tf_df2_q4_head_r8",
                threads: 128,
                tg_memory: 0,
                reserved: 128,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_q4_fast tf_df2_q4_sk4_pf_r16",
                threads: 128,
                tg_memory: 8192,
                reserved: 128,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_q4_fast tf_df2_q4_sk4_pf_r32",
                threads: 128,
                tg_memory: 8192,
                reserved: 128,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_q4_fast tf_df2_q4_sk4_pf_r64",
                threads: 128,
                tg_memory: 8192,
                reserved: 128,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_q4_wide tf_df2_q4_sk4_r16",
                threads: 128,
                tg_memory: 8192,
                reserved: 128,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_q4_wide tf_df2_q4_sk4_r32",
                threads: 128,
                tg_memory: 8192,
                reserved: 128,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_q4_wide tf_df2_q4_sk4_r64",
                threads: 128,
                tg_memory: 8192,
                reserved: 128,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_q4_fast tf_df2_q4_sk4_r8_4kb",
                threads: 128,
                tg_memory: 4096,
                reserved: 128,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_q4_fast tf_df2_q4_sk8_8kb_pf_r16",
                threads: 256,
                tg_memory: 8192,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_q4_fast tf_df2_q4_sk8_8kb_pf_r32",
                threads: 256,
                tg_memory: 8192,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_q4_fast tf_df2_q4_sk8_8kb_pf_r64",
                threads: 256,
                tg_memory: 8192,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_q4_wide tf_df2_q4_sk8_8kb_r16",
                threads: 256,
                tg_memory: 8192,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_q4_wide tf_df2_q4_sk8_8kb_r32",
                threads: 256,
                tg_memory: 8192,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_q4_wide tf_df2_q4_sk8_8kb_r64",
                threads: 256,
                tg_memory: 8192,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_q4_wide tf_df2_q4_sk8_r16",
                threads: 256,
                tg_memory: 16384,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_q4_wide tf_df2_q4_sk8_r32",
                threads: 256,
                tg_memory: 16384,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_q4_fast tf_df2_q4_sk8_r8_4kb",
                threads: 256,
                tg_memory: 4096,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dflash2_q4_wide tf_df2_q4_xsum",
                threads: 64,
                tg_memory: 8192,
                reserved: 64,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dspark_base tf_ink2_dspark_attention",
                threads: 128,
                tg_memory: 528,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dspark_units tf_ink2_dspark_attn_merge",
                threads: 128,
                tg_memory: 32,
                reserved: 128,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dspark_units tf_ink2_dspark_attn_units",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dspark_base tf_ink2_dspark_base",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dspark_base tf_ink2_dspark_block_qkv",
                threads: 128,
                tg_memory: 16,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dspark_base tf_ink2_dspark_chain_pick",
                threads: 1024,
                tg_memory: 256,
                reserved: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dspark_base tf_ink2_dspark_chain_pick_conf",
                threads: 1024,
                tg_memory: 512,
                reserved: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dspark_base tf_ink2_dspark_chain_step",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dspark_base tf_ink2_dspark_context_kv",
                threads: 128,
                tg_memory: 16,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dspark_base tf_ink2_dspark_fuse_taps",
                threads: 256,
                tg_memory: 32,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dspark_base tf_ink2_dspark_init_rows",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dspark_base tf_ink2_dspark_kappa",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dspark_base tf_ink2_dspark_logits",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dspark_base tf_ink2_dspark_recurrent",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dspark_base tf_ink2_dspark_residual_norm",
                threads: 256,
                tg_memory: 16,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dspark_base tf_ink2_dspark_swiglu",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `lfm3_records.zig`.
pub mod lfm3_records {
    use super::*;

    /// Upstream: `lfm3_records.zig` `pub const metal`.
    pub fn metal() -> [MetalLaunch; 86] {
        [
            MetalLaunch {
                name: "binned bad-nonfinite tf_binned_twin_q4_g64",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "binned bad-nonfinite tf_binned_sums",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "binned bad-nonfinite tf_binned_q4_g64",
                threads: 64,
                tg_memory: 5776,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "binned tf_binned_twin_q4_g32",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "binned tf_binned_twin_q4_g64",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "binned tf_binned_twin_q6_g32",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "binned tf_binned_twin_q6_g64",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "binned tf_binned_twin_q8_g32",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "binned tf_binned_twin_q8_g64",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "binned bad-rows tf_binned_twin_q4_g64",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "binned bad-acc tf_binned_twin_q4_g64",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "binned tf_binned_sums",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "binned tf_binned_q4_g32",
                threads: 64,
                tg_memory: 5776,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "binned tf_binned_q4_g64",
                threads: 64,
                tg_memory: 5776,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "binned tf_binned_q6_g32",
                threads: 64,
                tg_memory: 5776,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "binned tf_binned_q6_g64",
                threads: 64,
                tg_memory: 5776,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "binned tf_binned_q8_g32",
                threads: 64,
                tg_memory: 5776,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "binned tf_binned_q8_g64",
                threads: 64,
                tg_memory: 5776,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "binned bad-rows tf_binned_sums",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "binned bad-rows tf_binned_q4_g64",
                threads: 64,
                tg_memory: 5776,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "binned bad-acc tf_binned_sums",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "binned bad-acc tf_binned_q4_g64",
                threads: 64,
                tg_memory: 5776,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3-dual lfm3_projection_dual_q4",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3-dual lfm3_projection_dual_q6",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3-dual lfm3_projection_dual_q8",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3-dual bad-second lfm3_projection_dual_q4",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3-dual bad-tail lfm3_projection_dual_q4",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3 segment-bad lfm3_attn_segments_merge",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3 lfm3_attn_segments",
                threads: 128,
                tg_memory: 2096,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3 lfm3_attn_segments_merge",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3-projection lfm3_row_pairs_q4",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3-projection lfm3_row_pairs_q6",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3-projection lfm3_row_pairs_q8",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3-projection bad-tail lfm3_row_pairs_q4",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3-projection bad-rows lfm3_row_pairs_q4",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3 attention lfm3_attention_dot_sums",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3 attention-bad lfm3_attention_dot_sums",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3 attention-bad lfm3_attn_partial",
                threads: 128,
                tg_memory: 2096,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3 attention lfm3_attention_merge_sums",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3 attention-bad lfm3_attention_merge_sums",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3-vision attention l3v_attention_dot_sums",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3-vision attention-bad l3v_attention_dot_sums",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3-vision attention l3v_attention_sums",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3-vision attention-bad l3v_attention_sums",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3 square lfm3_norm_sums",
                threads: 256,
                tg_memory: 144,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3 square-bad lfm3_norm_sums",
                threads: 256,
                tg_memory: 144,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3 square lfm3_qk_sums",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3 square-bad lfm3_qk_sums",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3-vision square l3v_rms_sums",
                threads: 256,
                tg_memory: 32,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3-vision square-bad l3v_rms_sums",
                threads: 256,
                tg_memory: 32,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3-vision square l3v_qk_sums",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3-vision square-bad l3v_qk_sums",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3-vision l3v_dense",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3-vision l3v_rms",
                threads: 256,
                tg_memory: 32,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3-vision l3v_add",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3-vision l3v_conv",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3-vision l3v_qk",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3-vision l3v_attention",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3-vision l3v_swiglu",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3-vision l3v_layer_norm",
                threads: 256,
                tg_memory: 32,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3-vision l3v_project",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3-vision l3v_gelu",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3-image lfm3_image_rows",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3 lfm3_embed_b4",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3 lfm3_embed_b6",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3 lfm3_embed_b8",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3 lfm3_norm",
                threads: 256,
                tg_memory: 144,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3 lfm3_post_add",
                threads: 256,
                tg_memory: 144,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3 lfm3_add",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3 lfm3_conv_segments",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3 conv-state-bad lfm3_conv_segments",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3 lfm3_conv",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3 lfm3_qk",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3 lfm3_qk_segments",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3 qk-stream-bad lfm3_qk_segments",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3 lfm3_argmax",
                threads: 1024,
                tg_memory: 384,
                reserved: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3 lfm3_gate",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3 lfm3_swiglu",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3 range-skip lfm3_attn_partial",
                threads: 128,
                tg_memory: 2096,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3 range-skip lfm3_attn_merge",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3 range-clear lfm3_attn_partial",
                threads: 128,
                tg_memory: 2096,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3 range-clear lfm3_attn_merge",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3 lfm3_attn_partial",
                threads: 128,
                tg_memory: 2096,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3 lfm3_attn_merge",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3 postnorm-bad lfm3_post_norm",
                threads: 256,
                tg_memory: 144,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "lfm3 lfm3_post_norm",
                threads: 256,
                tg_memory: 144,
                reserved: 256,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `inkling2_exl3_wave_metal_records.zig`.
pub mod inkling2_exl3_wave_metal_records {
    use super::*;

    /// Upstream: `inkling2_exl3_wave_metal_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 207] {
        [
            MetalLaunch {
                name: "metal inkling2_exl3 experts_exl3 inkling2_exp_combine",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 experts_exl3 inkling2_exp_swiglu",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 experts_group_w7 tf_exl3_group_compact_w7",
                threads: 256,
                tg_memory: 4112,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 runtime tf_ink2_attention_partial",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 attention_gqa3_v2 tf_ink2_attn_gqa3_v2",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 attention_gqa3_v2 tf_ink2_attn_gqa3_v2_batched",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 attention_gqa3_v2_direct tf_ink2_attn_gqa3_v2_batched_direct1",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 attention_gqa3_v2_direct tf_ink2_attn_gqa3_v2_batched_direct4",
                threads: 128,
                tg_memory: 6384,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 attention_gqa3_v2_direct tf_ink2_attn_gqa3_v2_direct1",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 attention_gqa3_v2_direct tf_ink2_attn_gqa3_v2_direct4",
                threads: 128,
                tg_memory: 6384,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 prompt_base tf_ink2_attn_prompt",
                threads: 256,
                tg_memory: 32768,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 prompt_m5u tf_ink2_attn_prompt_m5u",
                threads: 128,
                tg_memory: 0,
                reserved: 128,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 prompt_m5u tf_ink2_attn_prompt_m5u_single",
                threads: 128,
                tg_memory: 0,
                reserved: 128,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 prompt_base tf_ink2_attn_prompt_sliding",
                threads: 256,
                tg_memory: 32768,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 prompt_m5u tf_ink2_attn_prompt_sliding_m5u",
                threads: 128,
                tg_memory: 0,
                reserved: 128,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 prompt_nax tf_ink2_attn_prompt_global_chunk_nax",
                threads: 128,
                tg_memory: 13728,
                reserved: 128,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 prompt_nax tf_ink2_attn_prompt_global_chunk_nax_otf",
                threads: 128,
                tg_memory: 14752,
                reserved: 128,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 prompt_nax tf_ink2_attn_prompt_global_direct_nax",
                threads: 128,
                tg_memory: 13728,
                reserved: 128,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 prompt_nax tf_ink2_attn_prompt_global_direct_nax_otf",
                threads: 128,
                tg_memory: 14752,
                reserved: 128,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 prompt_nax tf_ink2_attn_prompt_sliding_nax",
                threads: 128,
                tg_memory: 13440,
                reserved: 128,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 prompt_nax tf_ink2_attn_prompt_sliding_nax_otf",
                threads: 128,
                tg_memory: 14464,
                reserved: 128,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 prompt_w4 tf_ink2_attn_prompt_w4_sub",
                threads: 128,
                tg_memory: 0,
                reserved: 128,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 attention_base tf_ink2_attn_scalar",
                threads: 192,
                tg_memory: 16384,
                reserved: 192,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 attention_gqa3 tf_ink2_attn_scalar_gqa",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 attention_gqa3 tf_ink2_attn_scalar_gqa_batched",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 attention_base tf_ink2_attn_slots",
                threads: 192,
                tg_memory: 16384,
                reserved: 192,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 tree_attention tf_ink2_attn_tree_gqa",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 attention_gqa3_v2_direct tf_ink2_attn_tree_gqa_v2",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 attention_gqa3_v2_direct tf_ink2_attn_tree_gqa_v2_direct1",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 runtime tf_ink2_bank_and_reset",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 runtime tf_ink2_capture_tap",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 experts_base tf_ink2_combine",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 prefill_conv_fast tf_ink2_commit_conv_hist",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 runtime tf_ink2_commit_histories",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 tree_ops tf_ink2_commit_tree_histories",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 tree_ops tf_ink2_commit_tree_kv",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 prefill_conv_fast tf_ink2_conv_direct_attn_partial",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 prefill_conv_fast tf_ink2_conv_direct_mlp_partial",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 prefill_conv_fast tf_ink2_conv_direct_static_kv_prep",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 tree_ops tf_ink2_conv_dynamic_tree",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 small_fuse_post tf_ink2_conv_static_attn_partial",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 small_fuse_post tf_ink2_conv_static_mlp_partial",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 runtime tf_ink2_copy_bf16",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 runtime tf_ink2_copy_u32",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dense_units tf_ink2_dense6_units_1",
                threads: 256,
                tg_memory: 1024,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dense_units tf_ink2_dense6_units_16",
                threads: 256,
                tg_memory: 16384,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dense_units tf_ink2_dense6_units_32",
                threads: 256,
                tg_memory: 16384,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dense_units tf_ink2_dense6_units_64",
                threads: 256,
                tg_memory: 16384,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dense_units tf_ink2_dense_units_1",
                threads: 256,
                tg_memory: 1024,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dense_units tf_ink2_dense_units_16",
                threads: 256,
                tg_memory: 16384,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dense_units tf_ink2_dense_units_32",
                threads: 256,
                tg_memory: 16384,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 dense_units tf_ink2_dense_units_64",
                threads: 256,
                tg_memory: 16384,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 fp8_nax tf_ink2_fp8_deq_proj5_tl128_nax",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 fp8_nax tf_ink2_fp8_deq_tl128_nax",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 fp8 tf_ink2_fp8_gemm_m3_r32",
                threads: 128,
                tg_memory: 11264,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 fp8 tf_ink2_fp8_gemm_m3_r8",
                threads: 128,
                tg_memory: 4736,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 fp8_nax tf_ink2_fp8_gemm_nax_pf64",
                threads: 128,
                tg_memory: 17408,
                reserved: 128,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 fp8_nax tf_ink2_fp8_gemm_nax_r16",
                threads: 96,
                tg_memory: 4096,
                reserved: 96,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 fp8_nax tf_ink2_fp8_gemm_nax_r32",
                threads: 96,
                tg_memory: 4096,
                reserved: 96,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 fp8_nax tf_ink2_fp8_gemm_nax_r64",
                threads: 128,
                tg_memory: 8704,
                reserved: 128,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 fp8_nax tf_ink2_fp8_gemm_nax_r8",
                threads: 96,
                tg_memory: 2048,
                reserved: 96,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 fp8_nax tf_ink2_fp8_gemm_tl128_nax",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 fp8 tf_ink2_fp8_logits_m3",
                threads: 128,
                tg_memory: 5760,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 fp8_nax tf_ink2_fp8_logits_nax_r16",
                threads: 128,
                tg_memory: 6144,
                reserved: 128,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 fp8_nax tf_ink2_fp8_logits_nax_r32",
                threads: 192,
                tg_memory: 8192,
                reserved: 192,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 fp8_nax tf_ink2_fp8_logits_nax_r64",
                threads: 128,
                tg_memory: 17408,
                reserved: 128,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 fp8_nax tf_ink2_fp8_logits_nax_r8",
                threads: 192,
                tg_memory: 5120,
                reserved: 192,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 fp8_nax tf_ink2_fp8_proj6_nax_pf64",
                threads: 128,
                tg_memory: 17408,
                reserved: 128,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 fp8_nax tf_ink2_fp8_proj6_nax_r16",
                threads: 96,
                tg_memory: 4096,
                reserved: 96,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 fp8_nax tf_ink2_fp8_proj6_nax_r32",
                threads: 96,
                tg_memory: 4096,
                reserved: 96,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 fp8_nax tf_ink2_fp8_proj6_nax_r64",
                threads: 128,
                tg_memory: 8704,
                reserved: 128,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 fp8_nax tf_ink2_fp8_proj6_nax_r8",
                threads: 96,
                tg_memory: 2048,
                reserved: 96,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 fp8_nax tf_ink2_fp8_proj6_tl128_nax",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 fp8_nax tf_ink2_fp8_wo_conv_partial_nax_r16",
                threads: 256,
                tg_memory: 7168,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 fp8_nax tf_ink2_fp8_wo_conv_partial_nax_r32",
                threads: 384,
                tg_memory: 10240,
                reserved: 384,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 fp8_nax tf_ink2_fp8_wo_conv_partial_nax_r64",
                threads: 512,
                tg_memory: 12288,
                reserved: 512,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 fp8_nax tf_ink2_fp8_wo_conv_partial_nax_r8",
                threads: 384,
                tg_memory: 5632,
                reserved: 384,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 experts_base tf_ink2_group",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 experts_load_sort tf_ink2_group_hist_multi",
                threads: 256,
                tg_memory: 4096,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 experts_load_sort tf_ink2_group_prefix_compact_par",
                threads: 128,
                tg_memory: 16,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 experts_load_sort tf_ink2_group_scatter_multi",
                threads: 256,
                tg_memory: 4608,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 experts_base tf_ink2_group_wide",
                threads: 256,
                tg_memory: 8192,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 decode_loop_w8 tf_ink2_loop_blend_ss_w8",
                threads: 288,
                tg_memory: 10880,
                reserved: 288,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 decode_loop_w8 tf_ink2_loop_gates_w8",
                threads: 256,
                tg_memory: 80,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 decode_loop_w8 tf_ink2_loop_zeta_w8",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 attention_base tf_ink2_merge",
                threads: 128,
                tg_memory: 0,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 attention_gqa3_v2 tf_ink2_merge_w7_dec",
                threads: 128,
                tg_memory: 528,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 runtime tf_ink2_mlp_partial",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 experts_base tf_ink2_mxfp8_down",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 experts_base tf_ink2_mxfp8_down_grouped",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 experts_units tf_ink2_mxfp8_down_units",
                threads: 256,
                tg_memory: 16384,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 experts_base tf_ink2_mxfp8_gu",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 experts_base tf_ink2_mxfp8_gu_grouped",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 experts_units tf_ink2_mxfp8_gu_units",
                threads: 256,
                tg_memory: 16384,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 experts_base tf_ink2_mxfp8_quantize",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 decode_loop_w8 tf_ink2_norm_roles_w8",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 experts_base tf_ink2_nvfp4_down",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 experts_base tf_ink2_nvfp4_down_grouped",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 experts_units tf_ink2_nvfp4_down_units",
                threads: 256,
                tg_memory: 16384,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 experts_base tf_ink2_nvfp4_gu",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 experts_base tf_ink2_nvfp4_gu_grouped",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 experts_units tf_ink2_nvfp4_gu_units",
                threads: 256,
                tg_memory: 16384,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 experts_base tf_ink2_nvfp4_quantize",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 attention_base tf_ink2_prep",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 attention_gqa3 tf_ink2_prep_batched",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 attention_base tf_ink2_prep_slots",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 tree_attention tf_ink2_prep_tree",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 attention_base tf_ink2_rel_table",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 attention_prep_fuse tf_ink2_rel_table_from_raw",
                threads: 256,
                tg_memory: 64,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 attention_prep_fuse tf_ink2_rel_table_from_raw_v4r3",
                threads: 128,
                tg_memory: 192,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 attention_gqa3_v2 tf_ink2_rel_table_from_raw_v2",
                threads: 256,
                tg_memory: 64,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 runtime tf_ink2_stage_conv",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 prefill_conv_fast tf_ink2_stage_conv_2d",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 small_fuse_post tf_ink2_stage_conv_attn_partial",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 tree_ops tf_ink2_stage_conv_attn_partial_tree",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 small_fuse_post tf_ink2_stage_conv_mlp_partial",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 tree_ops tf_ink2_stage_conv_mlp_partial_tree",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 runtime tf_ink2_stage_conv_segs",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 runtime tf_ink2_stage_conv_static",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 tree_ops tf_ink2_stage_conv_static_tree",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 attention_prep_fuse tf_ink2_static_kv_conv_prep",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 tree_attention tf_ink2_static_kv_conv_prep_tree",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 decode_prep_w10 tf_ink2_w10_ar_bf16_norm_par",
                threads: 1024,
                tg_memory: 560,
                reserved: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 decode_prep_w10 tf_ink2_w10_ar_mix_gates_par",
                threads: 1024,
                tg_memory: 560,
                reserved: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 decode_prep_w10 tf_ink2_w10_ar_mix_q1",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 decode_prep_w10 tf_ink2_w10_ar_mix_q1_bf16",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 decode_prep_w10 tf_ink2_w10_ar_mix_q3",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 decode_prep_w10 tf_ink2_w10_ar_mix_q3_bf16",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 decode_prep_w10 tf_ink2_w10_ar_src",
                threads: 256,
                tg_memory: 112,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 decode_prep_w10 tf_ink2_w10_ar_src_bf16",
                threads: 256,
                tg_memory: 112,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 decode_gnr_w10 tf_ink2_w10_blend_ss",
                threads: 288,
                tg_memory: 2240,
                reserved: 288,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 decode_gnr_w10 tf_ink2_w10_gated_zeta",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 decode_gnr_w10 tf_ink2_w10_mlp_ar_gates_par",
                threads: 1024,
                tg_memory: 208,
                reserved: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 decode_prep_w10 tf_ink2_w10_norm_bf16",
                threads: 256,
                tg_memory: 32,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 decode_gnr_w10 tf_ink2_w10_norm_rot_gu",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 decode_gnr_w10 tf_ink2_w10_router_pick",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 decode_gnr_w10 tf_ink2_w10_router_scores_inv",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 decode_tree_post_w10 tf_ink2_w10_stage_conv_attn_partial_tree",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 decode_tree_post_w10 tf_ink2_w10_stage_conv_mlp_partial_tree",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 decode_aux_w9 tf_ink2_w9_ar_mix",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 decode_aux_w9 tf_ink2_w9_ar_mix_bf16",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 decode_aux_w9 tf_ink2_w9_ar_norm_router_rot",
                threads: 1024,
                tg_memory: 5120,
                reserved: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 decode_aux_w9 tf_ink2_w9_ar_src",
                threads: 256,
                tg_memory: 112,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 decode_aux_w9 tf_ink2_w9_ar_src_bf16",
                threads: 256,
                tg_memory: 112,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 decode_aux_w9 tf_ink2_w9_combine_4sg",
                threads: 128,
                tg_memory: 2048,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 decode_aux_w9 tf_ink2_w9_combine_8sg",
                threads: 256,
                tg_memory: 4096,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 decode_aux_w9 tf_ink2_w9_stage_conv_mlp_partial",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 runtime tf_ink2_widen",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 glue_base tf_inkling2_ar",
                threads: 256,
                tg_memory: 368,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 glue_base tf_inkling2_ar_bf16",
                threads: 256,
                tg_memory: 368,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 prefill_conv_res_fuse tf_ink2_conv_direct_attn_partial_ar",
                threads: 256,
                tg_memory: 208,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 prefill_conv_res_fuse tf_ink2_conv_direct_attn_partial_ar_norm",
                threads: 256,
                tg_memory: 208,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 experts_sorted_io tf_ink2_sio_compact_counts",
                threads: 128,
                tg_memory: 16,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 experts_sorted_io tf_ink2_sio_hist_multi",
                threads: 256,
                tg_memory: 4096,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 experts_sorted_io tf_ink2_sio_invert_groups",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 experts_sorted_io tf_ink2_sio_prefix_compact",
                threads: 128,
                tg_memory: 16,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 experts_sorted_io tf_ink2_sio_scatter_sorted",
                threads: 256,
                tg_memory: 5120,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 glue_norm tf_inkling2_ar_bf16_norm_reg",
                threads: 256,
                tg_memory: 208,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 prefill_one_tg tf_inkling2_ar_bf16_norm_reg",
                threads: 256,
                tg_memory: 208,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 prefill_one_tg tf_inkling2_ar_bf16_reg",
                threads: 256,
                tg_memory: 208,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 glue_norm tf_inkling2_ar_norm_reg",
                threads: 256,
                tg_memory: 208,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 prefill_one_tg tf_inkling2_ar_reg",
                threads: 256,
                tg_memory: 208,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 glue_norm tf_inkling2_attn_partial_ar_norm",
                threads: 256,
                tg_memory: 208,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 glue_base tf_inkling2_conv_dynamic",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 glue_base tf_inkling2_conv_dynamic_segs",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 glue_base tf_inkling2_conv_static",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 glue_base tf_inkling2_embed_norm",
                threads: 256,
                tg_memory: 48,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 glue_base tf_inkling2_embed_norm_fp8",
                threads: 256,
                tg_memory: 48,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 glue_base tf_inkling2_embed_norm_quant",
                threads: 256,
                tg_memory: 48,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 glue_base tf_inkling2_expert_combine",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 glue_base tf_inkling2_expert_pick",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 glue_kv_conv tf_inkling2_kv_conv_dynamic",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 glue_kv_conv tf_inkling2_kv_conv_dynamic_segs",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 glue_kv_conv tf_inkling2_kv_conv_static",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 glue_base tf_inkling2_logits",
                threads: 256,
                tg_memory: 256,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 glue_base tf_inkling2_logits_finish",
                threads: 256,
                tg_memory: 64,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 loop_base tf_inkling2_loop_blend",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 loop_base tf_inkling2_loop_blend_32x32",
                threads: 256,
                tg_memory: 13056,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 loop_base tf_inkling2_loop_blend_64x96",
                threads: 512,
                tg_memory: 32768,
                reserved: 512,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 loop_base tf_inkling2_loop_blend_64x96_otf",
                threads: 512,
                tg_memory: 32768,
                reserved: 512,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 loop_base tf_inkling2_loop_blend_w7",
                threads: 128,
                tg_memory: 6528,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 loop_base tf_inkling2_loop_gates",
                threads: 256,
                tg_memory: 80,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 loop_vec4 tf_inkling2_loop_gates_vec4",
                threads: 256,
                tg_memory: 80,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 loop_base tf_inkling2_loop_gates_zeta_r3",
                threads: 256,
                tg_memory: 27728,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 loop_base tf_inkling2_loop_gates_zeta_r4",
                threads: 1024,
                tg_memory: 18576,
                reserved: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 loop_base tf_inkling2_loop_gates_zeta_r4_otf",
                threads: 1024,
                tg_memory: 18576,
                reserved: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 loop_base tf_inkling2_loop_gates_zeta_r4_sh3",
                threads: 1024,
                tg_memory: 18576,
                reserved: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 loop_base tf_inkling2_loop_gates_zeta_r4_sh3_otf",
                threads: 1024,
                tg_memory: 18576,
                reserved: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 loop_base tf_inkling2_loop_messages",
                threads: 256,
                tg_memory: 80,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 loop_base tf_inkling2_loop_messages_w7",
                threads: 256,
                tg_memory: 80,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 loop_base tf_inkling2_loop_messages_weights",
                threads: 256,
                tg_memory: 272,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 loop_base tf_inkling2_loop_rms",
                threads: 256,
                tg_memory: 64,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 loop_base tf_inkling2_loop_zeta",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 loop_base tf_inkling2_loop_zeta_8x16",
                threads: 128,
                tg_memory: 0,
                reserved: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 loop_base tf_inkling2_loop_zeta_wide16",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 glue_norm tf_inkling2_mlp_partial_ar_norm",
                threads: 256,
                tg_memory: 208,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 glue_norm tf_inkling2_norm_bf16",
                threads: 256,
                tg_memory: 32,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 prefill_one_tg tf_inkling2_norm_f32_reg",
                threads: 256,
                tg_memory: 32,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 glue_base tf_inkling2_reduce_argmax",
                threads: 256,
                tg_memory: 64,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 router_prefill tf_inkling2_rotate_in_pair_vec4",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 glue_base tf_inkling2_router",
                threads: 256,
                tg_memory: 512,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 router_prefill tf_inkling2_router_fused_8x128",
                threads: 512,
                tg_memory: 4096,
                reserved: 512,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 glue_base tf_inkling2_router_pick",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 glue_base tf_inkling2_router_scores",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 prefill_one_tg tf_inkling2_router_scores_8x32",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 prefill_one_tg tf_inkling2_router_scores_wide16",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "metal inkling2_exl3 glue_base tf_inkling2_swiglu",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                ..MetalLaunch::default()
            },
        ]
    }
}

#[cfg(test)]
mod metal_qwen27_prompt_records {
    use super::*;

    #[test]
    fn the_metal_batch_is_whole() {
        assert_eq!(qwen27_prompt_records::causal_records().len(), 4);
        assert_eq!(ricursive_records::records().len(), 29);
        assert_eq!(inkling2_glue_metal_records::records().len(), 38);
        assert_eq!(flashnext_35b_records::records().len(), 43);
        assert_eq!(glm_launch_records::records().len(), 34);
        assert_eq!(inkling2_exl3_units_metal_records::records().len(), 33);
        assert_eq!(inkling2_exl3_draft_metal_records::records().len(), 82);
        assert_eq!(lfm3_records::metal().len(), 86);
        assert_eq!(inkling2_exl3_wave_metal_records::records().len(), 207);
    }
}

/// Upstream: `uocr_vision_attn_records.zig`.
pub mod uocr_vision_attn_records {
    use super::*;

    /// Upstream: `uocr_vision_attn_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 1] {
        [MetalLaunch {
            name: "uocr vision attention uv_attention",
            threads: 128,
            tg_memory: 24576,
            reserved: 128,
            m1: 128,
            m2: 128,
            ..MetalLaunch::default()
        }]
    }
}

/// Upstream: `uocr_vision_maps_records.zig`.
pub mod uocr_vision_maps_records {
    use super::*;

    /// Upstream: `uocr_vision_maps_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 4] {
        [
            MetalLaunch {
                name: "uocr vision convolution rows uv_im2col",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                m1: 256,
                m2: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "uocr vision windows uv_window",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                m1: 256,
                m2: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "uocr vision windows back uv_unwindow_add",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                m1: 256,
                m2: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "uocr vision relative positions uv_rel_pos",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                m1: 256,
                m2: 256,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `minimax_nax_records.zig`.
pub mod minimax_nax_records {
    use super::*;

    /// Upstream: `minimax_nax_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 5] {
        [
            MetalLaunch {
                name: "minimax_m3 nax experts q3 mm_experts_grouped_q3",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "minimax_m3 nax experts q4 mm_experts_grouped_q4",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "minimax_m3 nax experts q8 mm_experts_grouped_q8",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "minimax_m3 nax attention mm_prompt_attention",
                threads: 64,
                tg_memory: 9472,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "minimax_m3 nax index mm_index_scores_nax",
                threads: 64,
                tg_memory: 256,
                reserved: 256,
                offline: false,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `uocr_vision_glue_records.zig`.
pub mod uocr_vision_glue_records {
    use super::*;

    /// Upstream: `uocr_vision_glue_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 7] {
        [
            MetalLaunch {
                name: "uocr vision add uv_add",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                m1: 256,
                m2: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "uocr vision bias uv_bias",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                m1: 256,
                m2: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "uocr vision norm uv_layer_norm",
                threads: 256,
                tg_memory: 144,
                reserved: 256,
                m1: 256,
                m2: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "uocr vision GELU uv_gelu",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                m1: 256,
                m2: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "uocr vision quick GELU uv_quick_gelu",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                m1: 256,
                m2: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "uocr vision concat uv_concat",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                m1: 256,
                m2: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "uocr vision CLIP embed uv_clip_embed",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                m1: 256,
                m2: 256,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `minimax_route_records.zig`.
pub mod minimax_route_records {
    use super::*;

    /// Upstream: `minimax_route_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 10] {
        [
            MetalLaunch {
                name: "minimax_m3 route router mm_router",
                threads: 256,
                tg_memory: 2048,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "minimax_m3 route pick mm_route_pick",
                threads: 32,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "minimax_m3 route groups mm_route_groups",
                threads: 1024,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "minimax_m3 route sort mm_sort",
                threads: 1024,
                tg_memory: 18944,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "minimax_m3 route rows mm_rows_by_order",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "minimax_m3 route prep mm_prep",
                threads: 32,
                tg_memory: 512,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "minimax_m3 route index scores mm_index_scores",
                threads: 128,
                tg_memory: 17408,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "minimax_m3 route index select mm_index_select",
                threads: 32,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "minimax_m3 route decode partials mm_decode_vec",
                threads: 512,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "minimax_m3 route decode merge mm_merge_vec",
                threads: 32,
                tg_memory: 0,
                m1: 928,
                m2: 928,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `hy4_nax_records.zig`.
pub mod hy4_nax_records {
    use super::*;

    /// Upstream: `hy4_nax_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 5] {
        [
            MetalLaunch {
                name: "hy4 units mla_nax tf_hy4_absorb_nax",
                threads: 128,
                tg_memory: 0,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units mla_nax tf_hy4_expand_gated_nax",
                threads: 128,
                tg_memory: 0,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units mla_nax tf_hy4_attend_nax",
                threads: 128,
                tg_memory: 8192,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units mla_nax tf_hy4_attend_nax_split",
                threads: 128,
                tg_memory: 8192,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units mla_nax tf_hy4_attend_combine",
                threads: 128,
                tg_memory: 0,
                m1: 928,
                m2: 928,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `minimax_glue_records.zig`.
pub mod minimax_glue_records {
    use super::*;

    /// Upstream: `minimax_glue_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 12] {
        [
            MetalLaunch {
                name: "minimax_m3 glue embed mm_embed",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "minimax_m3 glue norm 1024 mm_norm",
                threads: 1024,
                tg_memory: 128,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "minimax_m3 glue norm 256 mm_norm",
                threads: 256,
                tg_memory: 128,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "minimax_m3 glue add_norm 1024 mm_add_norm",
                threads: 1024,
                tg_memory: 128,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "minimax_m3 glue add_norm 256 mm_add_norm",
                threads: 256,
                tg_memory: 128,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "minimax_m3 glue add mm_add",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "minimax_m3 glue SwiGLU mm_swiglu",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "minimax_m3 glue moe_add_norm 1024 mm_moe_add_norm",
                threads: 1024,
                tg_memory: 128,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "minimax_m3 glue moe_add mm_moe_add",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "minimax_m3 glue widen mm_widen",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "minimax_m3 glue narrow mm_narrow",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "minimax_m3 glue argmax mm_argmax",
                threads: 1024,
                tg_memory: 256,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `uocr_decoder_records.zig`.
pub mod uocr_decoder_records {
    use super::*;

    /// Upstream: `uocr_decoder_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 13] {
        [
            MetalLaunch {
                name: "uocr decoder prompt ud_grouped_prompt",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                m1: 256,
                m2: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "uocr decoder rows ud_gather",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                m1: 256,
                m2: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "uocr decoder step products ud_matvec",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                m1: 256,
                m2: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "uocr decoder norm ud_norm",
                threads: 256,
                tg_memory: 144,
                reserved: 256,
                m1: 256,
                m2: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "uocr decoder rotary ud_qk",
                threads: 128,
                tg_memory: 1168,
                reserved: 128,
                m1: 128,
                m2: 128,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "uocr decoder block keys ud_block_keys",
                threads: 32,
                tg_memory: 0,
                reserved: 32,
                m1: 32,
                m2: 32,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "uocr decoder router ud_route",
                threads: 256,
                tg_memory: 17232,
                reserved: 256,
                m1: 256,
                m2: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "uocr decoder attention ud_attend",
                threads: 256,
                tg_memory: 10432,
                reserved: 256,
                m1: 256,
                m2: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "uocr decoder expert gate ud_moe_gate",
                threads: 1024,
                tg_memory: 256,
                reserved: 1024,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "uocr decoder swiglu ud_silu_mul",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                m1: 256,
                m2: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "uocr decoder step experts ud_expert_gu",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                m1: 256,
                m2: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "uocr decoder step experts ud_expert_down",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                m1: 256,
                m2: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "uocr decoder combine ud_combine",
                threads: 256,
                tg_memory: 0,
                reserved: 256,
                m1: 256,
                m2: 256,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `hy4_index_records.zig`.
pub mod hy4_index_records {
    use super::*;

    /// Upstream: `hy4_index_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 9] {
        [
            MetalLaunch {
                name: "hy4 index_build tf_hy4_index_keys",
                threads: 128,
                tg_memory: 16,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 index_build unrounded tf_hy4_index_keys",
                threads: 128,
                tg_memory: 16,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 index_build tf_hy4_index_groups",
                threads: 128,
                tg_memory: 2064,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 index_build slot0-bias tf_hy4_index_groups",
                threads: 128,
                tg_memory: 2064,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 index_recall tf_hy4_group_scores",
                threads: 128,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 index_recall head15 tf_hy4_group_scores",
                threads: 128,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 index_recall tf_hy4_recall_groups",
                threads: 256,
                tg_memory: 3152,
                m1: 928,
                m2: 928,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 index_recall signed-zero tf_hy4_recall_groups",
                threads: 256,
                tg_memory: 3152,
                m1: 928,
                m2: 928,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 index_recall own-token tf_hy4_recall_groups",
                threads: 256,
                tg_memory: 3152,
                m1: 928,
                m2: 928,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `minimax_draft_records.zig`.
pub mod minimax_draft_records {
    use super::*;

    /// Upstream: `minimax_draft_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 14] {
        [
            MetalLaunch {
                name: "minimax_m3 draft target mm_tap",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "minimax_m3 draft target 8 q heads mm_draft_vec",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "minimax_m3 draft dspark 16 q heads mm_draft_vec",
                threads: 512,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "minimax_m3 draft dspark mm_norm16",
                threads: 256,
                tg_memory: 128,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "minimax_m3 draft dspark mm_draft_prep",
                threads: 32,
                tg_memory: 512,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "minimax_m3 draft dspark mm_markov_step",
                threads: 256,
                tg_memory: 1088,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "minimax_m3 draft dspark mm_markov_pick",
                threads: 1024,
                tg_memory: 256,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "minimax_m3 draft dflash2 df_norm",
                threads: 256,
                tg_memory: 128,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "minimax_m3 draft dflash2 df_norm16",
                threads: 256,
                tg_memory: 128,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "minimax_m3 draft dflash2 df_prep",
                threads: 32,
                tg_memory: 512,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "minimax_m3 draft dflash2 df_conv",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "minimax_m3 draft dflash2 df_silu",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "minimax_m3 draft dflash2 df_topk",
                threads: 1024,
                tg_memory: 16384,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "minimax_m3 draft dflash2 df_walk",
                threads: 256,
                tg_memory: 1040,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `hy4_attend_records.zig`.
pub mod hy4_attend_records {
    use super::*;

    /// Upstream: `hy4_attend_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 9] {
        [
            MetalLaunch {
                name: "hy4 mla_attention tf_hy4_attend_chunks",
                threads: 128,
                tg_memory: 0,
                m1: 640,
                m2: 640,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 mla_attention tf_hy4_attend_merge",
                threads: 128,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 mla_attention tf_hy4_attend_scores",
                threads: 128,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 mla_attention tf_hy4_attend_scored",
                threads: 128,
                tg_memory: 16384,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 mla_attention control drop-last tf_hy4_attend_chunks",
                threads: 128,
                tg_memory: 0,
                m1: 640,
                m2: 640,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 mla_attention control no-sink tf_hy4_attend_merge",
                threads: 128,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 mla_attention control half-sums tf_hy4_attend_chunks",
                threads: 128,
                tg_memory: 0,
                m1: 768,
                m2: 768,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 mla_attention control skip-nan tf_hy4_attend_merge",
                threads: 128,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 mla_attention control shuffle tf_hy4_attend_scored",
                threads: 128,
                tg_memory: 16384,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `hy4_project_records.zig`.
pub mod hy4_project_records {
    use super::*;

    /// Upstream: `hy4_project_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 15] {
        [
            MetalLaunch {
                name: "hy4 mla_project tf_hy4_rotary_table",
                threads: 32,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 mla_project tf_hy4_rotate",
                threads: 32,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 mla_project tf_hy4_cache_keys",
                threads: 128,
                tg_memory: 16,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 mla_project tf_hy4_gate_values",
                threads: 128,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 mla_project tf_hy4_absorb_q",
                threads: 32,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 mla_project tf_hy4_expand_v",
                threads: 32,
                tg_memory: 0,
                m1: 928,
                m2: 928,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 mla_project tf_hy4_expand_v_gated",
                threads: 32,
                tg_memory: 0,
                m1: 928,
                m2: 928,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 mla_project time-axis tf_hy4_rotary_table",
                threads: 32,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 mla_project turned-back tf_hy4_rotate",
                threads: 32,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 mla_project norm-unrounded tf_hy4_cache_keys",
                threads: 128,
                tg_memory: 16,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 mla_project gate-unrounded tf_hy4_gate_values",
                threads: 128,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 mla_project short-sum tf_hy4_absorb_q",
                threads: 32,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 mla_project half-sum tf_hy4_absorb_q",
                threads: 32,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 mla_project short-sum tf_hy4_expand_v",
                threads: 32,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 mla_project gate-unrounded tf_hy4_expand_v_gated",
                threads: 32,
                tg_memory: 0,
                m1: 928,
                m2: 928,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `hy4_route_records.zig`.
pub mod hy4_route_records {
    use super::*;

    /// Upstream: `hy4_route_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 10] {
        [
            MetalLaunch {
                name: "hy4 moe_route tf_route_logits",
                threads: 256,
                tg_memory: 512,
                m1: 896,
                m2: 896,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 moe_route tf_route_select",
                threads: 512,
                tg_memory: 9408,
                m1: 576,
                m2: 576,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 route_rows tf_hy4_route_select_rows",
                threads: 32,
                tg_memory: 0,
                m1: 640,
                m2: 640,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 route_rows tf_hy4_route_select_rank",
                threads: 512,
                tg_memory: 2112,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 affine_experts tf_hy4_routed_sum",
                threads: 128,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 elementwise tf_add_bf16",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 moe_route half-sums tf_route_logits",
                threads: 256,
                tg_memory: 512,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 route_rows nan-picked tf_hy4_route_select_rows",
                threads: 32,
                tg_memory: 0,
                m1: 640,
                m2: 640,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 route_rows ties-high tf_hy4_route_select_rank",
                threads: 512,
                tg_memory: 2112,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 affine_experts half-sums tf_hy4_routed_sum",
                threads: 128,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `hy4_ihc_records.zig`.
pub mod hy4_ihc_records {
    use super::*;

    /// Upstream: `hy4_ihc_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 24] {
        [
            MetalLaunch {
                name: "hy4 ihc tf_hy4_ihc_collapse_g4",
                threads: 256,
                tg_memory: 304,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 ihc tf_hy4_ihc_collapse_g8",
                threads: 256,
                tg_memory: 304,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 ihc tf_hy4_ihc_partials_g4",
                threads: 32,
                tg_memory: 0,
                m1: 928,
                m2: 928,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 ihc tf_hy4_ihc_partials_g8",
                threads: 32,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 ihc tf_hy4_ihc_finish_g4",
                threads: 256,
                tg_memory: 16,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 ihc tf_hy4_ihc_finish_g8",
                threads: 256,
                tg_memory: 16,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 ihc tf_hy4_tail_g4",
                threads: 256,
                tg_memory: 640,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 ihc tf_hy4_tail_g8",
                threads: 256,
                tg_memory: 640,
                m1: 832,
                m2: 832,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 ihc tf_hy4_head_g4",
                threads: 256,
                tg_memory: 64,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 ihc tf_hy4_head_g8",
                threads: 256,
                tg_memory: 64,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 ihc tf_hy4_seam_g4",
                threads: 256,
                tg_memory: 704,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 ihc tf_hy4_seam_g8",
                threads: 256,
                tg_memory: 704,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 ihc tf_hy4_ihc_add",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 ihc tf_hy4_draft_fuse",
                threads: 128,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 ihc tf_hy4_draft_residual",
                threads: 128,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 ihc control flush tf_hy4_ihc_collapse_g8",
                threads: 256,
                tg_memory: 304,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 ihc control seven tf_hy4_ihc_collapse_g8",
                threads: 256,
                tg_memory: 304,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 ihc control half tf_hy4_ihc_collapse_g8",
                threads: 256,
                tg_memory: 304,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 ihc control slot0 tf_hy4_ihc_finish_g8",
                threads: 256,
                tg_memory: 16,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 ihc control unweighted tf_hy4_tail_g8",
                threads: 256,
                tg_memory: 640,
                m1: 832,
                m2: 832,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 ihc control once tf_hy4_seam_g8",
                threads: 256,
                tg_memory: 704,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 ihc control onegate tf_hy4_ihc_add",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 ihc control gain0 tf_hy4_draft_fuse",
                threads: 128,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 ihc control subtract tf_hy4_draft_residual",
                threads: 128,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
        ]
    }
}

#[cfg(test)]
mod metal_uocr_vision_attn_records {
    use super::*;

    #[test]
    fn the_metal_batch_is_whole() {
        assert_eq!(uocr_vision_attn_records::records().len(), 1);
        assert_eq!(uocr_vision_maps_records::records().len(), 4);
        assert_eq!(minimax_nax_records::records().len(), 5);
        assert_eq!(uocr_vision_glue_records::records().len(), 7);
        assert_eq!(minimax_route_records::records().len(), 10);
        assert_eq!(hy4_nax_records::records().len(), 5);
        assert_eq!(minimax_glue_records::records().len(), 12);
        assert_eq!(uocr_decoder_records::records().len(), 13);
        assert_eq!(hy4_index_records::records().len(), 9);
        assert_eq!(minimax_draft_records::records().len(), 14);
        assert_eq!(hy4_attend_records::records().len(), 9);
        assert_eq!(hy4_project_records::records().len(), 15);
        assert_eq!(hy4_route_records::records().len(), 10);
        assert_eq!(hy4_ihc_records::records().len(), 24);
    }
}

/// Upstream: `uocr_records.zig`.
pub mod uocr_records {
    use super::*;

    /// Upstream: `uocr_records.zig:2  pub const records`.
    pub fn records() -> Vec<MetalLaunch> {
        let mut out = uocr_vision_glue_records::records().to_vec();
        out.extend_from_slice(&uocr_vision_maps_records::records());
        out.extend_from_slice(&uocr_vision_attn_records::records());
        out.extend_from_slice(&uocr_decoder_records::records());
        out
    }
}

/// Upstream: `minimax_records.zig`.
pub mod minimax_records {
    use super::*;

    /// Upstream: `minimax_records.zig:3  pub const records`.
    pub fn records() -> Vec<MetalLaunch> {
        let mut out = minimax_glue_records::records().to_vec();
        out.extend_from_slice(&minimax_route_records::records());
        out.extend_from_slice(&minimax_nax_records::records());
        out.extend_from_slice(&minimax_draft_records::records());
        out
    }
}

#[cfg(test)]
mod join_tests {
    use super::*;

    /// The two completed joins.
    #[test]
    fn the_metal_joins_are_whole() {
        assert_eq!(
            uocr_records::records().len(),
            uocr_vision_glue_records::records().len()
                + uocr_vision_maps_records::records().len()
                + uocr_vision_attn_records::records().len()
                + uocr_decoder_records::records().len()
        );
        assert_eq!(
            minimax_records::records().len(),
            minimax_glue_records::records().len()
                + minimax_route_records::records().len()
                + minimax_nax_records::records().len()
                + minimax_draft_records::records().len()
        );
    }
}

/// Upstream: `hy4_experts_records.zig`.
pub mod hy4_experts_records {
    use super::*;

    /// Upstream: `hy4_experts_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 3] {
        [
            MetalLaunch {
                name: "hy4 units affine_mm q4 map-ignored-glu tf_affine_gather_glu_32",
                threads: 128,
                tg_memory: 9728,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units affine_mm q8 mlx-sigmoid tf_affine_gather_glu_32",
                threads: 128,
                tg_memory: 9728,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units affine_mm q8 map-ignored-scatter tf_affine_gather_scatter_32",
                threads: 128,
                tg_memory: 9728,
                offline: false,
                ..MetalLaunch::default()
            },
        ]
    }
}

/// Upstream: `hy4_rows_records.zig`.
pub mod hy4_rows_records {
    use super::*;

    /// Upstream: `hy4_rows_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 15] {
        [
            MetalLaunch {
                name: "hy4 rows tf_hy4_rows_r2_q4",
                threads: 128,
                tg_memory: 0,
                m1: 384,
                m2: 384,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 rows tf_hy4_rows_r2_q8",
                threads: 128,
                tg_memory: 0,
                m1: 384,
                m2: 384,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 rows bad-tail tf_hy4_rows_r2_q4",
                threads: 128,
                tg_memory: 0,
                m1: 384,
                m2: 384,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 rows tf_hy4_argmax",
                threads: 1024,
                tg_memory: 256,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 rows bad-tie tf_hy4_argmax",
                threads: 1024,
                tg_memory: 256,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 rows bad-nan tf_hy4_argmax",
                threads: 1024,
                tg_memory: 256,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 engram tf_hy4_engram_lookup",
                threads: 32,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 engram bad-scale tf_hy4_engram_lookup",
                threads: 32,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 engram tf_hy4_engram_apply",
                threads: 128,
                tg_memory: 80,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 engram bad-gain tf_hy4_engram_apply",
                threads: 128,
                tg_memory: 80,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 engram tf_hy4_engram_gather",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 engram bad-group tf_hy4_engram_gather",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 embed_norm tf_embed_b4_g64",
                threads: 128,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 embed_norm tf_embed_b8_g64",
                threads: 128,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 embed_norm bad-round tf_embed_b4_g64",
                threads: 128,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
        ]
    }
}

#[cfg(test)]
mod metal_hy4_experts_records {
    use super::*;

    #[test]
    fn the_metal_batch_is_whole() {
        assert_eq!(hy4_experts_records::records().len(), 3);
        assert_eq!(hy4_rows_records::records().len(), 15);
    }
}

/// Upstream: `hy4_lane_records.zig`.
pub mod hy4_lane_records {
    use super::*;

    /// The served widths `[n, k, K splits]`: the dense projections, then the
    /// q/kv inputs and the queries at 64 and 32 heads.
    ///
    /// Upstream: `hy4_lane_records.zig:6  pub const shapes`.
    pub const SHAPES: [[u32; 3]; 11] = [
        [3072, 16384, 8],
        [3072, 8192, 8],
        [1536, 3072, 4],
        [3072, 1536, 2],
        [13824, 3072, 4],
        [3072, 13824, 8],
        [120832, 3072, 4],
        [17984, 3072, 4],
        [9792, 3072, 4],
        [16384, 1024, 2],
        [8192, 1024, 2],
    ];

    /// Reg threadgroup bytes: later splits' 16 x 32 fp32 partials, plus
    /// inline sums' K splits x groups a split x 16 rows.
    #[cfg(test)]
    fn reg_bytes(k: u32, sk: u32, sums: bool) -> u32 {
        let groups = k / 64;
        (sk - 1) * 2048
            + if sums {
                sk * groups.div_ceil(sk) * 16 * 4
            } else {
                0
            }
    }

    /// Upstream: `hy4_lane_records.zig:17  pub const records`.
    pub fn records() -> [MetalLaunch; 66] {
        [
            MetalLaunch {
                name: "hy4 units lane q4 n3072 k16384 sk8 tf_lane_reg",
                threads: 256,
                tg_memory: 14336,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q4 n3072 k16384 sk8 inline tf_lane_reg",
                threads: 256,
                tg_memory: 30720,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q4 n3072 k16384 sk8 tf_lane_sums",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q4 n3072 k8192 sk8 tf_lane_reg",
                threads: 256,
                tg_memory: 14336,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q4 n3072 k8192 sk8 inline tf_lane_reg",
                threads: 256,
                tg_memory: 22528,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q4 n3072 k8192 sk8 tf_lane_sums",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q4 n1536 k3072 sk4 tf_lane_reg",
                threads: 128,
                tg_memory: 6144,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q4 n1536 k3072 sk4 inline tf_lane_reg",
                threads: 128,
                tg_memory: 9216,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q4 n1536 k3072 sk4 tf_lane_sums",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q4 n3072 k1536 sk2 tf_lane_reg",
                threads: 64,
                tg_memory: 2048,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q4 n3072 k1536 sk2 inline tf_lane_reg",
                threads: 64,
                tg_memory: 3584,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q4 n3072 k1536 sk2 tf_lane_sums",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q4 n13824 k3072 sk4 tf_lane_reg",
                threads: 128,
                tg_memory: 6144,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q4 n13824 k3072 sk4 inline tf_lane_reg",
                threads: 128,
                tg_memory: 9216,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q4 n13824 k3072 sk4 tf_lane_sums",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q4 n3072 k13824 sk8 tf_lane_reg",
                threads: 256,
                tg_memory: 14336,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q4 n3072 k13824 sk8 inline tf_lane_reg",
                threads: 256,
                tg_memory: 28160,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q4 n3072 k13824 sk8 tf_lane_sums",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q4 n120832 k3072 sk4 tf_lane_reg",
                threads: 128,
                tg_memory: 6144,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q4 n120832 k3072 sk4 inline tf_lane_reg",
                threads: 128,
                tg_memory: 9216,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q4 n120832 k3072 sk4 tf_lane_sums",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q4 n17984 k3072 sk4 tf_lane_reg",
                threads: 128,
                tg_memory: 6144,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q4 n17984 k3072 sk4 inline tf_lane_reg",
                threads: 128,
                tg_memory: 9216,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q4 n17984 k3072 sk4 tf_lane_sums",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q4 n9792 k3072 sk4 tf_lane_reg",
                threads: 128,
                tg_memory: 6144,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q4 n9792 k3072 sk4 inline tf_lane_reg",
                threads: 128,
                tg_memory: 9216,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q4 n9792 k3072 sk4 tf_lane_sums",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q4 n16384 k1024 sk2 tf_lane_reg",
                threads: 64,
                tg_memory: 2048,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q4 n16384 k1024 sk2 inline tf_lane_reg",
                threads: 64,
                tg_memory: 3072,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q4 n16384 k1024 sk2 tf_lane_sums",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q4 n8192 k1024 sk2 tf_lane_reg",
                threads: 64,
                tg_memory: 2048,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q4 n8192 k1024 sk2 inline tf_lane_reg",
                threads: 64,
                tg_memory: 3072,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q4 n8192 k1024 sk2 tf_lane_sums",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q8 n3072 k16384 sk8 tf_lane_reg",
                threads: 256,
                tg_memory: 14336,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q8 n3072 k16384 sk8 inline tf_lane_reg",
                threads: 256,
                tg_memory: 30720,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q8 n3072 k16384 sk8 tf_lane_sums",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q8 n3072 k8192 sk8 tf_lane_reg",
                threads: 256,
                tg_memory: 14336,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q8 n3072 k8192 sk8 inline tf_lane_reg",
                threads: 256,
                tg_memory: 22528,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q8 n3072 k8192 sk8 tf_lane_sums",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q8 n1536 k3072 sk4 tf_lane_reg",
                threads: 128,
                tg_memory: 6144,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q8 n1536 k3072 sk4 inline tf_lane_reg",
                threads: 128,
                tg_memory: 9216,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q8 n1536 k3072 sk4 tf_lane_sums",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q8 n3072 k1536 sk2 tf_lane_reg",
                threads: 64,
                tg_memory: 2048,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q8 n3072 k1536 sk2 inline tf_lane_reg",
                threads: 64,
                tg_memory: 3584,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q8 n3072 k1536 sk2 tf_lane_sums",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q8 n13824 k3072 sk4 tf_lane_reg",
                threads: 128,
                tg_memory: 6144,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q8 n13824 k3072 sk4 inline tf_lane_reg",
                threads: 128,
                tg_memory: 9216,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q8 n13824 k3072 sk4 tf_lane_sums",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q8 n3072 k13824 sk8 tf_lane_reg",
                threads: 256,
                tg_memory: 14336,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q8 n3072 k13824 sk8 inline tf_lane_reg",
                threads: 256,
                tg_memory: 28160,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q8 n3072 k13824 sk8 tf_lane_sums",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q8 n120832 k3072 sk4 tf_lane_reg",
                threads: 128,
                tg_memory: 6144,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q8 n120832 k3072 sk4 inline tf_lane_reg",
                threads: 128,
                tg_memory: 9216,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q8 n120832 k3072 sk4 tf_lane_sums",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q8 n17984 k3072 sk4 tf_lane_reg",
                threads: 128,
                tg_memory: 6144,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q8 n17984 k3072 sk4 inline tf_lane_reg",
                threads: 128,
                tg_memory: 9216,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q8 n17984 k3072 sk4 tf_lane_sums",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q8 n9792 k3072 sk4 tf_lane_reg",
                threads: 128,
                tg_memory: 6144,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q8 n9792 k3072 sk4 inline tf_lane_reg",
                threads: 128,
                tg_memory: 9216,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q8 n9792 k3072 sk4 tf_lane_sums",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q8 n16384 k1024 sk2 tf_lane_reg",
                threads: 64,
                tg_memory: 2048,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q8 n16384 k1024 sk2 inline tf_lane_reg",
                threads: 64,
                tg_memory: 3072,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q8 n16384 k1024 sk2 tf_lane_sums",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q8 n8192 k1024 sk2 tf_lane_reg",
                threads: 64,
                tg_memory: 2048,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q8 n8192 k1024 sk2 inline tf_lane_reg",
                threads: 64,
                tg_memory: 3072,
                offline: false,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "hy4 units lane q8 n8192 k1024 sk2 tf_lane_sums",
                threads: 256,
                tg_memory: 0,
                m1: 1024,
                m2: 1024,
                ..MetalLaunch::default()
            },
        ]
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// The materialized rows follow the shapes and the register formula.
        #[test]
        fn the_lane_rows_follow_the_shapes() {
            let records = records();
            assert_eq!(records.len(), SHAPES.len() * 2 * 3);
            for (i, s) in SHAPES.iter().enumerate() {
                let row = records[3 * i];
                assert_eq!(row.threads, 32 * s[2]);
                assert_eq!(row.tg_memory, reg_bytes(s[1], s[2], false));
                assert_eq!(records[3 * i + 1].tg_memory, reg_bytes(s[1], s[2], true));
            }
        }
    }
}

/// Upstream: `hy4_records.zig`.
pub mod hy4_records {
    use super::*;

    /// Upstream: `hy4_records.zig:2  pub const metal`.
    pub fn metal() -> Vec<MetalLaunch> {
        let mut out = hy4_index_records::records().to_vec();
        out.extend_from_slice(&hy4_project_records::records());
        out.extend_from_slice(&hy4_attend_records::records());
        out.extend_from_slice(&hy4_nax_records::records());
        out.extend_from_slice(&hy4_ihc_records::records());
        out.extend_from_slice(&hy4_route_records::records());
        out.extend_from_slice(&hy4_experts_records::records());
        out.extend_from_slice(&hy4_rows_records::records());
        out.extend_from_slice(&hy4_lane_records::records());
        out
    }
}

#[cfg(test)]
mod hy4_join_tests {
    use super::*;

    /// The join holds every group once.
    #[test]
    fn the_hy4_join_is_whole() {
        assert_eq!(
            hy4_records::metal().len(),
            hy4_index_records::records().len()
                + hy4_project_records::records().len()
                + hy4_attend_records::records().len()
                + hy4_nax_records::records().len()
                + hy4_ihc_records::records().len()
                + hy4_route_records::records().len()
                + hy4_experts_records::records().len()
                + hy4_rows_records::records().len()
                + hy4_lane_records::records().len()
        );
    }
}

/// Upstream: `row_wide_records.zig`.
pub mod row_wide_records {
    use super::*;

    /// Wide row launches reserve their 64 threads in source; no measured
    /// compiler limits are inferred.
    ///
    /// Upstream: `row_wide_records.zig:4  pub const records` (the nested
    /// comptime loops over width, sum type and style expanded).
    pub fn records() -> [MetalLaunch; 36] {
        [
            MetalLaunch {
                name: "row projection wide tf_row_projection_wide_q2_f32",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "row projection wide tf_row_projection_wide_relu2_q2_f32",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "row projection wide tf_row_projection_wide_strided_q2_f32",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "row projection wide tf_row_projection_wide_q2_bf16",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "row projection wide tf_row_projection_wide_relu2_q2_bf16",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "row projection wide tf_row_projection_wide_strided_q2_bf16",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "row projection wide tf_row_projection_wide_q3_f32",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "row projection wide tf_row_projection_wide_relu2_q3_f32",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "row projection wide tf_row_projection_wide_strided_q3_f32",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "row projection wide tf_row_projection_wide_q3_bf16",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "row projection wide tf_row_projection_wide_relu2_q3_bf16",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "row projection wide tf_row_projection_wide_strided_q3_bf16",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "row projection wide tf_row_projection_wide_q4_f32",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "row projection wide tf_row_projection_wide_relu2_q4_f32",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "row projection wide tf_row_projection_wide_strided_q4_f32",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "row projection wide tf_row_projection_wide_q4_bf16",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "row projection wide tf_row_projection_wide_relu2_q4_bf16",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "row projection wide tf_row_projection_wide_strided_q4_bf16",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "row projection wide tf_row_projection_wide_q5_f32",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "row projection wide tf_row_projection_wide_relu2_q5_f32",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "row projection wide tf_row_projection_wide_strided_q5_f32",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "row projection wide tf_row_projection_wide_q5_bf16",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "row projection wide tf_row_projection_wide_relu2_q5_bf16",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "row projection wide tf_row_projection_wide_strided_q5_bf16",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "row projection wide tf_row_projection_wide_q6_f32",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "row projection wide tf_row_projection_wide_relu2_q6_f32",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "row projection wide tf_row_projection_wide_strided_q6_f32",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "row projection wide tf_row_projection_wide_q6_bf16",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "row projection wide tf_row_projection_wide_relu2_q6_bf16",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "row projection wide tf_row_projection_wide_strided_q6_bf16",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "row projection wide tf_row_projection_wide_q8_f32",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "row projection wide tf_row_projection_wide_relu2_q8_f32",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "row projection wide tf_row_projection_wide_strided_q8_f32",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "row projection wide tf_row_projection_wide_q8_bf16",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "row projection wide tf_row_projection_wide_relu2_q8_bf16",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "row projection wide tf_row_projection_wide_strided_q8_bf16",
                threads: 64,
                tg_memory: 0,
                reserved: 64,
                ..MetalLaunch::default()
            },
        ]
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// Upstream: `row_wide_records.zig:16  test "wide row launch
        /// declarations cover all new symbols and fit every Apple family"` -
        /// its checkMetal is unported, so this pins the count and the names.
        #[test]
        fn the_wide_rows_cover_every_symbol() {
            let records = records();
            assert_eq!(crate::contract::registry::check_metal(&records, true), 0);
            assert_eq!(records.len(), 36);
            assert!(records.iter().all(|r| r.threads == 64 && r.reserved == 64));
            assert!(
                records
                    .iter()
                    .any(|r| r.name == "row projection wide tf_row_projection_wide_q2_f32")
            );
            assert!(records.iter().any(|r| r.name == "row projection wide tf_row_projection_wide_strided_q8_bf16"));
        }
    }
}


/// Explicit precision-mode records for the shared attention product.
///
/// Upstream: `attention_pv_records.zig`.
pub mod attention_pv_records {
    use super::*;

    /// Upstream: `attention_pv_records.zig:6  pub const records`.
    pub fn records() -> [MetalLaunch; 6] {
        [
        MetalLaunch {
            name: "attention pv cut tf_attention_pv_contract",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "attention pv fp32 tf_attention_pv_contract",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "attention pv fp32 custom_kernel_tf_attention_nax_bf16_n_n_t_bfloat16_t_bfloat16_t_bfloat16_t_int32_t_float_bfloat16_t",
            threads: 128,
            tg_memory: 0,
            reserved: 128,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "attention pv fp32 custom_kernel_tf_attention_nax_bf16_n_t_t_bfloat16_t_bfloat16_t_bfloat16_t_int32_t_float_bfloat16_t",
            threads: 128,
            tg_memory: 0,
            reserved: 128,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "attention pv fp32 custom_kernel_tf_attention_nax_bf16_t_n_t_bfloat16_t_bfloat16_t_bfloat16_t_int32_t_float_bfloat16_t",
            threads: 128,
            tg_memory: 0,
            reserved: 128,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "attention pv fp32 custom_kernel_tf_attention_nax_bf16_t_t_t_bfloat16_t_bfloat16_t_bfloat16_t_int32_t_float_bfloat16_t",
            threads: 128,
            tg_memory: 0,
            reserved: 128,
            offline: false,
            ..MetalLaunch::default()
        },
        ]
    }
}

/// Nemotron's SSD steps on the f32 NAX gemm kernels.
///
/// Upstream: `nemotron_ssd_records.zig`.
pub mod nemotron_ssd_records {
    use super::*;

    /// Upstream: `nemotron_ssd_records.zig:9  pub const records`.
    pub fn records() -> [MetalLaunch; 5] {
        [
        MetalLaunch {
            name: "nemotron ssd gemm custom_kernel_tf_gemm_nax_f32_n_n_n_n_n_64_128_256_2_4_float_float_int32_t_float",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "nemotron ssd gemm custom_kernel_tf_gemm_nax_f32_n_n_t_n_n_64_128_256_2_4_float_float_int32_t_float",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "nemotron ssd gemm custom_kernel_tf_gemm_nax_f32_n_n_t_n_t_64_128_256_2_4_float_float_int32_t_float",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "nemotron ssd gemm custom_kernel_tf_gemm_nax_f32_t_t_t_t_n_64_128_256_2_4_float_float_int32_t_float",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "nemotron ssd gemm custom_kernel_tf_gemm_nax_f32_t_t_t_t_t_64_128_256_2_4_float_float_int32_t_float",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        ]
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// Upstream: `nemotron_ssd_records.zig:14  test "Nemotron's SSD gemm
        /// launches fit every Apple family"` needs `checkMetal` (unported);
        /// this pins the count and the tensor-op reservations.
        #[test]
        fn the_ssd_records_are_whole() {
            let records = records();
            assert_eq!(crate::contract::registry::check_metal(&records, true), 0);
            assert_eq!(records.len(), 5);
            assert!(records.iter().all(|r| r.threads == 256 && r.reserved == 256));
        }
    }
}

/// Nemotron's masked prompt pipelines and the selector's launches.
///
/// Upstream: `nemotron_prompt_mask_records.zig`.
pub mod nemotron_prompt_mask_records {
    use super::*;

    /// Upstream: `nemotron_prompt_mask_records.zig:5  pub const records`.
    pub fn records() -> [MetalLaunch; 19] {
        [
        MetalLaunch {
            name: "nemotron masked prompt cut nemotron_attention_masked_n_n_t_bfloat16_t_bfloat16_t_bfloat16_t_int32_t_float_bfloat16_t",
            threads: 128,
            tg_memory: 0,
            reserved: 128,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "nemotron masked prompt cut nemotron_attention_masked_n_t_t_bfloat16_t_bfloat16_t_bfloat16_t_int32_t_float_bfloat16_t",
            threads: 128,
            tg_memory: 0,
            reserved: 128,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "nemotron masked prompt cut nemotron_attention_masked_t_n_t_bfloat16_t_bfloat16_t_bfloat16_t_int32_t_float_bfloat16_t",
            threads: 128,
            tg_memory: 0,
            reserved: 128,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "nemotron masked prompt cut nemotron_attention_masked_t_t_t_bfloat16_t_bfloat16_t_bfloat16_t_int32_t_float_bfloat16_t",
            threads: 128,
            tg_memory: 0,
            reserved: 128,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "nemotron masked prompt cut nemotron_attention_masked_paged_n_n",
            threads: 128,
            tg_memory: 0,
            reserved: 128,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "nemotron masked prompt cut nemotron_attention_masked_paged_n_t",
            threads: 128,
            tg_memory: 0,
            reserved: 128,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "nemotron masked prompt cut nemotron_attention_masked_paged_t_n",
            threads: 128,
            tg_memory: 0,
            reserved: 128,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "nemotron masked prompt cut nemotron_attention_masked_paged_t_t",
            threads: 128,
            tg_memory: 0,
            reserved: 128,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "nemotron masked prompt fp32 nemotron_attention_masked_n_n_t_bfloat16_t_bfloat16_t_bfloat16_t_int32_t_float_bfloat16_t",
            threads: 128,
            tg_memory: 0,
            reserved: 128,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "nemotron masked prompt fp32 nemotron_attention_masked_n_t_t_bfloat16_t_bfloat16_t_bfloat16_t_int32_t_float_bfloat16_t",
            threads: 128,
            tg_memory: 0,
            reserved: 128,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "nemotron masked prompt fp32 nemotron_attention_masked_t_n_t_bfloat16_t_bfloat16_t_bfloat16_t_int32_t_float_bfloat16_t",
            threads: 128,
            tg_memory: 0,
            reserved: 128,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "nemotron masked prompt fp32 nemotron_attention_masked_t_t_t_bfloat16_t_bfloat16_t_bfloat16_t_int32_t_float_bfloat16_t",
            threads: 128,
            tg_memory: 0,
            reserved: 128,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "nemotron masked prompt fp32 nemotron_attention_masked_paged_n_n",
            threads: 128,
            tg_memory: 0,
            reserved: 128,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "nemotron masked prompt fp32 nemotron_attention_masked_paged_n_t",
            threads: 128,
            tg_memory: 0,
            reserved: 128,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "nemotron masked prompt fp32 nemotron_attention_masked_paged_t_n",
            threads: 128,
            tg_memory: 0,
            reserved: 128,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "nemotron masked prompt fp32 nemotron_attention_masked_paged_t_t",
            threads: 128,
            tg_memory: 0,
            reserved: 128,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "nemotron masked prompt scan nemotron_prompt_scan",
            threads: 128,
            tg_memory: 0,
            reserved: 128,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "nemotron masked prompt scan paged nemotron_prompt_scan_paged",
            threads: 128,
            tg_memory: 0,
            reserved: 128,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "nemotron masked prompt pick nemotron_prompt_pick",
            threads: 1,
            tg_memory: 0,
            reserved: 1,
            offline: false,
            ..MetalLaunch::default()
        },
        ]
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// Upstream: `nemotron_prompt_mask_records.zig:22  test "Nemotron
        /// masked prompts..."`; its `checkMetal` half is unported, the count
        /// is mirrored.
        #[test]
        fn the_masked_prompts_cover_every_variant() {
            assert_eq!(records().len(), 19);
            assert_eq!(crate::contract::registry::check_metal(&records(), true), 0);
        }
    }
}

/// Qwen27 stack launches: source reservations for flat glue, tensor-op qk at
/// most 256 threads.
///
/// Upstream: `q27_stack_records.zig`.
pub mod q27_stack_records {
    use super::*;

    /// Upstream: `q27_stack_records.zig:4  pub const records`.
    pub fn records() -> [MetalLaunch; 48] {
        [
        MetalLaunch {
            name: "q27 stack qk sk1 rows8 tf_qk",
            threads: 32,
            tg_memory: 0,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "q27 stack qk sk1 rows16 tf_qk",
            threads: 32,
            tg_memory: 0,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "q27 stack qk sk1 rows24 tf_qk",
            threads: 32,
            tg_memory: 0,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "q27 stack qk sk1 rows32 tf_qk",
            threads: 32,
            tg_memory: 0,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "q27 stack qk sk1 rows40 tf_qk",
            threads: 32,
            tg_memory: 0,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "q27 stack qk sk1 rows48 tf_qk",
            threads: 32,
            tg_memory: 0,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "q27 stack qk sk2 rows8 tf_qk",
            threads: 64,
            tg_memory: 0,
            dynamic: 1024,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "q27 stack qk sk2 rows16 tf_qk",
            threads: 64,
            tg_memory: 0,
            dynamic: 2048,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "q27 stack qk sk2 rows24 tf_qk",
            threads: 64,
            tg_memory: 0,
            dynamic: 3072,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "q27 stack qk sk2 rows32 tf_qk",
            threads: 64,
            tg_memory: 0,
            dynamic: 4096,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "q27 stack qk sk2 rows40 tf_qk",
            threads: 64,
            tg_memory: 0,
            dynamic: 5120,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "q27 stack qk sk2 rows48 tf_qk",
            threads: 64,
            tg_memory: 0,
            dynamic: 6144,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "q27 stack qk sk3 rows8 tf_qk",
            threads: 96,
            tg_memory: 0,
            dynamic: 2048,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "q27 stack qk sk3 rows16 tf_qk",
            threads: 96,
            tg_memory: 0,
            dynamic: 4096,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "q27 stack qk sk3 rows24 tf_qk",
            threads: 96,
            tg_memory: 0,
            dynamic: 6144,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "q27 stack qk sk3 rows32 tf_qk",
            threads: 96,
            tg_memory: 0,
            dynamic: 8192,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "q27 stack qk sk3 rows40 tf_qk",
            threads: 96,
            tg_memory: 0,
            dynamic: 10240,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "q27 stack qk sk3 rows48 tf_qk",
            threads: 96,
            tg_memory: 0,
            dynamic: 12288,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "q27 stack qk sk4 rows8 tf_qk",
            threads: 128,
            tg_memory: 0,
            dynamic: 3072,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "q27 stack qk sk4 rows16 tf_qk",
            threads: 128,
            tg_memory: 0,
            dynamic: 6144,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "q27 stack qk sk4 rows24 tf_qk",
            threads: 128,
            tg_memory: 0,
            dynamic: 9216,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "q27 stack qk sk4 rows32 tf_qk",
            threads: 128,
            tg_memory: 0,
            dynamic: 12288,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "q27 stack qk sk4 rows40 tf_qk",
            threads: 128,
            tg_memory: 0,
            dynamic: 15360,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "q27 stack qk sk4 rows48 tf_qk",
            threads: 128,
            tg_memory: 0,
            dynamic: 18432,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "q27 stack qk sk5 rows8 tf_qk",
            threads: 160,
            tg_memory: 0,
            dynamic: 4096,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "q27 stack qk sk5 rows16 tf_qk",
            threads: 160,
            tg_memory: 0,
            dynamic: 8192,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "q27 stack qk sk5 rows24 tf_qk",
            threads: 160,
            tg_memory: 0,
            dynamic: 12288,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "q27 stack qk sk5 rows32 tf_qk",
            threads: 160,
            tg_memory: 0,
            dynamic: 16384,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "q27 stack qk sk5 rows40 tf_qk",
            threads: 160,
            tg_memory: 0,
            dynamic: 20480,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "q27 stack qk sk5 rows48 tf_qk",
            threads: 160,
            tg_memory: 0,
            dynamic: 24576,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "q27 stack qk sk6 rows8 tf_qk",
            threads: 192,
            tg_memory: 0,
            dynamic: 5120,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "q27 stack qk sk6 rows16 tf_qk",
            threads: 192,
            tg_memory: 0,
            dynamic: 10240,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "q27 stack qk sk6 rows24 tf_qk",
            threads: 192,
            tg_memory: 0,
            dynamic: 15360,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "q27 stack qk sk6 rows32 tf_qk",
            threads: 192,
            tg_memory: 0,
            dynamic: 20480,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "q27 stack qk sk6 rows40 tf_qk",
            threads: 192,
            tg_memory: 0,
            dynamic: 25600,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "q27 stack qk sk6 rows48 tf_qk",
            threads: 192,
            tg_memory: 0,
            dynamic: 30720,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "q27 stack qk sk7 rows8 tf_qk",
            threads: 224,
            tg_memory: 0,
            dynamic: 6144,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "q27 stack qk sk7 rows16 tf_qk",
            threads: 224,
            tg_memory: 0,
            dynamic: 12288,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "q27 stack qk sk7 rows24 tf_qk",
            threads: 224,
            tg_memory: 0,
            dynamic: 18432,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "q27 stack qk sk7 rows32 tf_qk",
            threads: 224,
            tg_memory: 0,
            dynamic: 24576,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "q27 stack qk sk7 rows40 tf_qk",
            threads: 224,
            tg_memory: 0,
            dynamic: 30720,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "q27 stack qk sk8 rows8 tf_qk",
            threads: 256,
            tg_memory: 0,
            dynamic: 7168,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "q27 stack qk sk8 rows16 tf_qk",
            threads: 256,
            tg_memory: 0,
            dynamic: 14336,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "q27 stack qk sk8 rows24 tf_qk",
            threads: 256,
            tg_memory: 0,
            dynamic: 21504,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "q27 stack qk sk8 rows32 tf_qk",
            threads: 256,
            tg_memory: 0,
            dynamic: 28672,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "core deltanet tf_delta_gdn_pre_vectors",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "q27 stack mlp xs0 q27_mlp_rows",
            threads: 256,
            tg_memory: 2048,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "q27 stack mlp xs1 q27_mlp_rows",
            threads: 256,
            tg_memory: 2048,
            reserved: 256,
            ..MetalLaunch::default()
        },
        ]
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// Upstream: `q27_stack_records.zig:31  test "q27 stack: all launch
        /// records are active once..."` walks `registry.all_metal` and
        /// `checkMetal` (both unported); this pins the qk envelope instead.
        #[test]
        fn the_stack_stays_within_the_qk_envelope() {
            let records = records();
            assert_eq!(crate::contract::registry::check_metal(&records, true), 0);
            assert_eq!(records.len(), 48);
            for r in &records {
                if r.name.ends_with("tf_qk") {
                    assert!(r.threads <= 256);
                    assert!(r.dynamic <= 32768);
                }
            }
        }
    }
}


/// Nemotron's attention launches and their K/V glue.
///
/// Upstream: `nemotron_attention_records.zig`.
pub mod nemotron_attention_records {
    use super::*;

    /// Upstream: `nemotron_attention_records.zig:7  pub const records`.
    pub fn records() -> [MetalLaunch; 26] {
        [
        MetalLaunch {
            name: "nemotron attention partial custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_1_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float",
            threads: 32,
            tg_memory: 2048,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "nemotron attention partial custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_2_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float",
            threads: 64,
            tg_memory: 4096,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "nemotron attention partial custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_3_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float",
            threads: 96,
            tg_memory: 6144,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "nemotron attention partial custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_4_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float",
            threads: 128,
            tg_memory: 8192,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "nemotron attention partial custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_5_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float",
            threads: 160,
            tg_memory: 10240,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "nemotron attention partial custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_6_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float",
            threads: 192,
            tg_memory: 12288,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "nemotron attention partial custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_7_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float",
            threads: 224,
            tg_memory: 14336,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "nemotron attention partial custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_8_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float",
            threads: 256,
            tg_memory: 16384,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "nemotron attention partial custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_9_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float",
            threads: 288,
            tg_memory: 18432,
            offline: false,
            unbuildable: true,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "nemotron attention partial custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_10_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float",
            threads: 320,
            tg_memory: 20480,
            offline: false,
            unbuildable: true,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "nemotron attention partial custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_11_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float",
            threads: 352,
            tg_memory: 22528,
            offline: false,
            unbuildable: true,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "nemotron attention partial custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_12_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float",
            threads: 384,
            tg_memory: 24576,
            offline: false,
            unbuildable: true,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "nemotron attention partial custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_13_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float",
            threads: 416,
            tg_memory: 26624,
            offline: false,
            unbuildable: true,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "nemotron attention partial custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_14_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float",
            threads: 448,
            tg_memory: 28672,
            offline: false,
            unbuildable: true,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "nemotron attention partial custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_15_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float",
            threads: 480,
            tg_memory: 30720,
            offline: false,
            unbuildable: true,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "nemotron attention partial custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_16_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float",
            threads: 512,
            tg_memory: 32768,
            offline: false,
            unbuildable: true,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "nemotron attention merge custom_kernel_lane_attention_merge_da4fb5aad03402b1__16_128_float_float_float_int32_tc_bfloat16_t",
            threads: 32,
            tg_memory: 0,
            m1: 928,
            m2: 928,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "nemotron attention tree tf_tree_tail",
            threads: 32,
            tg_memory: 18432,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "nemotron attention tree tf_tree_merge",
            threads: 32,
            tg_memory: 0,
            m1: 1024,
            m2: 1024,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "nemotron attention tree tf_kv_compact",
            threads: 128,
            tg_memory: 0,
            m1: 1024,
            m2: 1024,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "nemotron attention glue tf_kv_write",
            threads: 128,
            tg_memory: 0,
            m1: 1024,
            m2: 1024,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "nemotron attention prompt custom_kernel_tf_kv_put_bfloat16_t_bfloat16_t_int32_t_bfloat16_t",
            threads: 256,
            tg_memory: 0,
            m1: 1024,
            m2: 1024,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "nemotron attention prompt custom_kernel_tf_attention_nax_bf16_n_n_t_bfloat16_t_bfloat16_t_bfloat16_t_int32_t_float_bfloat16_t",
            threads: 128,
            tg_memory: 0,
            reserved: 128,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "nemotron attention prompt custom_kernel_tf_attention_nax_bf16_n_t_t_bfloat16_t_bfloat16_t_bfloat16_t_int32_t_float_bfloat16_t",
            threads: 128,
            tg_memory: 0,
            reserved: 128,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "nemotron attention prompt custom_kernel_tf_attention_nax_bf16_t_n_t_bfloat16_t_bfloat16_t_bfloat16_t_int32_t_float_bfloat16_t",
            threads: 128,
            tg_memory: 0,
            reserved: 128,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "nemotron attention prompt custom_kernel_tf_attention_nax_bf16_t_t_t_bfloat16_t_bfloat16_t_bfloat16_t_int32_t_float_bfloat16_t",
            threads: 128,
            tg_memory: 0,
            reserved: 128,
            ..MetalLaunch::default()
        },
        ]
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// Upstream: `nemotron_attention_records.zig:29  test "main's
        /// Nemotron attention launches fit every Apple family"` needs
        /// `checkMetal` (unported); this pins the count and the
        /// unbuildable split.
        #[test]
        fn the_nemotron_attention_records_are_whole() {
            let records = records();
            assert_eq!(crate::contract::registry::check_metal(&records, true), 0);
            assert_eq!(records.len(), 26);
            assert_eq!(records.iter().filter(|r| r.unbuildable).count(), 8);
        }
    }
}

/// DeltaNet's register-slot and column pipelines.
///
/// Upstream: `delta_slots_records.zig`.
pub mod delta_slots_records {
    use super::*;

    /// Upstream: `delta_slots_records.zig:5  pub const records`.
    pub fn records() -> [MetalLaunch; 5] {
        [
        MetalLaunch {
            name: "core deltanet tf_delta_gdn_tree_slots_1",
            threads: 128,
            tg_memory: 0,
            m1: 1024,
            m2: 1024,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "core deltanet tf_delta_gdn_tree_slots_2",
            threads: 128,
            tg_memory: 0,
            m1: 1024,
            m2: 1024,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "core deltanet tf_delta_gdn_tree_slots_4",
            threads: 128,
            tg_memory: 0,
            m1: 1024,
            m2: 1024,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "core deltanet tf_delta_gdn_tree_slots_8",
            threads: 128,
            tg_memory: 0,
            m1: 768,
            m2: 768,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "core deltanet tf_delta_gdn_tree_slots_16",
            threads: 128,
            tg_memory: 0,
            m1: 1024,
            m2: 1024,
            ..MetalLaunch::default()
        },
        ]
    }

    /// Upstream: `delta_slots_records.zig:16  pub const columns`.
    pub fn columns() -> [MetalLaunch; 3] {
        [
        MetalLaunch {
            name: "core deltanet tf_delta_gdn_columns_1",
            threads: 32,
            tg_memory: 2048,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "core deltanet tf_delta_gdn_columns_2",
            threads: 32,
            tg_memory: 4096,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "core deltanet tf_delta_gdn_columns_4",
            threads: 32,
            tg_memory: 8192,
            reserved: 32,
            ..MetalLaunch::default()
        },
        ]
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// Both upstream walks need `registry.all_metal` and `checkMetal`
        /// (unported); this pins the counts.
        #[test]
        fn the_slot_and_column_tables_are_whole() {
            assert_eq!(records().len(), 5);
            assert_eq!(crate::contract::registry::check_metal(&records(), true), 0);
            assert_eq!(crate::contract::registry::check_metal(&columns(), true), 0);
            assert_eq!(columns().len(), 3);
        }
    }
}


/// Idol's launches, each source-reserved: the denoiser's, the decoders', the
/// VAE's and BiRefNet's.
///
/// Upstream: `idol_records.zig`.
pub mod idol_records {
    use super::*;

    /// Upstream: `idol_records.zig` `const denoiser`.
    fn denoiser() -> [MetalLaunch; 24] {
        [
        MetalLaunch {
            name: "idol id_linear_00",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "idol id_linear_01",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "idol id_linear_10",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "idol id_linear_11",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "idol id_linear_gelu_00",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "idol id_linear_gelu_01",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "idol id_linear_gelu_10",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "idol id_linear_gelu_11",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "idol id_split_0",
            threads: 128,
            tg_memory: 0,
            reserved: 128,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "idol id_split_1",
            threads: 128,
            tg_memory: 0,
            reserved: 128,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "idol id_gemm32",
            threads: 128,
            tg_memory: 19456,
            reserved: 128,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "idol id_norm",
            threads: 256,
            tg_memory: 144,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "idol id_norm32",
            threads: 256,
            tg_memory: 144,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "idol id_norm_split",
            threads: 256,
            tg_memory: 144,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "idol id_repo",
            threads: 64,
            tg_memory: 704,
            reserved: 64,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "idol id_qk",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "idol id_gate_add",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "idol id_embed",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "idol id_cond",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "idol id_bias32",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "idol id_attention_00",
            threads: 128,
            tg_memory: 0,
            reserved: 128,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "idol id_attention_01",
            threads: 128,
            tg_memory: 0,
            reserved: 128,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "idol id_attention_10",
            threads: 128,
            tg_memory: 0,
            reserved: 128,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "idol id_attention_11",
            threads: 128,
            tg_memory: 0,
            reserved: 128,
            ..MetalLaunch::default()
        },
        ]
    }

    /// Upstream: `idol_records.zig` `const decoder`.
    fn decoder() -> [MetalLaunch; 9] {
        [
        MetalLaunch {
            name: "idol decoder dec_embed",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "idol decoder dec_half",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "idol decoder dec_kv",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "idol decoder dec_heads",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "idol decoder dec_attention_few",
            threads: 256,
            tg_memory: 2352,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "idol decoder dec_attention_00",
            threads: 128,
            tg_memory: 0,
            reserved: 128,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "idol decoder dec_attention_01",
            threads: 128,
            tg_memory: 0,
            reserved: 128,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "idol decoder dec_attention_10",
            threads: 128,
            tg_memory: 0,
            reserved: 128,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "idol decoder dec_attention_11",
            threads: 128,
            tg_memory: 0,
            reserved: 128,
            ..MetalLaunch::default()
        },
        ]
    }

    /// Upstream: `idol_records.zig` `const vae`.
    fn vae() -> [MetalLaunch; 8] {
        [
        MetalLaunch {
            name: "idol vae iv_conv_in",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "idol vae iv_conv",
            threads: 128,
            tg_memory: 26624,
            reserved: 128,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "idol vae iv_wino",
            threads: 512,
            tg_memory: 32768,
            reserved: 512,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "idol vae iv_norm",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "idol vae iv_group_part",
            threads: 512,
            tg_memory: 2048,
            reserved: 512,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "idol vae iv_group_finish",
            threads: 1024,
            tg_memory: 0,
            reserved: 1024,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "idol vae iv_attention",
            threads: 128,
            tg_memory: 5168,
            reserved: 128,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "idol vae iv_tokens",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        ]
    }

    /// Upstream: `idol_records.zig` `const birefnet`.
    fn birefnet() -> [MetalLaunch; 10] {
        [
        MetalLaunch {
            name: "idol birefnet br_conv",
            threads: 128,
            tg_memory: 26624,
            reserved: 128,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "idol birefnet br_norm",
            threads: 256,
            tg_memory: 32,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "idol birefnet br_window",
            threads: 192,
            tg_memory: 28416,
            reserved: 192,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "idol birefnet br_resize",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "idol birefnet br_tiles",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "idol birefnet br_conv3",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "idol birefnet br_deform",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "idol birefnet br_pool",
            threads: 256,
            tg_memory: 32,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "idol birefnet br_gate",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "idol birefnet br_head",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        ]
    }

    /// Upstream: `idol_records.zig:4  pub const records`.
    pub fn records() -> Vec<MetalLaunch> {
        let mut out = denoiser().to_vec();
        out.extend_from_slice(&decoder());
        out.extend_from_slice(&vae());
        out.extend_from_slice(&birefnet());
        out
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// Upstream: `idol_records.zig:44  test "the Idol launches fit every
        /// Apple family, one record a pipeline"`; its `checkMetal` half is
        /// unported, the count is mirrored.
        #[test]
        fn the_idol_launches_are_whole() {
            assert_eq!(records().len(), 24 + 9 + 8 + 10);
            assert_eq!(crate::contract::registry::check_metal(&records(), true), 0);
        }
    }
}


/// Byte-lane launch envelopes; the standalone sums compiled for M1/M2 even
/// when tensor ops cannot.
///
/// Upstream: `lane_q8_records.zig`.
pub mod lane_q8_records {
    use super::*;

    /// Why a lane source's envelope is not the usual one.
    ///
    /// Upstream: `lane_q8_records.zig:3  pub const Bad`.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub enum Bad {
        #[default]
        None,
        Group,
        Stride,
    }

    /// One byte-lane source and the shapes its envelope is derived from.
    ///
    /// Upstream: `lane_q8_records.zig:4  pub const Source`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Source {
        pub name: &'static str,
        pub n: usize,
        pub k: usize,
        pub sk: usize,
        pub group: usize,
        pub sums: bool,
        pub pf: usize,
        pub f32_out: bool,
        pub bad: Bad,
    }

    impl Default for Source {
        fn default() -> Source {
            Source {
                name: "",
                n: 0,
                k: 0,
                sk: 0,
                group: 64,
                sums: false,
                pf: 1,
                f32_out: false,
                bad: Bad::None,
            }
        }
    }

    /// Upstream: `lane_q8_records.zig:5  pub const sources`.
    pub fn sources() -> [Source; 24] {
        [
        Source {
            name: "qwen27 q8 exact fp32 sk1 tf_lane",
            n: 512,
            k: 512,
            sk: 1,
            sums: true,
            f32_out: true,
            ..Source::default()
        },
        Source {
            name: "qwen27 q8 exact fp32 sk8 tf_lane",
            n: 512,
            k: 512,
            sk: 8,
            sums: true,
            f32_out: true,
            ..Source::default()
        },
        Source {
            name: "qwen27 q8 direct head tf_lane",
            n: 248320,
            k: 5120,
            sk: 1,
            ..Source::default()
        },
        Source {
            name: "qwen27 q8 direct mlp tf_lane",
            n: 34816,
            k: 5120,
            sk: 2,
            ..Source::default()
        },
        Source {
            name: "qwen27 q8 direct qkv tf_lane",
            n: 10240,
            k: 5120,
            sk: 4,
            ..Source::default()
        },
        Source {
            name: "qwen27 q8 direct down tf_lane",
            n: 5120,
            k: 17408,
            sk: 8,
            ..Source::default()
        },
        Source {
            name: "qwen27 q8 prepared head tf_lane",
            n: 248320,
            k: 5120,
            sk: 1,
            sums: true,
            ..Source::default()
        },
        Source {
            name: "qwen27 q8 prepared mlp tf_lane",
            n: 34816,
            k: 5120,
            sk: 2,
            sums: true,
            ..Source::default()
        },
        Source {
            name: "qwen27 q8 prepared qkv tf_lane",
            n: 10240,
            k: 5120,
            sk: 4,
            sums: true,
            ..Source::default()
        },
        Source {
            name: "qwen27 q8 prepared z tf_lane",
            n: 12288,
            k: 5120,
            sk: 4,
            sums: true,
            ..Source::default()
        },
        Source {
            name: "qwen27 q8 prepared out tf_lane",
            n: 5120,
            k: 6144,
            sk: 8,
            sums: true,
            ..Source::default()
        },
        Source {
            name: "qwen27 q8 prepared down tf_lane",
            n: 5120,
            k: 17408,
            sk: 8,
            sums: true,
            ..Source::default()
        },
        Source {
            name: "qwen27 q8 prepared ab tf_lane",
            n: 2048,
            k: 5120,
            sk: 8,
            sums: true,
            ..Source::default()
        },
        Source {
            name: "qwen27 q8 prepared gdn tf_lane",
            n: 6240,
            k: 5120,
            sk: 8,
            sums: true,
            ..Source::default()
        },
        Source {
            name: "qwen27 q8 exact bad-group tf_lane",
            n: 10240,
            k: 5120,
            sk: 4,
            sums: true,
            bad: Bad::Group,
            ..Source::default()
        },
        Source {
            name: "qwen27 q8 exact bad-stride tf_lane",
            n: 10240,
            k: 5120,
            sk: 4,
            sums: true,
            bad: Bad::Stride,
            ..Source::default()
        },
        Source {
            name: "qwen27 q8 exact g32 tf_lane",
            n: 512,
            k: 512,
            sk: 1,
            group: 32,
            ..Source::default()
        },
        Source {
            name: "qwen27 q8 exact g128 tf_lane",
            n: 512,
            k: 512,
            sk: 4,
            group: 128,
            ..Source::default()
        },
        Source {
            name: "qwen27 q8 exact pf2 tf_lane",
            n: 512,
            k: 512,
            sk: 2,
            sums: true,
            pf: 2,
            ..Source::default()
        },
        Source {
            name: "qwen27 q8 exact fallback tf_lane",
            n: 512,
            k: 512,
            sk: 2,
            sums: true,
            ..Source::default()
        },
        Source {
            name: "qwen27 q8 exact fallback tf_lane_sums",
            n: 512,
            k: 512,
            sk: 2,
            sums: true,
            ..Source::default()
        },
        Source {
            name: "qwen27 q8 prepared norm tf_lane_sums",
            n: 10240,
            k: 5120,
            sk: 4,
            sums: true,
            ..Source::default()
        },
        Source {
            name: "qwen27 q8 prepared out tf_lane_sums",
            n: 5120,
            k: 6144,
            sk: 8,
            sums: true,
            ..Source::default()
        },
        Source {
            name: "qwen27 q8 prepared down tf_lane_sums",
            n: 5120,
            k: 17408,
            sk: 8,
            sums: true,
            ..Source::default()
        },
        ]
    }

    /// Upstream: `lane_q8_records.zig:31  pub const records`.
    pub fn records() -> [MetalLaunch; 24] {
        let mut out = [MetalLaunch::default(); 24];
        for (slot, s) in out.iter_mut().zip(sources()) {
            let sum = s.name.ends_with("tf_lane_sums");
            let groups = s.sk.saturating_sub(1).max(1);
            let threads = if sum { 256 } else { 32 * s.sk };
            let memory = if sum { 0 } else { groups * 16 * 32 * 4 };
            *slot = MetalLaunch {
                name: s.name,
                threads: threads as u32,
                tg_memory: memory as u32,
                m1: if sum { 1024 } else { 0 },
                m2: if sum { 1024 } else { 0 },
                offline: sum,
                ..MetalLaunch::default()
            };
        }
        out
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// Upstream: `lane_q8_records.zig:44  test "byte lane records:
        /// standalone sums have measured offline limits; tensor ops stay
        /// unmeasured"`.
        #[test]
        fn the_sums_have_measured_offline_limits() {
            let mut count = 0;
            for r in records() {
                let sum = r.name.ends_with("tf_lane_sums");
                assert_eq!(sum, r.offline);
                assert_eq!(if sum { 1024 } else { 0 }, r.m1);
                assert_eq!(r.m1, r.m2);
                if sum {
                    count += 1;
                    assert_eq!(r.threads, 256);
                    assert_eq!(r.tg_memory, 0);
                }
            }
            assert_eq!(count, 4);
        }
    }
}

/// Inkling 2 Mini image-tower launches.
///
/// Upstream: `inkling2_vision_metal_records.zig`.
pub mod inkling2_vision_metal_records {
    use super::*;

    /// Upstream: `inkling2_vision_metal_records.zig:22  pub const records`.
    pub fn records() -> [MetalLaunch; 26] {
        [
        MetalLaunch {
            name: "metal inkling2 vision ik2v_pack",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "metal inkling2 vision ik2v_embed",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "metal inkling2 vision ik2v_layer_norm",
            threads: 256,
            tg_memory: 144,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "metal inkling2 vision ik2v_qkv",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "metal inkling2 vision ik2v_softmax",
            threads: 256,
            tg_memory: 144,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "metal inkling2 vision ik2v_heads",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "metal inkling2 vision ik2v_bias_gelu",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "metal inkling2 vision ik2v_gelu_rows",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "metal inkling2 vision ik2v_residual",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "metal inkling2 vision ik2_gemm_bf16_nt_00",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "metal inkling2 vision ik2_gemm_bf16_nt_01",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "metal inkling2 vision ik2_gemm_bf16_nt_10",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "metal inkling2 vision ik2_gemm_bf16_nt_11",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "metal inkling2 vision ik2_gemm_bf16f_nt_00",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "metal inkling2 vision ik2_gemm_bf16f_nt_01",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "metal inkling2 vision ik2_gemm_bf16f_nt_10",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "metal inkling2 vision ik2_gemm_bf16f_nt_11",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "metal inkling2 vision ik2_gemm_score_nt_00",
            threads: 256,
            tg_memory: 8704,
            reserved: 256,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "metal inkling2 vision ik2_gemm_score_nt_01",
            threads: 256,
            tg_memory: 8704,
            reserved: 256,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "metal inkling2 vision ik2_gemm_score_nt_10",
            threads: 256,
            tg_memory: 8704,
            reserved: 256,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "metal inkling2 vision ik2_gemm_score_nt_11",
            threads: 256,
            tg_memory: 8704,
            reserved: 256,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "metal inkling2 vision ik2_gemm_prob_nn_00",
            threads: 256,
            tg_memory: 8704,
            reserved: 256,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "metal inkling2 vision ik2_gemm_prob_nn_01",
            threads: 256,
            tg_memory: 8704,
            reserved: 256,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "metal inkling2 vision ik2_gemm_prob_nn_10",
            threads: 256,
            tg_memory: 8704,
            reserved: 256,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "metal inkling2 vision ik2_gemm_prob_nn_11",
            threads: 256,
            tg_memory: 8704,
            reserved: 256,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "metal inkling2 vision ik2_gemm_bf16_nt_rows",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            offline: false,
            ..MetalLaunch::default()
        },
        ]
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// Upstream: `inkling2_vision_metal_records.zig:41  test "Inkling 2
        /// Mini image-tower launch declarations fit all Apple families"` needs
        /// `checkMetal` (unported); this pins the count and the GEMM staging.
        #[test]
        fn the_vision_tower_records_are_whole() {
            let records = records();
            assert_eq!(crate::contract::registry::check_metal(&records, true), 0);
            assert_eq!(records.len(), 26);
            for r in &records {
                if r.name.contains("ik2_gemm_") && !r.name.ends_with("_rows") {
                    let bf16 = r.name.contains("ik2_gemm_bf16");
                    assert_eq!(r.tg_memory, if bf16 { 0 } else { 8704 });
                }
            }
        }
    }
}


/// Upstream: `dsv41_attn_records.zig`.
pub mod dsv41_attn_records {
    use super::*;

    /// Upstream: `dsv41_attn_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 14] {
        [
        MetalLaunch {
            name: "dsv41 attn decode f32 tf_dsv41_attn_dec_f32",
            threads: 160,
            tg_memory: 12352,
            reserved: 160,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 attn decode bf16 tf_dsv41_attn_dec_bf16",
            threads: 160,
            tg_memory: 12352,
            reserved: 160,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 attn decode prefetch f32 tf_dsv41_attn_dec_pf_f32",
            threads: 160,
            tg_memory: 12352,
            reserved: 160,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 attn decode prefetch bf16 tf_dsv41_attn_dec_pf_bf16",
            threads: 160,
            tg_memory: 12352,
            reserved: 160,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 attn decode segs bf16 tf_dsv41_attn_dec_segs_bf16",
            threads: 160,
            tg_memory: 12352,
            reserved: 160,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 attn decode segs prefetch bf16 tf_dsv41_attn_dec_segs_pf_bf16",
            threads: 160,
            tg_memory: 12352,
            reserved: 160,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 attn decode swa bf16 tf_dsv41_attn_dec_swa_bf16",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 attn decode swa prefetch bf16 tf_dsv41_attn_dec_swa_pf_bf16",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 attn decode segs swa bf16 tf_dsv41_attn_dec_segs_swa_bf16",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 attn decode segs swa prefetch bf16 tf_dsv41_attn_dec_segs_swa_pf_bf16",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 attn decode 2sg prefetch bf16 tf_dsv41_attn_dec_2sg_pf_bf16",
            threads: 64,
            tg_memory: 2576,
            reserved: 64,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 attn decode segs 2sg prefetch bf16 tf_dsv41_attn_dec_segs_2sg_pf_bf16",
            threads: 64,
            tg_memory: 2576,
            reserved: 64,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 attn prompt f32 tf_dsv41_attn_pre_f32",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 attn prompt bf16 tf_dsv41_attn_pre_bf16",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        ]
    }
}

/// Upstream: `dsv41_cand_records.zig`.
pub mod dsv41_cand_records {
    use super::*;

    /// Upstream: `dsv41_cand_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 2] {
        [
        MetalLaunch {
            name: "dsv41 cand tf_cand",
            threads: 1024,
            tg_memory: 8592,
            reserved: 1024,
            m1: 1024,
            m2: 1024,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 cand segs tf_cand_segs",
            threads: 1024,
            tg_memory: 8592,
            reserved: 1024,
            m1: 1024,
            m2: 1024,
            ..MetalLaunch::default()
        },
        ]
    }
}

/// Upstream: `dsv41_compress_records.zig`.
pub mod dsv41_compress_records {
    use super::*;

    /// Upstream: `dsv41_compress_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 6] {
        [
        MetalLaunch {
            name: "dsv41 compress pool tf_dsv41_c_pool2",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 compress fp4 round trip tf_dsv41_c_fp4rt",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 compress fp4 pack tf_dsv41_c_fp4pack",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 compress pool segs tf_dsv41_c_pool2_segs",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 compress fp4 round trip segs tf_dsv41_c_fp4rt_segs",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 compress fp4 pack segs tf_dsv41_c_fp4pack_segs",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        ]
    }
}

/// Upstream: `dsv41_dspark_records.zig`.
pub mod dsv41_dspark_records {
    use super::*;

    /// Upstream: `dsv41_dspark_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 1] {
        [
        MetalLaunch {
            name: "dsv41 dspark attn tf_dsv41_attn_dspark_bf16",
            threads: 512,
            tg_memory: 4096,
            reserved: 512,
            ..MetalLaunch::default()
        },
        ]
    }
}

/// Upstream: `dsv41_engram_records.zig`.
pub mod dsv41_engram_records {
    use super::*;

    /// Upstream: `dsv41_engram_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 4] {
        [
        MetalLaunch {
            name: "dsv41 engram embed tf_dsv41_engram_embed",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 engram aq tf_dsv41_engram_aq",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 engram gate tf_dsv41_engram_gate",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 engram add tf_dsv41_engram_add",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        ]
    }
}

/// Upstream: `dsv41_exl3_rows_records.zig`.
/// DeepSeek V4.1's 2-16 row EXL3 projection and its gate/up SwiGLU.
///
/// Upstream: `dsv41_exl3_rows_records.zig`.
pub mod dsv41_exl3_rows_records {
    use super::*;

    /// Upstream: `dsv41_exl3_rows_records.zig:9  pub const records`.
    pub fn records() -> [MetalLaunch; 5] {
        [
        MetalLaunch {
            name: "dsv41 exl3 rows tf_exl3_matmul_rows1x2",
            threads: 32,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 exl3 rows tf_exl3_matmul_rows1x4",
            threads: 32,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 exl3 rows tf_exl3_matmul_rows1x8",
            threads: 32,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 exl3 rows tf_exl3_matmul_rows2x8",
            threads: 32,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 exl3 rows tf_exl3_swiglu",
            threads: 32,
            reserved: 32,
            ..MetalLaunch::default()
        },
        ]
    }
}

/// Upstream: `dsv41_experts_records.zig`.
pub mod dsv41_experts_records {
    use super::*;

    /// Upstream: `dsv41_experts_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 11] {
        [
        MetalLaunch {
            name: "dsv41 experts plan tf_dsv41_route_plan",
            threads: 1024,
            tg_memory: 12544,
            m1: 1024,
            m2: 1024,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 experts up r1 tf_dsv41_xp_up_r1",
            threads: 256,
            tg_memory: 5888,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 experts up r2 tf_dsv41_xp_up_r2",
            threads: 256,
            tg_memory: 11776,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 experts up r4 tf_dsv41_xp_up_r4",
            threads: 256,
            tg_memory: 23552,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 experts quant tf_dsv41_xp_quant",
            threads: 32,
            tg_memory: 0,
            m1: 1024,
            m2: 1024,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 experts up coded one tf_dsv41_xp_upc_one",
            threads: 256,
            tg_memory: 13568,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 experts up coded rows tf_dsv41_xp_upc_rows",
            threads: 256,
            tg_memory: 1024,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 experts down one tf_dsv41_xp_down_one",
            threads: 256,
            tg_memory: 7680,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 experts down rows tf_dsv41_xp_down_rows",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 experts combine tf_dsv41_xp_combine",
            threads: 256,
            tg_memory: 0,
            m1: 1024,
            m2: 1024,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 experts combine f32 tf_dsv41_xp_combine_f32",
            threads: 256,
            tg_memory: 0,
            m1: 1024,
            m2: 1024,
            ..MetalLaunch::default()
        },
        ]
    }
}

/// Upstream: `dsv41_fold_records.zig`.
pub mod dsv41_fold_records {
    use super::*;

    /// Upstream: `dsv41_fold_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 3] {
        [
        MetalLaunch {
            name: "dsv41 fold combpost tf_dsv41_o_combpost",
            threads: 64,
            tg_memory: 0,
            reserved: 64,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 fold prenorm tf_dsv41_o_prenorm",
            threads: 1024,
            tg_memory: 20512,
            reserved: 1024,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 fold postnorm tf_dsv41_o_postnorm",
            threads: 1024,
            tg_memory: 20512,
            reserved: 1024,
            ..MetalLaunch::default()
        },
        ]
    }
}

/// Upstream: `dsv41_fp8_mma_records.zig`.
pub mod dsv41_fp8_mma_records {
    use super::*;

    /// Upstream: `dsv41_fp8_mma_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 2] {
        [
        MetalLaunch {
            name: "dsv41 fp8 mma tf_dsv41_fp8_mma_f32",
            threads: 128,
            tg_memory: 18432,
            reserved: 128,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 fp8 mma tf_dsv41_fp8_mma_bf16",
            threads: 128,
            tg_memory: 18432,
            reserved: 128,
            ..MetalLaunch::default()
        },
        ]
    }
}

/// Upstream: `dsv41_glue_records.zig`.
pub mod dsv41_glue_records {
    use super::*;

    /// Upstream: `dsv41_glue_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 9] {
        [
        MetalLaunch {
            name: "dsv41 glue rms bf16w tf_dsv41_rms_bf16w",
            threads: 256,
            tg_memory: 32,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 glue rms f32w tf_dsv41_rms_f32w",
            threads: 256,
            tg_memory: 32,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 glue embed tf_dsv41_embed",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 glue join tf_dsv41_moe_join",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 glue mean tf_dsv41_hc_mean",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 glue rope tf_dsv41_rope",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 glue fp8 round trip tf_dsv41_fp8_rt",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 glue fp4 e8m0 round trip tf_dsv41_fp4_rt32",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 glue fp4 e4m3 round trip tf_dsv41_fp4_rt16",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        ]
    }
}

/// Upstream: `dsv41_glue_tmp_records.zig`.
pub mod dsv41_glue_tmp_records {
    use super::*;

    /// Upstream: `dsv41_glue_tmp_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 14] {
        [
        MetalLaunch {
            name: "dsv41 glue_tmp rmsnorm tf_dsv41_g_rmsnorm",
            threads: 256,
            tg_memory: 32,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 glue_tmp rope tf_dsv41_g_rope",
            threads: 64,
            tg_memory: 0,
            reserved: 64,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 glue_tmp fp4pack tf_dsv41_g_fp4pack",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 glue_tmp fp4rt tf_dsv41_g_fp4rt",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 glue_tmp pool2 tf_dsv41_g_pool2",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 glue_tmp mv f32 tf_dsv41_g_mv_f32",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 glue_tmp mv bf16 tf_dsv41_g_mv_bf16",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 glue_tmp cand tf_dsv41_g_cand",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 glue_tmp hcmix tf_dsv41_g_hcmix",
            threads: 256,
            tg_memory: 128,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 glue_tmp hcpre tf_dsv41_g_hcpre",
            threads: 64,
            tg_memory: 0,
            reserved: 64,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 glue_tmp hcpost tf_dsv41_g_hcpost",
            threads: 64,
            tg_memory: 0,
            reserved: 64,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 glue_tmp scatter tf_dsv41_g_scatter",
            threads: 64,
            tg_memory: 0,
            reserved: 64,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 glue_tmp embed tf_dsv41_g_embed",
            threads: 64,
            tg_memory: 0,
            reserved: 64,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 glue_tmp hcmean tf_dsv41_g_hcmean",
            threads: 64,
            tg_memory: 0,
            reserved: 64,
            ..MetalLaunch::default()
        },
        ]
    }
}

/// Upstream: `dsv41_hc_records.zig`.
pub mod dsv41_hc_records {
    use super::*;

    /// Upstream: `dsv41_hc_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 3] {
        [
        MetalLaunch {
            name: "dsv41 hc mix tf_dsv41_hc_mix",
            threads: 256,
            tg_memory: 800,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 hc pre tf_dsv41_hc_pre",
            threads: 64,
            tg_memory: 0,
            reserved: 64,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 hc post tf_dsv41_hc_post",
            threads: 64,
            tg_memory: 0,
            reserved: 64,
            ..MetalLaunch::default()
        },
        ]
    }
}

/// Upstream: `dsv41_index_records.zig`.
pub mod dsv41_index_records {
    use super::*;

    /// Upstream: `dsv41_index_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 3] {
        [
        MetalLaunch {
            name: "dsv41 ix scores tf_dsv41_ix_scores",
            threads: 128,
            tg_memory: 0,
            reserved: 128,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 ix scores tf_dsv41_ix_scores_dec",
            threads: 256,
            tg_memory: 16640,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 ix scores segs tf_dsv41_ix_scores_dec_segs",
            threads: 256,
            tg_memory: 16640,
            reserved: 256,
            ..MetalLaunch::default()
        },
        ]
    }
}

/// Upstream: `dsv41_mv_mma_records.zig`.
pub mod dsv41_mv_mma_records {
    use super::*;

    /// Upstream: `dsv41_mv_mma_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 2] {
        [
        MetalLaunch {
            name: "dsv41 mv mma tf_dsv41_mv_mma_f32",
            threads: 128,
            tg_memory: 16384,
            reserved: 128,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 mv mma tf_dsv41_mv_mma_bf16",
            threads: 128,
            tg_memory: 16384,
            reserved: 128,
            ..MetalLaunch::default()
        },
        ]
    }
}

/// Upstream: `dsv41_route_records.zig`.
pub mod dsv41_route_records {
    use super::*;

    /// Upstream: `dsv41_route_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 4] {
        [
        MetalLaunch {
            name: "dsv41 route backbone tf_dsv41_route_select",
            threads: 32,
            tg_memory: 0,
            m1: 832,
            m2: 832,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 route drafter tf_dsv41_route_select",
            threads: 32,
            tg_memory: 0,
            m1: 1024,
            m2: 1024,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 route backbone gate plan tf_dsv41_route_gate_plan",
            threads: 1024,
            tg_memory: 15456,
            reserved: 1024,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 route drafter gate plan tf_dsv41_route_gate_plan",
            threads: 1024,
            tg_memory: 15456,
            reserved: 1024,
            ..MetalLaunch::default()
        },
        ]
    }
}

/// Upstream: `dsv41_topk512_records.zig`.
pub mod dsv41_topk512_records {
    use super::*;

    /// Upstream: `dsv41_topk512_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 1] {
        [
        MetalLaunch {
            name: "dsv41 topk512 tf_topk512",
            threads: 1024,
            tg_memory: 8592,
            reserved: 1024,
            m1: 1024,
            m2: 1024,
            ..MetalLaunch::default()
        },
        ]
    }
}

/// Upstream: `dsv41_vision_records.zig`.
pub mod dsv41_vision_records {
    use super::*;

    /// Upstream: `dsv41_vision_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 6] {
        [
        MetalLaunch {
            name: "dsv41 vision epilogue tf_dsv41_vis_epi",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 vision qkv rope tf_dsv41_vis_qkv",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 vision attention tf_dsv41_vis_attn",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 vision swiglu tf_dsv41_vis_swiglu",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 vision unshuffle tf_dsv41_vis_unshuffle",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 vision merge tf_dsv41_vis_merge",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        ]
    }
}

/// Upstream: `dsv41_x3_records.zig`.
pub mod dsv41_x3_records {
    use super::*;

    /// Upstream: `dsv41_x3_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 3] {
        [
        MetalLaunch {
            name: "dsv41 x3 up tf_dsv41_x3_up",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 x3 down tf_dsv41_x3_down",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 x3 act tf_dsv41_x3_act",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        ]
    }
}

/// Upstream: `dsv41_xmma_records.zig`.
pub mod dsv41_xmma_records {
    use super::*;

    /// Upstream: `dsv41_xmma_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 8] {
        [
        MetalLaunch {
            name: "dsv41 xmma tiles tf_dsv41_xm_tiles",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 xmma quant tf_dsv41_xm_quant",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 xmma up tf_dsv41_xm_up",
            threads: 64,
            tg_memory: 4096,
            reserved: 64,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 xmma down tf_dsv41_xm_down",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 xmma units quant tf_dsv41_xu_quant",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 xmma units up tf_dsv41_xu_up",
            threads: 512,
            tg_memory: 16384,
            reserved: 512,
            offline: false,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 xmma units dprep tf_dsv41_xu_dprep",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 xmma units down tf_dsv41_xu_down",
            threads: 512,
            tg_memory: 16384,
            reserved: 512,
            offline: false,
            ..MetalLaunch::default()
        },
        ]
    }
}

#[cfg(test)]
mod metal_dsv41_records {
    use super::*;

    #[test]
    fn the_dsv41_metal_batch_is_whole() {
        assert_eq!(dsv41_attn_records::records().len(), 14);
        assert_eq!(dsv41_cand_records::records().len(), 2);
        assert_eq!(dsv41_compress_records::records().len(), 6);
        assert_eq!(dsv41_dspark_records::records().len(), 1);
        assert_eq!(dsv41_engram_records::records().len(), 4);
        assert_eq!(dsv41_exl3_rows_records::records().len(), 5);
        assert_eq!(dsv41_experts_records::records().len(), 11);
        assert_eq!(dsv41_fold_records::records().len(), 3);
        assert_eq!(dsv41_fp8_mma_records::records().len(), 2);
        assert_eq!(dsv41_glue_records::records().len(), 9);
        assert_eq!(dsv41_glue_tmp_records::records().len(), 14);
        assert_eq!(dsv41_hc_records::records().len(), 3);
        assert_eq!(dsv41_index_records::records().len(), 3);
        assert_eq!(dsv41_mv_mma_records::records().len(), 2);
        assert_eq!(dsv41_route_records::records().len(), 4);
        assert_eq!(dsv41_topk512_records::records().len(), 1);
        assert_eq!(dsv41_vision_records::records().len(), 6);
        assert_eq!(dsv41_x3_records::records().len(), 3);
        assert_eq!(dsv41_xmma_records::records().len(), 8);
    }
}


/// Upstream: `dsv41_fp8_records.zig`.
pub mod dsv41_fp8_records {
    use super::*;

    /// Upstream: `dsv41_fp8_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 12] {
        [
        MetalLaunch {
            name: "dsv41 fp8 rows part a tf_dsv41_fp8_a_r1",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 fp8 rows part a tf_dsv41_fp8_a_r2",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 fp8 rows part a tf_dsv41_fp8_a_r4",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 fp8 rows part a tf_dsv41_fp8_a_r8",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 fp8 rows part a tf_dsv41_fp8_a_r16",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 fp8 rows part b tf_dsv41_fp8_b_r1",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 fp8 rows part b tf_dsv41_fp8_b_r2",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 fp8 rows part b tf_dsv41_fp8_b_r4",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 fp8 rows part b tf_dsv41_fp8_b_r8",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 fp8 rows part b tf_dsv41_fp8_b_r16",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 fp8 rows finish tf_dsv41_fp8_finish_f32",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 fp8 rows finish tf_dsv41_fp8_finish_bf16",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        ]
    }
}

/// Upstream: `dsv41_fp8_tile_records.zig`.
pub mod dsv41_fp8_tile_records {
    use super::*;

    /// Upstream: `dsv41_fp8_tile_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 8] {
        [
        MetalLaunch {
            name: "dsv41 fp8 tile tf_dsv41_fp8_tile_r8_c8_f32",
            threads: 512,
            tg_memory: 18432,
            reserved: 512,
            m1: 512,
            m2: 512,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 fp8 tile tf_dsv41_fp8_tile_r8_c8_bf16",
            threads: 512,
            tg_memory: 18432,
            reserved: 512,
            m1: 512,
            m2: 512,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 fp8 tile tf_dsv41_fp8_tile_r16_c8_f32",
            threads: 512,
            tg_memory: 18432,
            reserved: 512,
            m1: 512,
            m2: 512,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 fp8 tile tf_dsv41_fp8_tile_r16_c8_bf16",
            threads: 512,
            tg_memory: 18432,
            reserved: 512,
            m1: 512,
            m2: 512,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 fp8 tile tf_dsv41_fp8_tile_r8_c16_f32",
            threads: 512,
            tg_memory: 18432,
            reserved: 512,
            m1: 512,
            m2: 512,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 fp8 tile tf_dsv41_fp8_tile_r8_c16_bf16",
            threads: 512,
            tg_memory: 18432,
            reserved: 512,
            m1: 512,
            m2: 512,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 fp8 tile tf_dsv41_fp8_tile_r16_c16_f32",
            threads: 512,
            tg_memory: 18432,
            reserved: 512,
            m1: 512,
            m2: 512,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 fp8 tile tf_dsv41_fp8_tile_r16_c16_bf16",
            threads: 512,
            tg_memory: 18432,
            reserved: 512,
            m1: 512,
            m2: 512,
            ..MetalLaunch::default()
        },
        ]
    }
}

/// Upstream: `dsv41_mv_records.zig`.
pub mod dsv41_mv_records {
    use super::*;

    /// Upstream: `dsv41_mv_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 24] {
        [
        MetalLaunch {
            name: "dsv41 mv tf_dsv41_mv_bf16w_f32o_r1c1",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 mv tf_dsv41_mv_bf16w_f32o_r2c1",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 mv tf_dsv41_mv_bf16w_f32o_r4c1",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 mv tf_dsv41_mv_bf16w_f32o_r4c2",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 mv tf_dsv41_mv_bf16w_f32o_r8c2",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 mv tf_dsv41_mv_bf16w_f32o_r16c2",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 mv tf_dsv41_mv_bf16w_bf16o_r1c1",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 mv tf_dsv41_mv_bf16w_bf16o_r2c1",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 mv tf_dsv41_mv_bf16w_bf16o_r4c1",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 mv tf_dsv41_mv_bf16w_bf16o_r4c2",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 mv tf_dsv41_mv_bf16w_bf16o_r8c2",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 mv tf_dsv41_mv_bf16w_bf16o_r16c2",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 mv tf_dsv41_mv_f32w_f32o_r1c1",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 mv tf_dsv41_mv_f32w_f32o_r2c1",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 mv tf_dsv41_mv_f32w_f32o_r4c1",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 mv tf_dsv41_mv_f32w_f32o_r4c2",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 mv tf_dsv41_mv_f32w_f32o_r8c2",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 mv tf_dsv41_mv_f32w_f32o_r16c2",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 mv tf_dsv41_mv_f32w_bf16o_r1c1",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 mv tf_dsv41_mv_f32w_bf16o_r2c1",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 mv tf_dsv41_mv_f32w_bf16o_r4c1",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 mv tf_dsv41_mv_f32w_bf16o_r4c2",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 mv tf_dsv41_mv_f32w_bf16o_r8c2",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 mv tf_dsv41_mv_f32w_bf16o_r16c2",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        ]
    }
}

/// Upstream: `dsv41_fused_records.zig`.
pub mod dsv41_fused_records {
    use super::*;

    /// Upstream: `dsv41_fused_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 22] {
        [
        MetalLaunch {
            name: "dsv41 fused hc part tf_dsv41_f_hcmix_part",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 fused hc fin tf_dsv41_f_hcmix_fin",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 fused kv tf_dsv41_f_kv",
            threads: 256,
            tg_memory: 32,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 fused swiglu tf_dsv41_f_swiglu",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 fused joinpost tf_dsv41_f_joinpost",
            threads: 64,
            tg_memory: 0,
            reserved: 64,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 fused pre a v20 tf_dsv41_f_pre_a_v20",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 fused pre a v32 tf_dsv41_f_pre_a_v32",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 fused pre b tf_dsv41_f_pre_b",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 fused actq tf_dsv41_f_actq",
            threads: 256,
            tg_memory: 0,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 fused kv segs tf_dsv41_f_kv_segs",
            threads: 256,
            tg_memory: 32,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 fused prenorm v1 tf_dsv41_f_prenorm_v1",
            threads: 256,
            tg_memory: 32,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 fused prenorm v2 tf_dsv41_f_prenorm_v2",
            threads: 256,
            tg_memory: 32,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 fused prenorm v5 tf_dsv41_f_prenorm_v5",
            threads: 256,
            tg_memory: 32,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 fused prenorm v8 tf_dsv41_f_prenorm_v8",
            threads: 256,
            tg_memory: 32,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 fused prenorm v20 tf_dsv41_f_prenorm_v20",
            threads: 256,
            tg_memory: 32,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 fused prenorm v32 tf_dsv41_f_prenorm_v32",
            threads: 256,
            tg_memory: 32,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 fused normq v1 tf_dsv41_f_normq_v1",
            threads: 256,
            tg_memory: 32,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 fused normq v2 tf_dsv41_f_normq_v2",
            threads: 256,
            tg_memory: 32,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 fused normq v5 tf_dsv41_f_normq_v5",
            threads: 256,
            tg_memory: 32,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 fused normq v8 tf_dsv41_f_normq_v8",
            threads: 256,
            tg_memory: 32,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 fused normq v20 tf_dsv41_f_normq_v20",
            threads: 256,
            tg_memory: 32,
            reserved: 256,
            ..MetalLaunch::default()
        },
        MetalLaunch {
            name: "dsv41 fused normq v32 tf_dsv41_f_normq_v32",
            threads: 256,
            tg_memory: 32,
            reserved: 256,
            ..MetalLaunch::default()
        },
        ]
    }
}

/// Upstream: `dsv41_exl3_records.zig`.
pub mod dsv41_exl3_records {
    use super::*;

    /// Upstream: `dsv41_exl3_records.zig` `pub const records`.
    pub fn records() -> [MetalLaunch; 1] {
        [
        MetalLaunch {
            name: "dsv41 exl3 row tf_exl3_matmul_row",
            threads: 32,
            tg_memory: 0,
            reserved: 32,
            ..MetalLaunch::default()
        },
        ]
    }
}

/// DeepSeek V4.1's Metal launches: the family's record modules chained.
///
/// Upstream: `dsv41_metal_records.zig`.
pub mod dsv41_metal_records {
    use super::*;

    /// Upstream: `dsv41_metal_records.zig:20  pub const records`.
    pub fn records() -> Vec<MetalLaunch> {
        let mut head = dsv41_fp8_records::records().to_vec();
        head.extend_from_slice(&dsv41_fp8_mma_records::records());
        head.extend_from_slice(&dsv41_fp8_tile_records::records());
        head.extend_from_slice(&dsv41_topk512_records::records());
        head.extend_from_slice(&dsv41_attn_records::records());
        head.extend_from_slice(&dsv41_experts_records::records());
        head.extend_from_slice(&dsv41_index_records::records());
        head.extend_from_slice(&dsv41_engram_records::records());
        head.extend_from_slice(&dsv41_glue_records::records());
        head.extend_from_slice(&dsv41_compress_records::records());
        head.extend_from_slice(&dsv41_cand_records::records());
        head.extend_from_slice(&dsv41_xmma_records::records());
        head.extend_from_slice(&dsv41_mv_records::records());
        head.extend_from_slice(&dsv41_mv_mma_records::records());
        head.extend_from_slice(&dsv41_x3_records::records());
        head.extend_from_slice(&dsv41_hc_records::records());
        head.extend_from_slice(&dsv41_fold_records::records());
        head.extend_from_slice(&dsv41_glue_tmp_records::records());
        head.extend_from_slice(&dsv41_fused_records::records());
        head.extend_from_slice(&dsv41_route_records::records());
        head.extend_from_slice(&dsv41_dspark_records::records());
        head.extend_from_slice(&dsv41_vision_records::records());
        head.extend_from_slice(&dsv41_exl3_records::records());
        head.extend_from_slice(&dsv41_exl3_rows_records::records());
        head
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// Upstream has no walk; this one pins the join to its components.
        #[test]
        fn the_dsv41_join_is_whole() {
            assert_eq!(
                records().len(),
                dsv41_fp8_records::records().len() + dsv41_fp8_mma_records::records().len() + dsv41_fp8_tile_records::records().len() + dsv41_topk512_records::records().len() + dsv41_attn_records::records().len() + dsv41_experts_records::records().len() + dsv41_index_records::records().len() + dsv41_engram_records::records().len() + dsv41_glue_records::records().len() + dsv41_compress_records::records().len() + dsv41_cand_records::records().len() + dsv41_xmma_records::records().len() + dsv41_mv_records::records().len() + dsv41_mv_mma_records::records().len() + dsv41_x3_records::records().len() + dsv41_hc_records::records().len() + dsv41_fold_records::records().len() + dsv41_glue_tmp_records::records().len() + dsv41_fused_records::records().len() + dsv41_route_records::records().len() + dsv41_dspark_records::records().len() + dsv41_vision_records::records().len() + dsv41_exl3_records::records().len() + dsv41_exl3_rows_records::records().len()
            );
        }
    }
}


/// SenseNova-Loop two-stream mHC Metal launches, 256 threads reserved.
///
/// Upstream: `sensenova_mhc_records.zig`.
pub mod sensenova_mhc_records {
    use super::*;

    /// Threadgroup bytes the norm passes stage.
    ///
    /// Upstream: `sensenova_mhc_records.zig:7  pub const pre_norm_tg_memory`.
    pub const PRE_NORM_TG_MEMORY: u32 = 16704;

    /// Upstream: `sensenova_mhc_records.zig:9  pub const records`.
    pub fn records() -> [MetalLaunch; 4] {
        [
            MetalLaunch {
                name: "sensenova mhc enter sn_mhc_enter",
                threads: 256,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "sensenova mhc pre_norm sn_mhc_pre_norm",
                threads: 256,
                tg_memory: PRE_NORM_TG_MEMORY,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "sensenova mhc post_merge sn_mhc_post_merge",
                threads: 256,
                reserved: 256,
                ..MetalLaunch::default()
            },
            MetalLaunch {
                name: "sensenova mhc post_and_pre_norm sn_mhc_post_and_pre_norm",
                threads: 256,
                tg_memory: PRE_NORM_TG_MEMORY,
                reserved: 256,
                ..MetalLaunch::default()
            },
        ]
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// Upstream: `sensenova_mhc_records.zig:15  test "SenseNova mHC
        /// launches fit every Apple GPU family"`.
        #[test]
        fn the_mhc_launches_fit_every_family() {
            assert_eq!(crate::contract::registry::check_metal(&records(), true), 0);
        }
    }
}

