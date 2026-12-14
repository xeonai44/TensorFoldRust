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
