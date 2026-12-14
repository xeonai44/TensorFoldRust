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
