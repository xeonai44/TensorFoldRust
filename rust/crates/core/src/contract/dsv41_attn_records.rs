//! DeepSeek V4.1 CSA2 attention launches: each source reserves its group size, which the launcher uses whole.
//!
//! Port of `zig/src/core/contract/dsv41_attn_records.zig` (23 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "dsv41 attn decode f32 tf_dsv41_attn_dec_f32",
        threads: 160,
        tg_memory: 12352,
        reserved: 160,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 attn decode bf16 tf_dsv41_attn_dec_bf16",
        threads: 160,
        tg_memory: 12352,
        reserved: 160,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 attn decode prefetch f32 tf_dsv41_attn_dec_pf_f32",
        threads: 160,
        tg_memory: 12352,
        reserved: 160,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 attn decode prefetch bf16 tf_dsv41_attn_dec_pf_bf16",
        threads: 160,
        tg_memory: 12352,
        reserved: 160,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 attn decode segs bf16 tf_dsv41_attn_dec_segs_bf16",
        threads: 160,
        tg_memory: 12352,
        reserved: 160,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 attn decode segs prefetch bf16 tf_dsv41_attn_dec_segs_pf_bf16",
        threads: 160,
        tg_memory: 12352,
        reserved: 160,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 attn decode swa bf16 tf_dsv41_attn_dec_swa_bf16",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 attn decode swa prefetch bf16 tf_dsv41_attn_dec_swa_pf_bf16",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 attn decode segs swa bf16 tf_dsv41_attn_dec_segs_swa_bf16",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 attn decode segs swa prefetch bf16 tf_dsv41_attn_dec_segs_swa_pf_bf16",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 attn decode 2sg prefetch bf16 tf_dsv41_attn_dec_2sg_pf_bf16",
        threads: 64,
        tg_memory: 2576,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 attn decode segs 2sg prefetch bf16 tf_dsv41_attn_dec_segs_2sg_pf_bf16",
        threads: 64,
        tg_memory: 2576,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 attn prompt f32 tf_dsv41_attn_pre_f32",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 attn prompt bf16 tf_dsv41_attn_pre_bf16",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn the_deepseek_v4_1_attention_launches_fit_every_apple_family() {
    use crate::contract::registry;
    assert_eq!(registry::check_metal(RECORDS, true), 0);
}
