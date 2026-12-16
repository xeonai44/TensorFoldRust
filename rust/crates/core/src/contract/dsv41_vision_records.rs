//! DeepSeek V4.1's vision launches on Metal: each reserves its thread count, so none depends on M1/M2.
//!
//! Port of `zig/src/core/contract/dsv41_vision_records.zig` (15 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "dsv41 vision epilogue tf_dsv41_vis_epi",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 vision qkv rope tf_dsv41_vis_qkv",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 vision attention tf_dsv41_vis_attn",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 vision swiglu tf_dsv41_vis_swiglu",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 vision unshuffle tf_dsv41_vis_unshuffle",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 vision merge tf_dsv41_vis_merge",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn the_deepseek_v4_1_vision_launches_fit_every_apple_family() {
    use crate::contract::registry;
    assert_eq!(registry::check_metal(RECORDS, true), 0);
}
