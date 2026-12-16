//! LFM2-MoE's shared-round and greedy-pick launches (lfm2.metal, lfm2_segments.metal), as the encoders launch them.
//!
//! Port of `zig/src/core/contract/lfm2_records.zig` (18 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "lfm2 masked prompt lfm2_attn_masked",
        threads: 128,
        tg_memory: 18432,
        reserved: 128,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "lfm2 masked prompt lfm2_prompt_scan",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "lfm2 masked prompt lfm2_prompt_pick",
        threads: 1,
        tg_memory: 0,
        reserved: 1,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal lfm2 argmax lfm2_argmax",
        threads: 1024,
        tg_memory: 384,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal lfm2 stream conv lfm2_conv_segs",
        threads: 256,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal lfm2 stream attention qk lfm2_qk_segs",
        threads: 32,
        tg_memory: 0,
        m1: 832,
        m2: 832,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal lfm2 stream attention lfm2_attn_segs",
        threads: 128,
        tg_memory: 18688,
        reserved: 128,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal lfm2 stream attention merge lfm2_attn_merge_segs",
        threads: 32,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal lfm2 tap lfm2_tap",
        threads: 256,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn the_lfm2_launches_fit_every_apple_family() {
    use crate::contract::registry;
    assert_eq!(registry::check_metal(RECORDS, true), 0);
}
