//! Hy4-flash's attend launches on Metal (tests/contract/metal_hy4_attend.zig), M1 and M2 limits from --offline.
//!
//! Port of `zig/src/core/contract/hy4_attend_records.zig` (19 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "hy4 mla_attention tf_hy4_attend_chunks",
        threads: 128,
        tg_memory: 0,
        m1: 640,
        m2: 640,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 mla_attention tf_hy4_attend_merge",
        threads: 128,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 mla_attention tf_hy4_attend_scores",
        threads: 128,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 mla_attention tf_hy4_attend_scored",
        threads: 128,
        tg_memory: 16384,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 mla_attention control drop-last tf_hy4_attend_chunks",
        threads: 128,
        tg_memory: 0,
        m1: 640,
        m2: 640,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 mla_attention control no-sink tf_hy4_attend_merge",
        threads: 128,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 mla_attention control half-sums tf_hy4_attend_chunks",
        threads: 128,
        tg_memory: 0,
        m1: 768,
        m2: 768,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 mla_attention control skip-nan tf_hy4_attend_merge",
        threads: 128,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 mla_attention control shuffle tf_hy4_attend_scored",
        threads: 128,
        tg_memory: 16384,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn hy4_flash_s_attend_launches_fit_every_apple_family() {
    use crate::contract::registry;
    assert_eq!(registry::check_metal(RECORDS, true), 0);
}
