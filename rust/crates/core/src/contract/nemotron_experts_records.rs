//! Nemotron's routed-expert Metal launches: 32 threads a simdgroup, no threadgroup memory, M1/M2 limits compiled.
//!
//! Port of `zig/src/core/contract/nemotron_experts_records.zig` (29 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "nemotron experts up w3 tf_xup_w3",
        threads: 128,
        tg_memory: 0,
        m1: 576,
        m2: 576,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron experts up rows2 tf_xup_rows2",
        threads: 64,
        tg_memory: 0,
        m1: 448,
        m2: 448,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron experts up rows4 tf_xup_rows4",
        threads: 64,
        tg_memory: 0,
        m1: 512,
        m2: 512,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron experts up rows2r8 tf_xup_rows2r8",
        threads: 64,
        tg_memory: 0,
        m1: 448,
        m2: 448,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron experts down w3 tf_xdown_w3",
        threads: 128,
        tg_memory: 0,
        m1: 576,
        m2: 576,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron experts down rows2 tf_xdown_rows2",
        threads: 64,
        tg_memory: 0,
        m1: 448,
        m2: 448,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron experts down rows4 tf_xdown_rows4",
        threads: 64,
        tg_memory: 0,
        m1: 512,
        m2: 512,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron experts down rows2r8 tf_xdown_rows2r8",
        threads: 64,
        tg_memory: 0,
        m1: 448,
        m2: 448,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron geometry up 2x2 tf_xup_2_2",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        m1: 64,
        m2: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron geometry up 8x2 tf_xup_8_2",
        threads: 64,
        tg_memory: 0,
        m1: 640,
        m2: 640,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron geometry up 4x4 tf_xup_4_4",
        threads: 128,
        tg_memory: 0,
        m1: 768,
        m2: 768,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron geometry up 8x4 tf_xup_8_4",
        threads: 128,
        tg_memory: 0,
        m1: 640,
        m2: 640,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron geometry up 4x1 tf_xup_4_1",
        threads: 32,
        tg_memory: 0,
        m1: 768,
        m2: 768,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron geometry up 2x4 tf_xup_2_4",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        m1: 128,
        m2: 128,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron geometry down 2x2 tf_xdown_2_2",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        m1: 64,
        m2: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron geometry down 8x2 tf_xdown_8_2",
        threads: 64,
        tg_memory: 0,
        m1: 640,
        m2: 640,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron geometry down 4x4 tf_xdown_4_4",
        threads: 128,
        tg_memory: 0,
        m1: 768,
        m2: 768,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron geometry down 8x4 tf_xdown_8_4",
        threads: 128,
        tg_memory: 0,
        m1: 640,
        m2: 640,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron geometry down 4x1 tf_xdown_4_1",
        threads: 32,
        tg_memory: 0,
        m1: 768,
        m2: 768,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron geometry down 2x4 tf_xdown_2_4",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        m1: 128,
        m2: 128,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn the_nemotron_routed_expert_launches_fit_every_apple_family() {
    use crate::contract::registry;
    assert_eq!(registry::check_metal(RECORDS, true), 0);
}
