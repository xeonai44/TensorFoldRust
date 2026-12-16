//! Hy4-flash's route launches on Metal (tests/contract/metal_hy4_route*.zig), M1 and M2 limits from --offline.
//!
//! Port of `zig/src/core/contract/hy4_route_records.zig` (20 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "hy4 moe_route tf_route_logits",
        threads: 256,
        tg_memory: 512,
        m1: 896,
        m2: 896,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 moe_route tf_route_select",
        threads: 512,
        tg_memory: 9408,
        m1: 576,
        m2: 576,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 route_rows tf_hy4_route_select_rows",
        threads: 32,
        tg_memory: 0,
        m1: 640,
        m2: 640,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 route_rows tf_hy4_route_select_rank",
        threads: 512,
        tg_memory: 2112,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 affine_experts tf_hy4_routed_sum",
        threads: 128,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 elementwise tf_add_bf16",
        threads: 256,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 moe_route half-sums tf_route_logits",
        threads: 256,
        tg_memory: 512,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 route_rows nan-picked tf_hy4_route_select_rows",
        threads: 32,
        tg_memory: 0,
        m1: 640,
        m2: 640,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 route_rows ties-high tf_hy4_route_select_rank",
        threads: 512,
        tg_memory: 2112,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 affine_experts half-sums tf_hy4_routed_sum",
        threads: 128,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn hy4_flash_s_route_launches_fit_every_apple_family() {
    use crate::contract::registry;
    assert_eq!(registry::check_metal(RECORDS, true), 0);
}
