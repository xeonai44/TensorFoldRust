//! Ornith-1.5-122B's routed block: the experts' decode rows (qwen27/moe_rows.metal) and qwen27/moe.metal's kernels.
//!
//! Port of `zig/src/core/contract/qwen27_moe_records.zig` (16 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "qwen27 moe rows q4 q27_rows_extra_q4",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen27 moe rows q8 q27_rows_extra_q8",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen27 moe route q27_route",
        threads: 256,
        tg_memory: 512,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen27 moe sort q27_route_sort",
        threads: 256,
        tg_memory: 1024,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen27 moe gather q27_route_gather",
        threads: 256,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen27 moe SwiGLU q27_expert_glu",
        threads: 256,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen27 moe combine q27_expert_combine",
        threads: 256,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn the_routed_block_s_launches_fit_every_apple_family() {
    use crate::contract::registry;
    assert_eq!(registry::check_metal(RECORDS, true), 0);
}
