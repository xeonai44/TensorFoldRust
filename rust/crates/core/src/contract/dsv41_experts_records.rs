//! DeepSeek V4.1's routed-expert Metal launches (experts_kimi's plan and combine, the V4.1 act_quant, up and down).
//!
//! Port of `zig/src/core/contract/dsv41_experts_records.zig` (20 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "dsv41 experts plan tf_dsv41_route_plan",
        threads: 1024,
        tg_memory: 12544,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 experts up r1 tf_dsv41_xp_up_r1",
        threads: 256,
        tg_memory: 5888,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 experts up r2 tf_dsv41_xp_up_r2",
        threads: 256,
        tg_memory: 11776,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 experts up r4 tf_dsv41_xp_up_r4",
        threads: 256,
        tg_memory: 23552,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 experts quant tf_dsv41_xp_quant",
        threads: 32,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 experts up coded one tf_dsv41_xp_upc_one",
        threads: 256,
        tg_memory: 13568,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 experts up coded rows tf_dsv41_xp_upc_rows",
        threads: 256,
        tg_memory: 1024,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 experts down one tf_dsv41_xp_down_one",
        threads: 256,
        tg_memory: 7680,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 experts down rows tf_dsv41_xp_down_rows",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 experts combine tf_dsv41_xp_combine",
        threads: 256,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 experts combine f32 tf_dsv41_xp_combine_f32",
        threads: 256,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn the_deepseek_v4_1_routed_expert_launches_fit_every_apple_family() {
    use crate::contract::registry;
    assert_eq!(registry::check_metal(RECORDS, true), 0);
}
