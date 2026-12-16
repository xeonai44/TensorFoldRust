//! DeepSeek V4.1's routed-expert prompt launches: simdgroup MMA and M5 tensor units, every thread count reserved.
//!
//! Port of `zig/src/core/contract/dsv41_xmma_records.zig` (17 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "dsv41 xmma tiles tf_dsv41_xm_tiles",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 xmma quant tf_dsv41_xm_quant",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 xmma up tf_dsv41_xm_up",
        threads: 64,
        tg_memory: 4096,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 xmma down tf_dsv41_xm_down",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 xmma units quant tf_dsv41_xu_quant",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 xmma units up tf_dsv41_xu_up",
        threads: 512,
        tg_memory: 16384,
        reserved: 512,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 xmma units dprep tf_dsv41_xu_dprep",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 xmma units down tf_dsv41_xu_down",
        threads: 512,
        tg_memory: 16384,
        reserved: 512,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn the_deepseek_v4_1_expert_mma_launches_fit_every_apple_family() {
    use crate::contract::registry;
    assert_eq!(registry::check_metal(RECORDS, true), 0);
}
