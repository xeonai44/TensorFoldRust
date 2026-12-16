//! DeepSeek V4.1's EXL3 routed experts: one 32-lane simdgroup a group, which each source reserves.
//!
//! Port of `zig/src/core/contract/dsv41_x3_records.zig` (13 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "dsv41 x3 up tf_dsv41_x3_up",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 x3 down tf_dsv41_x3_down",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 x3 act tf_dsv41_x3_act",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn the_deepseek_v4_1_exl3_expert_launches_fit_every_apple_family() {
    use crate::contract::registry;
    assert_eq!(registry::check_metal(RECORDS, true), 0);
}
