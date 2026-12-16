//! DeepSeek V4.1 Engram launches: every one is a 32-lane simdgroup (or 32 threads), which the source reserves.
//!
//! Port of `zig/src/core/contract/dsv41_engram_records.zig` (13 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "dsv41 engram embed tf_dsv41_engram_embed",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 engram aq tf_dsv41_engram_aq",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 engram gate tf_dsv41_engram_gate",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 engram add tf_dsv41_engram_add",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn the_deepseek_v4_1_engram_launches_fit_every_apple_family() {
    use crate::contract::registry;
    assert_eq!(registry::check_metal(RECORDS, true), 0);
}
