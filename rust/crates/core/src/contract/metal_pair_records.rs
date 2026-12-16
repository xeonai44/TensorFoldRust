//! The pair seam's four launches (core/pair_rows.metal) with the M1/M2 limits the offline compile measures.
//!
//! Port of `zig/src/core/contract/metal_pair_records.zig` (25 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "metal pair stage pair_stage",
        threads: 256,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal pair gather pair_gather",
        threads: 256,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal pair argmax pair_argmax",
        threads: 1024,
        tg_memory: 384,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal pair pick pair_pick",
        threads: 32,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn the_pair_seam_s_four_launches_are_in_the_live_and_offline_collector_and_fit_every_family() {
    use crate::contract::registry;
    for r in RECORDS {
        assert_eq!(registry::check_metal(std::slice::from_ref(r), true), 0);
    }
}
