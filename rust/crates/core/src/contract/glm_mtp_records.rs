//! GLM-5.3-Flash MTP prep and 4-bit/64 greedy head+top1 kernels on Metal.
//!
//! Port of `zig/src/core/contract/glm_mtp_records.zig` (14 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "glm mtp glm_mtp_prep_4b",
        threads: 1024,
        tg_memory: 512,
        reserved: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm mtp glm_mtp_prep_8b",
        threads: 1024,
        tg_memory: 512,
        reserved: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm mtp glm_head_top1_4b_one",
        threads: 128,
        tg_memory: 64,
        reserved: 128,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm mtp glm_reduce_top1",
        threads: 1024,
        tg_memory: 256,
        reserved: 1024,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn the_glm_mtp_launches_fit_every_apple_family() {
    use crate::contract::registry;
    assert_eq!(registry::check_metal(RECORDS, true), 0);
}
