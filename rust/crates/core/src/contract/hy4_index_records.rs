//! Hy4-flash's index launches on Metal with --offline's M1/M2 limits; a word before the function names a control.
//!
//! Port of `zig/src/core/contract/hy4_index_records.zig` (18 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "hy4 index_build tf_hy4_index_keys",
        threads: 128,
        tg_memory: 16,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 index_build unrounded tf_hy4_index_keys",
        threads: 128,
        tg_memory: 16,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 index_build tf_hy4_index_groups",
        threads: 128,
        tg_memory: 2064,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 index_build slot0-bias tf_hy4_index_groups",
        threads: 128,
        tg_memory: 2064,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 index_recall tf_hy4_group_scores",
        threads: 128,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 index_recall head15 tf_hy4_group_scores",
        threads: 128,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 index_recall tf_hy4_recall_groups",
        threads: 256,
        tg_memory: 3152,
        m1: 928,
        m2: 928,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 index_recall signed-zero tf_hy4_recall_groups",
        threads: 256,
        tg_memory: 3152,
        m1: 928,
        m2: 928,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "hy4 index_recall own-token tf_hy4_recall_groups",
        threads: 256,
        tg_memory: 3152,
        m1: 928,
        m2: 928,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn hy4_flash_s_index_launches_fit_every_apple_family() {
    use crate::contract::registry;
    assert_eq!(registry::check_metal(RECORDS, true), 0);
}
