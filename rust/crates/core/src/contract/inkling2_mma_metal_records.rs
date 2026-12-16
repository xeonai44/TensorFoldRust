//! Inkling 2 Mini's simdgroup-matrix launches: every thread count is reserved by its kernel, so no M1/M2 receipt.
//!
//! Port of `zig/src/core/contract/inkling2_mma_metal_records.zig` (23 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "metal inkling2 mma tf_ink2_mma_group",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal inkling2 mma tf_ink2_nvfp4_gu_mma",
        threads: 256,
        tg_memory: 24576,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal inkling2 mma tf_ink2_nvfp4_down_mma",
        threads: 256,
        tg_memory: 24576,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal inkling2 mma tf_ink2_mxfp8_gu_mma",
        threads: 256,
        tg_memory: 24576,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal inkling2 mma tf_ink2_mxfp8_down_mma",
        threads: 256,
        tg_memory: 24576,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal inkling2 mma tf_ink2_dense_mma",
        threads: 128,
        tg_memory: 4096,
        reserved: 128,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal inkling2 mma tf_inkling2_loop_gates_mma",
        threads: 256,
        tg_memory: 5696,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal inkling2 mma tf_ink2_group_wide",
        threads: 256,
        tg_memory: 8192,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn inkling2_simdgroup_matrix_launches_reserve_their_threads_and_carry_no_m1_m2_compile_receipts() {
    for record in RECORDS {
        assert_eq!(record.m1, 0);
        assert_eq!(record.m2, 0);
        assert_eq!(record.threads, record.reserved);
        assert!(record.name.starts_with("metal inkling2 mma "));
    }
}
