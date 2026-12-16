//! Inkling 2 Mini register-tiled and fused-visit bf16 projection launches reserve their own threads.
//!
//! Port of `zig/src/core/contract/inkling2_dense_metal_records.zig` (22 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "metal inkling2 dense tf_ink2_dense_tiled",
        threads: 256,
        tg_memory: 8192,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal inkling2 dense tf_ink2_visit_matvec_1",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal inkling2 dense tf_ink2_visit_matvec_2",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal inkling2 dense tf_ink2_visit_matvec_4",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal inkling2 dense tf_ink2_visit_matvec_8",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal inkling2 dense tf_ink2_visit_matvec_16",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal inkling2 dense tf_ink2_visit_matvec_32",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn inkling2_dense_launches_reserve_their_threads_and_carry_no_m1_m2_compile_receipt() {
    for record in RECORDS {
        assert_eq!(record.m1, 0);
        assert_eq!(record.m2, 0);
        assert_eq!(record.threads, record.reserved);
        assert!(record.name.starts_with("metal inkling2 dense "));
    }
}
