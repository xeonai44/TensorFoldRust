//! Inkling 2 Mini M3 Metal launches; exact reserved threads avoid unmeasured M1/M2 receipts.
//!
//! Port of `zig/src/core/contract/inkling2_experts_metal_records.zig` (27 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "metal inkling2 experts tf_ink2_nvfp4_gu",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal inkling2 experts tf_ink2_nvfp4_down",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal inkling2 experts tf_ink2_mxfp8_gu",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal inkling2 experts tf_ink2_mxfp8_down",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal inkling2 experts tf_ink2_nvfp4_quantize",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal inkling2 experts tf_ink2_mxfp8_quantize",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal inkling2 experts tf_ink2_combine",
        threads: 128,
        tg_memory: 80,
        reserved: 128,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal inkling2 experts tf_ink2_expert_group",
        threads: 128,
        tg_memory: 2096,
        reserved: 128,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal inkling2 experts tf_ink2_nvfp4_gu_grouped",
        threads: 64,
        tg_memory: 5824,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal inkling2 experts tf_ink2_nvfp4_down_grouped",
        threads: 64,
        tg_memory: 6848,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal inkling2 experts tf_ink2_mxfp8_gu_grouped",
        threads: 64,
        tg_memory: 4928,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "metal inkling2 experts tf_ink2_mxfp8_down_grouped",
        threads: 64,
        tg_memory: 5440,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn inkling2_expert_launches_carry_no_fabricated_m1_m2_compile_receipts() {
    for record in RECORDS {
        assert_eq!(record.m1, 0);
        assert_eq!(record.m2, 0);
        assert_eq!(record.threads, record.reserved);
        assert!(record.name.starts_with("metal inkling2 experts "));
    }
}
