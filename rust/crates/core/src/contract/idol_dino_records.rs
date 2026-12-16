//! Idol's DINOv3 encoder launches (idol_dino.metal after gemm_nax.metal), each source-reserved.
//!
//! Port of `zig/src/core/contract/idol_dino_records.zig` (18 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "idol dino dn_linear_0",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "idol dino dn_linear_1",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "idol dino dn_norm",
        threads: 256,
        tg_memory: 144,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "idol dino dn_final",
        threads: 256,
        tg_memory: 5264,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "idol dino dn_heads",
        threads: 128,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "idol dino dn_scale_add",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "idol dino dn_swiglu",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "idol dino dn_attention",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn the_idol_dinov3_launches_fit_every_apple_family_one_record_a_pipeline() {
    use crate::contract::registry;
    assert_eq!(registry::check_metal(RECORDS, true), 0);
}
