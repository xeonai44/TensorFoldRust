//! The core Metal blocks' launches (block_rows, moe_sigmoid, row_glue, nvfp4_round): threads, threadgroup bytes.
//!
//! Port of `zig/src/core/contract/core_blocks_records.zig` (21 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "core rows tf_block_rows",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        m1: 128,
        m2: 128,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "core rows tf_block_glu",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        m1: 128,
        m2: 128,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "core rows tf_block_down",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        m1: 128,
        m2: 128,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "core glue tf_glue_embed",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "core glue tf_glue_rms",
        threads: 256,
        tg_memory: 32,
        reserved: 256,
        m1: 256,
        m2: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "core glue tf_glue_add_rms",
        threads: 256,
        tg_memory: 32,
        reserved: 256,
        m1: 256,
        m2: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "core glue tf_glue_qk",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "core glue tf_moe_select",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "core glue tf_moe_plan",
        threads: 1,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "core glue tf_moe_combine",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "core fp4 tf_nvfp4_round",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn the_core_metal_blocks_launches_fit_every_apple_family() {
    use crate::contract::registry;
    assert_eq!(registry::check_metal(RECORDS, true), 0);
}
