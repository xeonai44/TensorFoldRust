//! DeepSeek V4.1's 2-16 row EXL3 projection and its gate/up SwiGLU: one
//! 32-lane simdgroup a group, source-reserved.
//!
//! Port of `zig/src/core/contract/dsv41_exl3_rows_records.zig` (16 lines).
//! Upstream builds each launch through `one(name)`; the port writes them out.

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "dsv41 exl3 rows tf_exl3_matmul_rows1x2",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 exl3 rows tf_exl3_matmul_rows1x4",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 exl3 rows tf_exl3_matmul_rows1x8",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 exl3 rows tf_exl3_matmul_rows2x8",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 exl3 rows tf_exl3_swiglu",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn the_deepseek_v4_1_2_16_row_exl3_launches_fit_every_apple_family() {
    use crate::contract::registry;
    assert_eq!(registry::check_metal(RECORDS, true), 0);
}
