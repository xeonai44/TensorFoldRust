//! DeepSeek V4.1 FP8 dense rows: every launch is one 32-lane simdgroup,
//! which the source reserves.
//!
//! Port of `zig/src/core/contract/dsv41_fp8_records.zig` (18 lines). Upstream
//! fills the table in a comptime loop over the row tiers; the port writes the
//! expanded table (both parts for every tier, then the two finishes).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "dsv41 fp8 rows part a tf_dsv41_fp8_a_r1",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 fp8 rows part a tf_dsv41_fp8_a_r2",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 fp8 rows part a tf_dsv41_fp8_a_r4",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 fp8 rows part a tf_dsv41_fp8_a_r8",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 fp8 rows part a tf_dsv41_fp8_a_r16",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 fp8 rows part b tf_dsv41_fp8_b_r1",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 fp8 rows part b tf_dsv41_fp8_b_r2",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 fp8 rows part b tf_dsv41_fp8_b_r4",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 fp8 rows part b tf_dsv41_fp8_b_r8",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 fp8 rows part b tf_dsv41_fp8_b_r16",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 fp8 rows finish tf_dsv41_fp8_finish_f32",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 fp8 rows finish tf_dsv41_fp8_finish_bf16",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn the_deepseek_v4_1_fp8_launches_fit_every_apple_family() {
    use crate::contract::registry;
    assert_eq!(registry::check_metal(RECORDS, true), 0);
}
