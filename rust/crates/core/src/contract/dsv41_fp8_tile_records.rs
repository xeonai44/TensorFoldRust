//! DeepSeek V4.1 FP8 rows on the MMA tile: up to 16 simdgroups (512 threads,
//! reserved; M1 and M2 build 512).
//!
//! Port of `zig/src/core/contract/dsv41_fp8_tile_records.zig` (13 lines).
//! Upstream builds the eight launches in a comptime loop over the tile names;
//! the port writes the expanded table.

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "dsv41 fp8 tile tf_dsv41_fp8_tile_r8_c8_f32",
        threads: 512,
        tg_memory: 18432,
        reserved: 512,
        m1: 512,
        m2: 512,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 fp8 tile tf_dsv41_fp8_tile_r8_c8_bf16",
        threads: 512,
        tg_memory: 18432,
        reserved: 512,
        m1: 512,
        m2: 512,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 fp8 tile tf_dsv41_fp8_tile_r16_c8_f32",
        threads: 512,
        tg_memory: 18432,
        reserved: 512,
        m1: 512,
        m2: 512,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 fp8 tile tf_dsv41_fp8_tile_r16_c8_bf16",
        threads: 512,
        tg_memory: 18432,
        reserved: 512,
        m1: 512,
        m2: 512,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 fp8 tile tf_dsv41_fp8_tile_r8_c16_f32",
        threads: 512,
        tg_memory: 18432,
        reserved: 512,
        m1: 512,
        m2: 512,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 fp8 tile tf_dsv41_fp8_tile_r8_c16_bf16",
        threads: 512,
        tg_memory: 18432,
        reserved: 512,
        m1: 512,
        m2: 512,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 fp8 tile tf_dsv41_fp8_tile_r16_c16_f32",
        threads: 512,
        tg_memory: 18432,
        reserved: 512,
        m1: 512,
        m2: 512,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 fp8 tile tf_dsv41_fp8_tile_r16_c16_bf16",
        threads: 512,
        tg_memory: 18432,
        reserved: 512,
        m1: 512,
        m2: 512,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn the_deepseek_v4_1_fp8_tile_launches_fit_every_apple_family() {
    use crate::contract::registry;
    assert_eq!(registry::check_metal(RECORDS, true), 0);
}
