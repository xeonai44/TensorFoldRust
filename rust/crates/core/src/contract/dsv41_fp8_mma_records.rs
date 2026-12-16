//! DeepSeek V4.1 FP8 prompt MMA: four 32-lane simdgroups a launch, two buffers of two 32x36 fp32 weight blocks.
//!
//! Port of `zig/src/core/contract/dsv41_fp8_mma_records.zig` (11 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "dsv41 fp8 mma tf_dsv41_fp8_mma_f32",
        threads: 128,
        tg_memory: 18432,
        reserved: 128,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 fp8 mma tf_dsv41_fp8_mma_bf16",
        threads: 128,
        tg_memory: 18432,
        reserved: 128,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn the_deepseek_v4_1_fp8_mma_launches_fit_every_apple_family() {
    use crate::contract::registry;
    assert_eq!(registry::check_metal(RECORDS, true), 0);
}
