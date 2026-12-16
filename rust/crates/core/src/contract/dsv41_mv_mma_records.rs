//! DeepSeek V4.1 prompt matvecs on simdgroup MMA: four 32-lane simdgroups per launch, 16 KiB shared bf16 tiles.
//!
//! Port of `zig/src/core/contract/dsv41_mv_mma_records.zig` (12 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "dsv41 mv mma tf_dsv41_mv_mma_f32",
        threads: 128,
        tg_memory: 16384,
        reserved: 128,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 mv mma tf_dsv41_mv_mma_bf16",
        threads: 128,
        tg_memory: 16384,
        reserved: 128,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn the_deepseek_v4_1_prompt_mma_matvec_launches_fit_every_apple_family() {
    use crate::contract::registry;
    assert_eq!(registry::check_metal(RECORDS, true), 0);
}
