//! simd_qmm's half-operand tiles (tf_sq_mmh) and their prepass (tf_sq_prep_h): M1, M2 take 8 rows at 512.
//!
//! Port of `zig/src/core/contract/simd_half_records.zig` (20 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "simd_qmm tf_sq_mmh_8_4_1",
        threads: 256,
        tg_memory: 8192,
        m1: 512,
        m2: 512,
        adapts: true,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "simd_qmm tf_sq_mmh_8_4_2",
        threads: 256,
        tg_memory: 16384,
        m1: 576,
        m2: 576,
        adapts: true,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "simd_qmm tf_sq_prep_h",
        threads: 32,
        tg_memory: 0,
        m1: 640,
        m2: 640,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn the_half_operand_tiles_and_their_prepass_are_in_the_live_and_offline_collector_and_fit_m1_and_m2()
 {
    use crate::contract::registry;
    for r in RECORDS {
        assert_eq!(registry::check_metal(std::slice::from_ref(r), true), 0);
    }
}
