//! simd_qmm's chunk-pair tiles (tf_sq_mmp, tf_sq_mmx, tf_sq_mmxh, prepass): M1/M2 keep tf_sq_mma below 256 threads.
//!
//! Port of `zig/src/core/contract/simd_pairs_records.zig` (21 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "simd_qmm tf_sq_mmp_16_4_2_2",
        threads: 256,
        tg_memory: 16384,
        m1: 224,
        m2: 224,
        adapts: true,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "simd_qmm tf_sq_mmx_16_4_2_2",
        threads: 256,
        tg_memory: 16384,
        m1: 224,
        m2: 224,
        adapts: true,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "simd_qmm tf_sq_mmxh_16_4_2_2",
        threads: 256,
        tg_memory: 16384,
        m1: 224,
        m2: 224,
        adapts: true,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "simd_qmm tf_sq_prep_s",
        threads: 32,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn the_chunk_pair_tiles_are_in_the_live_and_offline_collector_and_fit_m1_and_m2() {
    use crate::contract::registry;
    for r in RECORDS {
        assert_eq!(registry::check_metal(std::slice::from_ref(r), true), 0);
    }
}
