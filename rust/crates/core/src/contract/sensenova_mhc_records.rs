//! SenseNova-Loop two-stream mHC Metal launches: 256 threads reserved, under
//! 17 KiB threadgroup memory.
//!
//! Port of `zig/src/core/contract/sensenova_mhc_records.zig` (24 lines).

use crate::contract::limits::MetalLaunch;

pub const PRE_NORM_TG_MEMORY: u32 = 16704;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "sensenova mhc enter sn_mhc_enter",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova mhc pre_norm sn_mhc_pre_norm",
        threads: 256,
        tg_memory: PRE_NORM_TG_MEMORY,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova mhc post_merge sn_mhc_post_merge",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova mhc post_and_pre_norm sn_mhc_post_and_pre_norm",
        threads: 256,
        tg_memory: PRE_NORM_TG_MEMORY,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn sensenova_mhc_launches_fit_every_apple_gpu_family() {
    use crate::contract::limits;
    let mut out = String::new();
    let mut problems = 0;
    for l in RECORDS {
        for f in &limits::APPLE {
            problems += limits::metal(l, f, &mut out);
        }
    }
    assert_eq!(problems, 0, "{out}");
}
