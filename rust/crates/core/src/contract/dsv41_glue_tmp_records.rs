//! DeepSeek V4.1's phase-1 glue (glue_tmp.metal) as launched: each reserves its threads, so none needs a receipt.
//!
//! Port of `zig/src/core/contract/dsv41_glue_tmp_records.zig` (23 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "dsv41 glue_tmp rmsnorm tf_dsv41_g_rmsnorm",
        threads: 256,
        tg_memory: 32,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 glue_tmp rope tf_dsv41_g_rope",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 glue_tmp fp4pack tf_dsv41_g_fp4pack",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 glue_tmp fp4rt tf_dsv41_g_fp4rt",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 glue_tmp pool2 tf_dsv41_g_pool2",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 glue_tmp mv f32 tf_dsv41_g_mv_f32",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 glue_tmp mv bf16 tf_dsv41_g_mv_bf16",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 glue_tmp cand tf_dsv41_g_cand",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 glue_tmp hcmix tf_dsv41_g_hcmix",
        threads: 256,
        tg_memory: 128,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 glue_tmp hcpre tf_dsv41_g_hcpre",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 glue_tmp hcpost tf_dsv41_g_hcpost",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 glue_tmp scatter tf_dsv41_g_scatter",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 glue_tmp embed tf_dsv41_g_embed",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 glue_tmp hcmean tf_dsv41_g_hcmean",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn the_deepseek_v4_1_phase_1_glue_launches_fit_every_apple_family() {
    use crate::contract::registry;
    assert_eq!(registry::check_metal(RECORDS, true), 0);
}
