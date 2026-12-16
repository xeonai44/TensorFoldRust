//! DeepSeek V4.1's glue launches on Metal: each reserves its thread count, so none depends on the M1/M2 compile.
//!
//! Port of `zig/src/core/contract/dsv41_glue_records.zig` (18 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "dsv41 glue rms bf16w tf_dsv41_rms_bf16w",
        threads: 256,
        tg_memory: 32,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 glue rms f32w tf_dsv41_rms_f32w",
        threads: 256,
        tg_memory: 32,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 glue embed tf_dsv41_embed",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 glue join tf_dsv41_moe_join",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 glue mean tf_dsv41_hc_mean",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 glue rope tf_dsv41_rope",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 glue fp8 round trip tf_dsv41_fp8_rt",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 glue fp4 e8m0 round trip tf_dsv41_fp4_rt32",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 glue fp4 e4m3 round trip tf_dsv41_fp4_rt16",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn the_deepseek_v4_1_glue_launches_fit_every_apple_family() {
    use crate::contract::registry;
    assert_eq!(registry::check_metal(RECORDS, true), 0);
}
