//! DeepSeek V4.1's fused decode launches (fused.metal) as launched: each
//! reserves its threads, so none needs a receipt.
//!
//! Port of `zig/src/core/contract/dsv41_fused_records.zig` (28 lines).
//! Upstream fills the table in a comptime block; the port writes the expanded
//! table (ten fixed launches, then the prenorm and normq pairs per length).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "dsv41 fused hc part tf_dsv41_f_hcmix_part",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 fused hc fin tf_dsv41_f_hcmix_fin",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 fused kv tf_dsv41_f_kv",
        threads: 256,
        tg_memory: 32,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 fused swiglu tf_dsv41_f_swiglu",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 fused joinpost tf_dsv41_f_joinpost",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 fused pre a v20 tf_dsv41_f_pre_a_v20",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 fused pre a v32 tf_dsv41_f_pre_a_v32",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 fused pre b tf_dsv41_f_pre_b",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 fused actq tf_dsv41_f_actq",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 fused kv segs tf_dsv41_f_kv_segs",
        threads: 256,
        tg_memory: 32,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 fused prenorm v1 tf_dsv41_f_prenorm_v1",
        threads: 256,
        tg_memory: 32,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 fused prenorm v2 tf_dsv41_f_prenorm_v2",
        threads: 256,
        tg_memory: 32,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 fused prenorm v5 tf_dsv41_f_prenorm_v5",
        threads: 256,
        tg_memory: 32,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 fused prenorm v8 tf_dsv41_f_prenorm_v8",
        threads: 256,
        tg_memory: 32,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 fused prenorm v20 tf_dsv41_f_prenorm_v20",
        threads: 256,
        tg_memory: 32,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 fused prenorm v32 tf_dsv41_f_prenorm_v32",
        threads: 256,
        tg_memory: 32,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 fused normq v1 tf_dsv41_f_normq_v1",
        threads: 256,
        tg_memory: 32,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 fused normq v2 tf_dsv41_f_normq_v2",
        threads: 256,
        tg_memory: 32,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 fused normq v5 tf_dsv41_f_normq_v5",
        threads: 256,
        tg_memory: 32,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 fused normq v8 tf_dsv41_f_normq_v8",
        threads: 256,
        tg_memory: 32,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 fused normq v20 tf_dsv41_f_normq_v20",
        threads: 256,
        tg_memory: 32,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 fused normq v32 tf_dsv41_f_normq_v32",
        threads: 256,
        tg_memory: 32,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn the_deepseek_v4_1_fused_launches_fit_every_apple_family() {
    use crate::contract::registry;
    assert_eq!(registry::check_metal(RECORDS, true), 0);
}
