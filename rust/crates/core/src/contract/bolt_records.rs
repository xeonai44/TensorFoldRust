//! Nemotron 3.5 Bolt's MLX-exact ops as nemotron/bolt.zig launches them, for gate 5.
//!
//! Port of `zig/src/core/contract/bolt_records.zig` (30 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "bolt gemv tf_gemv_bf16_bm4_tm4",
        threads: 128,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "bolt gemv tf_gemv_bf16_bm8_tm4",
        threads: 256,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "bolt route tf_route_topk",
        threads: 496,
        tg_memory: 8448,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "bolt combine tf_moe_combine_rows_lanes8",
        threads: 256,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "bolt group norm tf_nemotron_group_norm_xs_bolt_16",
        threads: 256,
        tg_memory: 2080,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "bolt group norm tf_nemotron_group_norm_xs_bolt_32",
        threads: 256,
        tg_memory: 2080,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "bolt group norm tf_nemotron_group_norm_xs_bolt_48",
        threads: 256,
        tg_memory: 2080,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "bolt group norm tf_nemotron_group_norm_xs_bolt_64",
        threads: 256,
        tg_memory: 2080,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "bolt group norm tf_nemotron_group_norm_xs_bolt_80",
        threads: 256,
        tg_memory: 2080,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "bolt group norm tf_nemotron_group_norm_xs_bolt_96",
        threads: 256,
        tg_memory: 2080,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "bolt group norm tf_nemotron_group_norm_xs_bolt_112",
        threads: 256,
        tg_memory: 2080,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "bolt group norm tf_nemotron_group_norm_xs_bolt_128",
        threads: 256,
        tg_memory: 2080,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "bolt add norm tf_nemotron_add_norm_xs_bolt",
        threads: 512,
        tg_memory: 8256,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "bolt add norm tf_nemotron_add_norm_moe_xs_bolt",
        threads: 512,
        tg_memory: 8256,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "bolt mamba conv tf_tree_conv_bolt",
        threads: 256,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "bolt mamba scan tf_tree_scan_bolt",
        threads: 256,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn bolt_s_op_launches_fit_every_apple_family() {
    use crate::contract::registry;
    assert_eq!(registry::check_metal(RECORDS, true), 0);
}
