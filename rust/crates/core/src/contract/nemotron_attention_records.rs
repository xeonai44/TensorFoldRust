//! Main's Nemotron attention launches and their K/V glue as layers.zig,
//! tree.zig and prefill launch them.
//!
//! Port of `zig/src/core/contract/nemotron_attention_records.zig` (31 lines).
//! Upstream builds the sixteen decode partials and the four prompt
//! alignments in comptime loops; the port writes the expanded table.

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "nemotron attention partial custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_1_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float",
        threads: 32,
        tg_memory: 2048,
        offline: false,
        unbuildable: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron attention partial custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_2_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float",
        threads: 64,
        tg_memory: 4096,
        offline: false,
        unbuildable: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron attention partial custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_3_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float",
        threads: 96,
        tg_memory: 6144,
        offline: false,
        unbuildable: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron attention partial custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_4_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float",
        threads: 128,
        tg_memory: 8192,
        offline: false,
        unbuildable: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron attention partial custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_5_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float",
        threads: 160,
        tg_memory: 10240,
        offline: false,
        unbuildable: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron attention partial custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_6_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float",
        threads: 192,
        tg_memory: 12288,
        offline: false,
        unbuildable: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron attention partial custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_7_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float",
        threads: 224,
        tg_memory: 14336,
        offline: false,
        unbuildable: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron attention partial custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_8_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float",
        threads: 256,
        tg_memory: 16384,
        offline: false,
        unbuildable: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron attention partial custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_9_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float",
        threads: 288,
        tg_memory: 18432,
        offline: false,
        unbuildable: true,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron attention partial custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_10_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float",
        threads: 320,
        tg_memory: 20480,
        offline: false,
        unbuildable: true,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron attention partial custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_11_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float",
        threads: 352,
        tg_memory: 22528,
        offline: false,
        unbuildable: true,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron attention partial custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_12_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float",
        threads: 384,
        tg_memory: 24576,
        offline: false,
        unbuildable: true,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron attention partial custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_13_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float",
        threads: 416,
        tg_memory: 26624,
        offline: false,
        unbuildable: true,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron attention partial custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_14_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float",
        threads: 448,
        tg_memory: 28672,
        offline: false,
        unbuildable: true,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron attention partial custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_15_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float",
        threads: 480,
        tg_memory: 30720,
        offline: false,
        unbuildable: true,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron attention partial custom_kernel_lane_attention_partial_direct_128_6cccc478a7f93fb5__16_128_16_512_64_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_tc_float_float_float",
        threads: 512,
        tg_memory: 32768,
        offline: false,
        unbuildable: true,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron attention merge custom_kernel_lane_attention_merge_da4fb5aad03402b1__16_128_float_float_float_int32_tc_bfloat16_t",
        threads: 32,
        tg_memory: 0,
        m1: 928,
        m2: 928,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron attention tree tf_tree_tail",
        threads: 32,
        tg_memory: 18432,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron attention tree tf_tree_merge",
        threads: 32,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron attention tree tf_kv_compact",
        threads: 128,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron attention glue tf_kv_write",
        threads: 128,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron attention prompt custom_kernel_tf_kv_put_bfloat16_t_bfloat16_t_int32_t_bfloat16_t",
        threads: 256,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron attention prompt custom_kernel_tf_attention_nax_bf16_n_n_t_bfloat16_t_bfloat16_t_bfloat16_t_int32_t_float_bfloat16_t",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron attention prompt custom_kernel_tf_attention_nax_bf16_n_t_t_bfloat16_t_bfloat16_t_bfloat16_t_int32_t_float_bfloat16_t",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron attention prompt custom_kernel_tf_attention_nax_bf16_t_n_t_bfloat16_t_bfloat16_t_bfloat16_t_int32_t_float_bfloat16_t",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron attention prompt custom_kernel_tf_attention_nax_bf16_t_t_t_bfloat16_t_bfloat16_t_bfloat16_t_int32_t_float_bfloat16_t",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn mains_nemotron_attention_launches_fit_every_apple_family() {
    use crate::contract::registry;
    assert_eq!(registry::check_metal(RECORDS, true), 0);
}
