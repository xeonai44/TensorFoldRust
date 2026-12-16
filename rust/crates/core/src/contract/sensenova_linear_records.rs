//! SenseNova-Loop BF16 and AWQ W4A16 g128 Metal kernel launch declarations
//! for Gate 5.
//!
//! Port of `zig/src/core/contract/sensenova_linear_records.zig` (135 lines).
//! Upstream builds the three tables in comptime blocks over the row tiers and
//! sk values; the port expands them by hand and keeps the tables const.

use crate::contract::limits::MetalLaunch;

pub const BF16_RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "sensenova linear sn_bf16_mv_r1_sk1",
        threads: 256,
        tg_memory: 16,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova linear sn_bf16_mv_r1_sk2",
        threads: 256,
        tg_memory: 32,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova linear sn_bf16_mv_r1_sk4",
        threads: 256,
        tg_memory: 32,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova linear sn_bf16_mv_r1_sk8",
        threads: 256,
        tg_memory: 32,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova linear sn_bf16_mv_r2_sk1",
        threads: 256,
        tg_memory: 16,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova linear sn_bf16_mv_r2_sk2",
        threads: 256,
        tg_memory: 128,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova linear sn_bf16_mv_r2_sk4",
        threads: 256,
        tg_memory: 128,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova linear sn_bf16_mv_r2_sk8",
        threads: 256,
        tg_memory: 128,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova linear sn_bf16_mv_r4_sk1",
        threads: 256,
        tg_memory: 16,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova linear sn_bf16_mv_r4_sk2",
        threads: 256,
        tg_memory: 256,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova linear sn_bf16_mv_r4_sk4",
        threads: 256,
        tg_memory: 256,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova linear sn_bf16_mv_r4_sk8",
        threads: 256,
        tg_memory: 256,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova linear sn_bf16_mv_r8_sk1",
        threads: 256,
        tg_memory: 16,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova linear sn_bf16_mv_r8_sk2",
        threads: 256,
        tg_memory: 256,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova linear sn_bf16_mv_r8_sk4",
        threads: 256,
        tg_memory: 256,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova linear sn_bf16_mv_r8_sk8",
        threads: 256,
        tg_memory: 256,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova linear sn_bf16_mv_r16_sk1",
        threads: 256,
        tg_memory: 16,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova linear sn_bf16_mv_r16_sk2",
        threads: 256,
        tg_memory: 512,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova linear sn_bf16_mv_r16_sk4",
        threads: 256,
        tg_memory: 512,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova linear sn_bf16_mv_r16_sk8",
        threads: 256,
        tg_memory: 512,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova linear sn_bf16_mv_r32_sk1",
        threads: 256,
        tg_memory: 16,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova linear sn_bf16_mv_r32_sk2",
        threads: 256,
        tg_memory: 1024,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova linear sn_bf16_mv_r32_sk4",
        threads: 256,
        tg_memory: 1024,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova linear sn_bf16_mv_r32_sk8",
        threads: 256,
        tg_memory: 1024,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova linear sn_bf16_gemm_00",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova linear sn_bf16_gemm_splitk_00",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova linear sn_bf16_gemm_01",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova linear sn_bf16_gemm_splitk_01",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova linear sn_bf16_gemm_10",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova linear sn_bf16_gemm_splitk_10",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova linear sn_bf16_gemm_11",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova linear sn_bf16_gemm_splitk_11",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova linear sn_bf16_gemm_splitk_sum",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
];

pub const AWQ_M5_RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "sensenova awq-m5 sn_awq_lane_sk1_p0_r0",
        threads: 32,
        tg_memory: 16,
        reserved: 32,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq-m5 sn_awq_lane_sk1_p0_r1",
        threads: 32,
        tg_memory: 16,
        reserved: 32,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq-m5 sn_awq_lane_sk1_p1_r0",
        threads: 32,
        tg_memory: 16,
        reserved: 32,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq-m5 sn_awq_lane_sk1_p1_r1",
        threads: 32,
        tg_memory: 16,
        reserved: 32,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq-m5 sn_awq_lane_sk2_p0_r0",
        threads: 64,
        tg_memory: 2048,
        reserved: 64,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq-m5 sn_awq_lane_sk2_p0_r1",
        threads: 64,
        tg_memory: 2048,
        reserved: 64,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq-m5 sn_awq_lane_sk2_p1_r0",
        threads: 64,
        tg_memory: 2048,
        reserved: 64,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq-m5 sn_awq_lane_sk2_p1_r1",
        threads: 64,
        tg_memory: 2048,
        reserved: 64,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq-m5 sn_awq_lane_sk4_p0_r0",
        threads: 128,
        tg_memory: 6144,
        reserved: 128,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq-m5 sn_awq_lane_sk4_p0_r1",
        threads: 128,
        tg_memory: 6144,
        reserved: 128,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq-m5 sn_awq_lane_sk4_p1_r0",
        threads: 128,
        tg_memory: 6144,
        reserved: 128,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq-m5 sn_awq_lane_sk4_p1_r1",
        threads: 128,
        tg_memory: 6144,
        reserved: 128,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq-m5 sn_awq_lane_sk8_p0_r0",
        threads: 256,
        tg_memory: 14336,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq-m5 sn_awq_lane_sk8_p0_r1",
        threads: 256,
        tg_memory: 14336,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq-m5 sn_awq_lane_sk8_p1_r0",
        threads: 256,
        tg_memory: 14336,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq-m5 sn_awq_lane_sk8_p1_r1",
        threads: 256,
        tg_memory: 14336,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq-m5 sn_awq_m5_mv_r1_sk1",
        threads: 32,
        tg_memory: 16,
        reserved: 32,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq-m5 sn_awq_m5_mv_r1_sk2",
        threads: 64,
        tg_memory: 32,
        reserved: 64,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq-m5 sn_awq_m5_mv_r1_sk4",
        threads: 128,
        tg_memory: 96,
        reserved: 128,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq-m5 sn_awq_m5_mv_r1_sk8",
        threads: 256,
        tg_memory: 224,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq-m5 sn_awq_m5_mv_r2_sk1",
        threads: 32,
        tg_memory: 16,
        reserved: 32,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq-m5 sn_awq_m5_mv_r2_sk2",
        threads: 64,
        tg_memory: 64,
        reserved: 64,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq-m5 sn_awq_m5_mv_r2_sk4",
        threads: 128,
        tg_memory: 192,
        reserved: 128,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq-m5 sn_awq_m5_mv_r2_sk8",
        threads: 256,
        tg_memory: 448,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq-m5 sn_awq_m5_mv_r4_sk1",
        threads: 32,
        tg_memory: 16,
        reserved: 32,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq-m5 sn_awq_m5_mv_r4_sk2",
        threads: 64,
        tg_memory: 128,
        reserved: 64,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq-m5 sn_awq_m5_mv_r4_sk4",
        threads: 128,
        tg_memory: 384,
        reserved: 128,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq-m5 sn_awq_m5_mv_r4_sk8",
        threads: 256,
        tg_memory: 896,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq-m5 sn_awq_m5_mv_r8_sk1",
        threads: 32,
        tg_memory: 16,
        reserved: 32,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq-m5 sn_awq_m5_mv_r8_sk2",
        threads: 64,
        tg_memory: 256,
        reserved: 64,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq-m5 sn_awq_m5_mv_r8_sk4",
        threads: 128,
        tg_memory: 768,
        reserved: 128,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq-m5 sn_awq_m5_mv_r8_sk8",
        threads: 256,
        tg_memory: 1792,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq-m5 sn_awq_m5_mv_r16_sk1",
        threads: 32,
        tg_memory: 16,
        reserved: 32,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq-m5 sn_awq_m5_mv_r16_sk2",
        threads: 64,
        tg_memory: 512,
        reserved: 64,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq-m5 sn_awq_m5_mv_r16_sk4",
        threads: 128,
        tg_memory: 1536,
        reserved: 128,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq-m5 sn_awq_m5_mv_r16_sk8",
        threads: 256,
        tg_memory: 3584,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq-m5 sn_awq_m5_mv_r32_sk1",
        threads: 32,
        tg_memory: 16,
        reserved: 32,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq-m5 sn_awq_m5_mv_r32_sk2",
        threads: 64,
        tg_memory: 1024,
        reserved: 64,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq-m5 sn_awq_m5_mv_r32_sk4",
        threads: 128,
        tg_memory: 3072,
        reserved: 128,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq-m5 sn_awq_m5_mv_r32_sk8",
        threads: 256,
        tg_memory: 7168,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq-m5 sn_awq_gemm_m5",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
];

pub const AWQ_COMMON_RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "sensenova awq sn_awq_row_mv_r1_sk1",
        threads: 256,
        tg_memory: 16,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq sn_awq_row_mv_r1_sk2",
        threads: 256,
        tg_memory: 32,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq sn_awq_row_mv_r1_sk4",
        threads: 256,
        tg_memory: 32,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq sn_awq_row_mv_r1_sk8",
        threads: 256,
        tg_memory: 32,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq sn_awq_row_mv_r2_sk1",
        threads: 256,
        tg_memory: 16,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq sn_awq_row_mv_r2_sk2",
        threads: 256,
        tg_memory: 128,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq sn_awq_row_mv_r2_sk4",
        threads: 256,
        tg_memory: 128,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq sn_awq_row_mv_r2_sk8",
        threads: 256,
        tg_memory: 128,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq sn_awq_row_mv_r4_sk1",
        threads: 256,
        tg_memory: 16,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq sn_awq_row_mv_r4_sk2",
        threads: 256,
        tg_memory: 256,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq sn_awq_row_mv_r4_sk4",
        threads: 256,
        tg_memory: 256,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq sn_awq_row_mv_r4_sk8",
        threads: 256,
        tg_memory: 256,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq sn_awq_row_mv_r8_sk1",
        threads: 256,
        tg_memory: 16,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq sn_awq_row_mv_r8_sk2",
        threads: 256,
        tg_memory: 512,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq sn_awq_row_mv_r8_sk4",
        threads: 256,
        tg_memory: 512,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq sn_awq_row_mv_r8_sk8",
        threads: 256,
        tg_memory: 512,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq sn_awq_row_mv_r16_sk1",
        threads: 256,
        tg_memory: 16,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq sn_awq_row_mv_r16_sk2",
        threads: 256,
        tg_memory: 512,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq sn_awq_row_mv_r16_sk4",
        threads: 256,
        tg_memory: 512,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq sn_awq_row_mv_r16_sk8",
        threads: 256,
        tg_memory: 512,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq sn_awq_row_mv_r32_sk1",
        threads: 256,
        tg_memory: 16,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq sn_awq_row_mv_r32_sk2",
        threads: 256,
        tg_memory: 1024,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq sn_awq_row_mv_r32_sk4",
        threads: 256,
        tg_memory: 1024,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq sn_awq_row_mv_r32_sk8",
        threads: 256,
        tg_memory: 1024,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq sn_awq_qmm_m3",
        threads: 128,
        tg_memory: 18432,
        reserved: 128,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq sn_awq_xsum_128",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "sensenova awq sn_awq_scale_input",
        threads: 256,
        tg_memory: 0,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
];

/// Every launch: the BF16 kernels, the AWQ M5-only ones, then the common AWQ
/// ones (upstream's comptime concatenation, which Rust cannot do over const
/// slices).
pub fn records() -> Vec<MetalLaunch> {
    [BF16_RECORDS, AWQ_M5_RECORDS, AWQ_COMMON_RECORDS].concat()
}

/// Whether a launch belongs to the AWQ M5-only table.
///
/// Upstream: `sensenova_linear_records.zig:128  pub fn isM5Only`.
pub fn is_m5_only(name: &[u8]) -> bool {
    name.starts_with(b"sensenova awq-m5 ")
}

#[test]
fn sensenova_linear_launches_fit_every_apple_family() {
    use crate::contract::registry;
    assert_eq!(registry::check_metal(&records(), true), 0);
}
