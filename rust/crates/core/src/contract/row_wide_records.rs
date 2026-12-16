//! Wide row launches reserve their 64 threads in source; no measured compiler
//! limits are inferred.
//!
//! Port of `zig/src/core/contract/row_wide_records.zig` (16 lines). Upstream
//! builds the thirty-six launches in a comptime triple loop with
//! `comptimePrint`; the port writes the expanded table.

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "row projection wide tf_row_projection_wide_q2_f32",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "row projection wide tf_row_projection_wide_relu2_q2_f32",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "row projection wide tf_row_projection_wide_strided_q2_f32",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "row projection wide tf_row_projection_wide_q2_bf16",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "row projection wide tf_row_projection_wide_relu2_q2_bf16",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "row projection wide tf_row_projection_wide_strided_q2_bf16",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "row projection wide tf_row_projection_wide_q3_f32",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "row projection wide tf_row_projection_wide_relu2_q3_f32",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "row projection wide tf_row_projection_wide_strided_q3_f32",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "row projection wide tf_row_projection_wide_q3_bf16",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "row projection wide tf_row_projection_wide_relu2_q3_bf16",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "row projection wide tf_row_projection_wide_strided_q3_bf16",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "row projection wide tf_row_projection_wide_q4_f32",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "row projection wide tf_row_projection_wide_relu2_q4_f32",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "row projection wide tf_row_projection_wide_strided_q4_f32",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "row projection wide tf_row_projection_wide_q4_bf16",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "row projection wide tf_row_projection_wide_relu2_q4_bf16",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "row projection wide tf_row_projection_wide_strided_q4_bf16",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "row projection wide tf_row_projection_wide_q5_f32",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "row projection wide tf_row_projection_wide_relu2_q5_f32",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "row projection wide tf_row_projection_wide_strided_q5_f32",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "row projection wide tf_row_projection_wide_q5_bf16",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "row projection wide tf_row_projection_wide_relu2_q5_bf16",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "row projection wide tf_row_projection_wide_strided_q5_bf16",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "row projection wide tf_row_projection_wide_q6_f32",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "row projection wide tf_row_projection_wide_relu2_q6_f32",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "row projection wide tf_row_projection_wide_strided_q6_f32",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "row projection wide tf_row_projection_wide_q6_bf16",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "row projection wide tf_row_projection_wide_relu2_q6_bf16",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "row projection wide tf_row_projection_wide_strided_q6_bf16",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "row projection wide tf_row_projection_wide_q8_f32",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "row projection wide tf_row_projection_wide_relu2_q8_f32",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "row projection wide tf_row_projection_wide_strided_q8_f32",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "row projection wide tf_row_projection_wide_q8_bf16",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "row projection wide tf_row_projection_wide_relu2_q8_bf16",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "row projection wide tf_row_projection_wide_strided_q8_bf16",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn wide_row_launch_declarations_cover_all_new_symbols_and_fit_every_apple_family() {
    use crate::contract::registry;
    assert_eq!(RECORDS.len(), 36);
    assert_eq!(registry::check_metal(RECORDS, true), 0);
}
