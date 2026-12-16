//! GLM-5.3-Flash's decode-window row kernels: each reserves the threads a group it launches (unique-expert: 32 a row).
//!
//! Port of `zig/src/core/contract/glm_rows_records.zig` (35 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "glm rows q2 glm_rows_q2",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm rows wide q2 glm_rows_wide_q2",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm rows q3 glm_rows_q3",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm rows wide q3 glm_rows_wide_q3",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm rows q4 glm_rows_q4",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm rows wide q4 glm_rows_wide_q4",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm rows q5 glm_rows_q5",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm rows wide q5 glm_rows_wide_q5",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm rows q6 glm_rows_q6",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm rows wide q6 glm_rows_wide_q6",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm rows q8 glm_rows_q8",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm rows wide q8 glm_rows_wide_q8",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm moe rows u q2 glm_moe_rows_u_q2_s8",
        threads: 512,
        tg_memory: 0,
        reserved: 512,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm moe rows glu u q2 glm_moe_rows_glu_u_q2_s8",
        threads: 512,
        tg_memory: 0,
        reserved: 512,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm moe rows u q3 glm_moe_rows_u_q3_s8",
        threads: 512,
        tg_memory: 0,
        reserved: 512,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm moe rows glu u q3 glm_moe_rows_glu_u_q3_s8",
        threads: 512,
        tg_memory: 0,
        reserved: 512,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm moe rows u q4 glm_moe_rows_u_q4_s8",
        threads: 512,
        tg_memory: 0,
        reserved: 512,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm moe rows glu u q4 glm_moe_rows_glu_u_q4_s8",
        threads: 512,
        tg_memory: 0,
        reserved: 512,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm moe rows u q5 glm_moe_rows_u_q5_s8",
        threads: 512,
        tg_memory: 0,
        reserved: 512,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm moe rows glu u q5 glm_moe_rows_glu_u_q5_s8",
        threads: 512,
        tg_memory: 0,
        reserved: 512,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm moe rows u q6 glm_moe_rows_u_q6_s8",
        threads: 512,
        tg_memory: 0,
        reserved: 512,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm moe rows glu u q6 glm_moe_rows_glu_u_q6_s8",
        threads: 512,
        tg_memory: 0,
        reserved: 512,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm moe rows u q8 glm_moe_rows_u_q8_s8",
        threads: 512,
        tg_memory: 0,
        reserved: 512,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm moe rows glu u q8 glm_moe_rows_glu_u_q8_s8",
        threads: 512,
        tg_memory: 0,
        reserved: 512,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm moe rows u f8 glm_moe_rows_u_f8_s8",
        threads: 512,
        tg_memory: 0,
        reserved: 512,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "glm moe rows glu u f8 glm_moe_rows_glu_u_f8_s8",
        threads: 512,
        tg_memory: 0,
        reserved: 512,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn the_glm_row_launches_fit_every_apple_family() {
    use crate::contract::registry;
    assert_eq!(registry::check_metal(RECORDS, true), 0);
}
