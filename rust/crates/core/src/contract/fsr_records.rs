//! FSR variants reserve their existing group widths in source; no compiler
//! measurements are fabricated.
//!
//! Port of `zig/src/core/contract/fsr_records.zig` (21 lines). The memory
//! constants are `usize` (the launch's fields are `u32`), as upstream's
//! comptime values narrow into the literals.

use crate::contract::limits::MetalLaunch;

pub const ROUTE_MEMORY: usize = 2 * 320 * std::mem::size_of::<i32>();
pub const GATHER_MEMORY: usize =
    64 * (64 + 16 / std::mem::size_of::<u16>()) * std::mem::size_of::<u16>();

pub const METAL: &[MetalLaunch] = &[
    MetalLaunch {
        name: "flashnext FSR recorded custom_kernel_qa_expert_gateup_fd30a642315017a8_bfloat16_t_float_uint32_t_bfloat16_t_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_bfloat16_t_uint32_t_float",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "flashnext FSR recorded custom_kernel_qa_expert_down_y_346a3e7c6008e1ac_bfloat16_t_uint32_t_uint32_t_bfloat16_t_bfloat16_t_uint32_t_bfloat16_t_bfloat16_t_int32_tc_bfloat16_t",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "flashnext FSR fz_xgu",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "flashnext FSR fz_xdown",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "flashnext FSR fz_route",
        threads: 512,
        tg_memory: ROUTE_MEMORY as u32,
        reserved: 512,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "flashnext FSR tf_gather_qmm6_nax_32",
        threads: 128,
        tg_memory: GATHER_MEMORY as u32,
        reserved: 128,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "flashnext FSR tf_gather_qmm6_nax_64",
        threads: 128,
        tg_memory: GATHER_MEMORY as u32,
        reserved: 128,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "flashnext FSR tf_gather_qmm6_nax_128",
        threads: 128,
        tg_memory: GATHER_MEMORY as u32,
        reserved: 128,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "flashnext FSR tf_gather_gu6_nax_32",
        threads: 128,
        tg_memory: 2 * GATHER_MEMORY as u32,
        reserved: 128,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "flashnext FSR tf_gather_gu6_nax_64",
        threads: 128,
        tg_memory: 2 * GATHER_MEMORY as u32,
        reserved: 128,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "flashnext FSR tf_gather_qmmw_nax_32",
        threads: 128,
        tg_memory: GATHER_MEMORY as u32,
        reserved: 128,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "flashnext FSR tf_gather_qmmw_nax_64",
        threads: 128,
        tg_memory: GATHER_MEMORY as u32,
        reserved: 128,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "flashnext FSR tf_gather_qmmw_nax_128",
        threads: 128,
        tg_memory: GATHER_MEMORY as u32,
        reserved: 128,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "flashnext FSR tf_gather_guw_nax_32",
        threads: 128,
        tg_memory: 2 * GATHER_MEMORY as u32,
        reserved: 128,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "flashnext FSR tf_gather_guw_nax_64",
        threads: 128,
        tg_memory: 2 * GATHER_MEMORY as u32,
        reserved: 128,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn fsr_variants_reserve_their_group_widths_and_fit_every_apple_family() {
    use crate::contract::registry;
    assert_eq!(GATHER_MEMORY, 9216);
    assert_eq!(ROUTE_MEMORY, 2560);
    assert_eq!(registry::check_metal(METAL, true), 0);
}
