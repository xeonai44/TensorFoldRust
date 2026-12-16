//! Explicit precision-mode launch records for the shared attention product;
//! older chips retain their existing path.
//!
//! Port of `zig/src/core/contract/attention_pv_records.zig` (24 lines).
//! Upstream builds the names with comptime string concatenation; all parts
//! are literals, so the port writes the joined names.

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "attention pv cut tf_attention_pv_contract",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "attention pv fp32 tf_attention_pv_contract",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "attention pv fp32 custom_kernel_tf_attention_nax_bf16_n_n_t_bfloat16_t_bfloat16_t_bfloat16_t_int32_t_float_bfloat16_t",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "attention pv fp32 custom_kernel_tf_attention_nax_bf16_n_t_t_bfloat16_t_bfloat16_t_bfloat16_t_int32_t_float_bfloat16_t",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "attention pv fp32 custom_kernel_tf_attention_nax_bf16_t_n_t_bfloat16_t_bfloat16_t_bfloat16_t_int32_t_float_bfloat16_t",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "attention pv fp32 custom_kernel_tf_attention_nax_bf16_t_t_t_bfloat16_t_bfloat16_t_bfloat16_t_int32_t_float_bfloat16_t",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn both_arithmetic_modes_and_all_four_full_mode_production_alignments_have_launch_records() {
    use crate::contract::registry;
    assert_eq!(RECORDS.len(), 6);
    assert_eq!(registry::check_metal(RECORDS, true), 0);
}
