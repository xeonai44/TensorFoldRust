//! Separate exceptional prompt pipelines, both P precision modes, and the
//! GPU selector's actual launches.
//!
//! Port of `zig/src/core/contract/nemotron_prompt_mask_records.zig` (25 lines).
//! Upstream builds the sixteen variants in nested comptime loops with
//! conditional name parts; the port writes the expanded table.

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "nemotron masked prompt cut nemotron_attention_masked_n_n_t_bfloat16_t_bfloat16_t_bfloat16_t_int32_t_float_bfloat16_t",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron masked prompt cut nemotron_attention_masked_n_t_t_bfloat16_t_bfloat16_t_bfloat16_t_int32_t_float_bfloat16_t",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron masked prompt cut nemotron_attention_masked_t_n_t_bfloat16_t_bfloat16_t_bfloat16_t_int32_t_float_bfloat16_t",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron masked prompt cut nemotron_attention_masked_t_t_t_bfloat16_t_bfloat16_t_bfloat16_t_int32_t_float_bfloat16_t",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron masked prompt cut nemotron_attention_masked_paged_n_n",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron masked prompt cut nemotron_attention_masked_paged_n_t",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron masked prompt cut nemotron_attention_masked_paged_t_n",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron masked prompt cut nemotron_attention_masked_paged_t_t",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron masked prompt fp32 nemotron_attention_masked_n_n_t_bfloat16_t_bfloat16_t_bfloat16_t_int32_t_float_bfloat16_t",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron masked prompt fp32 nemotron_attention_masked_n_t_t_bfloat16_t_bfloat16_t_bfloat16_t_int32_t_float_bfloat16_t",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron masked prompt fp32 nemotron_attention_masked_t_n_t_bfloat16_t_bfloat16_t_bfloat16_t_int32_t_float_bfloat16_t",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron masked prompt fp32 nemotron_attention_masked_t_t_t_bfloat16_t_bfloat16_t_bfloat16_t_int32_t_float_bfloat16_t",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron masked prompt fp32 nemotron_attention_masked_paged_n_n",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron masked prompt fp32 nemotron_attention_masked_paged_n_t",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron masked prompt fp32 nemotron_attention_masked_paged_t_n",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron masked prompt fp32 nemotron_attention_masked_paged_t_t",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron masked prompt scan nemotron_prompt_scan",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron masked prompt scan paged nemotron_prompt_scan_paged",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "nemotron masked prompt pick nemotron_prompt_pick",
        threads: 1,
        tg_memory: 0,
        reserved: 1,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn nemotron_masked_prompts_both_layouts_modes_alignments_and_every_selector_launch_are_recorded() {
    use crate::contract::registry;
    assert_eq!(RECORDS.len(), 19);
    assert_eq!(registry::check_metal(RECORDS, true), 0);
}
