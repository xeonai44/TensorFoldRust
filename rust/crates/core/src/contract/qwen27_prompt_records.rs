//! Eight simdgroups use 16 KiB scores in contiguous/paged libraries; native bfloat needs M3+, tensors M5.
//!
//! Port of `zig/src/core/contract/qwen27_prompt_records.zig` (39 lines).

use crate::contract::limits::MetalLaunch;

pub const CAUSAL_RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "qwen27 prompt tensor q27_attn_prompt_8",
        threads: 256,
        tg_memory: 16384,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen27 prompt tensor q27_attn_prompt_masked_8",
        threads: 256,
        tg_memory: 16384,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen27 prompt paged tensor q27_attn_prompt_8",
        threads: 256,
        tg_memory: 16384,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "qwen27 prompt paged tensor q27_attn_prompt_masked_8",
        threads: 256,
        tg_memory: 16384,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn prompt_attention_launches_fit_declarations_without_claiming_offline_bfloat_limits() {
    use crate::contract::registry;
    assert_eq!(registry::check_metal(CAUSAL_RECORDS, true), 0);
}
