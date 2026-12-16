//! MiniMax-M3.1-Flash's nax launches (metal_minimax_nax.zig); the grouped experts reserve 64 threads, as GLM's rows do.
//!
//! Port of `zig/src/core/contract/minimax_nax_records.zig` (10 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "minimax_m3 nax experts q3 mm_experts_grouped_q3",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "minimax_m3 nax experts q4 mm_experts_grouped_q4",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "minimax_m3 nax experts q8 mm_experts_grouped_q8",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "minimax_m3 nax attention mm_prompt_attention",
        threads: 64,
        tg_memory: 9472,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "minimax_m3 nax index mm_index_scores_nax",
        threads: 64,
        tg_memory: 256,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
];
