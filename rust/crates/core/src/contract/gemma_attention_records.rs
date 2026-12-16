//! Gemma 4's attention on the tensor units (metal_gemma4_attention.zig): each source reserves its threads.
//!
//! Port of `zig/src/core/contract/gemma_attention_records.zig` (11 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "gemma4 31B attention sliding gemma_prompt_attention",
        threads: 128,
        tg_memory: 17920,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "gemma4 31B attention global gemma_prompt_attention",
        threads: 256,
        tg_memory: 18432,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "gemma4 31B attention global gemma_decode_attention",
        threads: 128,
        tg_memory: 8192,
        reserved: 128,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "gemma4 12B attention sliding gemma_prompt_attention",
        threads: 128,
        tg_memory: 17920,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "gemma4 12B attention global gemma_prompt_attention",
        threads: 256,
        tg_memory: 18432,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "gemma4 12B attention global gemma_decode_attention",
        threads: 128,
        tg_memory: 8192,
        reserved: 128,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
];
