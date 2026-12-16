//! Mixed-row readers retain the head norm's 64 threads and the append's 32 by 4 threads.
//!
//! Port of `zig/src/core/contract/q27_mixed_records.zig` (7 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "q27 mixed norm q27_head_norm",
        threads: 64,
        tg_memory: 144,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "q27 mixed append q27_attn_append",
        threads: 128,
        tg_memory: 0,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "q27 mixed paged append q27_attn_append",
        threads: 128,
        tg_memory: 0,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
];
