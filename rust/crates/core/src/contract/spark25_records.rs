//! Spark-X2.6-4B's prompt attention launches (metal_spark25_attention.zig): DH / 64 simdgroups, 256 reserved.
//!
//! Port of `zig/src/core/contract/spark25_records.zig` (7 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "spark25 attention sliding sp_prompt_attention",
        threads: 128,
        tg_memory: 17920,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "spark25 attention full sp_prompt_attention",
        threads: 128,
        tg_memory: 17920,
        reserved: 256,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
];
