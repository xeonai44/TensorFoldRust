//! Shared tree picks: exactly the two 32-thread, zero-threadgroup-memory launches in argmaxChunks.
//!
//! Port of `zig/src/core/contract/tree_round_metal_records.zig` (6 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "tree round picks tf_round_pick_chunks",
        threads: 32,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "tree round picks tf_round_pick_rows",
        threads: 32,
        tg_memory: 0,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
];
