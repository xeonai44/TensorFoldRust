//! Flash Next's opt-in ANE share kernels as replay_prompt launches them: no threadgroup memory, groups reserved.
//!
//! Port of `zig/src/core/contract/flashnext_ane_records.zig` (6 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "flashnext ane fnext_ane_pack",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "flashnext ane fnext_ane_merge",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
];
