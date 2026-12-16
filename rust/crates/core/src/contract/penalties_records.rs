//! The offline compiler's launch limits for the in-place row penalties.
//!
//! Port of `zig/src/core/contract/penalties_records.zig` (5 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[MetalLaunch {
    name: "flashnext penalties fz_penalize_rows",
    threads: 256,
    tg_memory: 0,
    m1: 1024,
    m2: 1024,
    ..MetalLaunch::DEFAULT
}];
