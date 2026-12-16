//! Only tensor-unit decode selects these scalar producers; both reserve their one simdgroup in source.
//!
//! Port of `zig/src/core/contract/q27_out_sums_records.zig` (6 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "q27 out sums tf_delta_gdn_post_sums",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "q27 out sums q27_attn_merge_single_sums",
        threads: 32,
        tg_memory: 0,
        reserved: 32,
        offline: false,
        ..MetalLaunch::DEFAULT
    },
];
