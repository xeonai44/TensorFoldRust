//! DeepSeek V4.1's indexer scores: prompt rows eight a simdgroup on MMA, decode rows eight simdgroups over one query.
//!
//! Port of `zig/src/core/contract/dsv41_index_records.zig` (13 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "dsv41 ix scores tf_dsv41_ix_scores",
        threads: 128,
        tg_memory: 0,
        reserved: 128,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 ix scores tf_dsv41_ix_scores_dec",
        threads: 256,
        tg_memory: 16640,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 ix scores segs tf_dsv41_ix_scores_dec_segs",
        threads: 256,
        tg_memory: 16640,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn the_deepseek_v4_1_indexer_launches_fit_every_apple_family() {
    use crate::contract::registry;
    assert_eq!(registry::check_metal(RECORDS, true), 0);
}
