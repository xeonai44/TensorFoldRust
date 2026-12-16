//! DeepSeek V4.1 candidate blocks: one 1,024-thread group a row, which the source reserves.
//!
//! Port of `zig/src/core/contract/dsv41_cand_records.zig` (12 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "dsv41 cand tf_cand",
        threads: 1024,
        tg_memory: 8592,
        reserved: 1024,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 cand segs tf_cand_segs",
        threads: 1024,
        tg_memory: 8592,
        reserved: 1024,
        m1: 1024,
        m2: 1024,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn the_deepseek_v4_1_candidate_block_launch_fits_every_apple_family() {
    use crate::contract::registry;
    assert_eq!(registry::check_metal(RECORDS, true), 0);
}
