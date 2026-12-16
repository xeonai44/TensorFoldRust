//! DeepSeek V4.1's folded decode launches on Metal: each reserves its thread count, so none needs an M1/M2 receipt.
//!
//! Port of `zig/src/core/contract/dsv41_fold_records.zig` (12 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "dsv41 fold combpost tf_dsv41_o_combpost",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 fold prenorm tf_dsv41_o_prenorm",
        threads: 1024,
        tg_memory: 20512,
        reserved: 1024,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 fold postnorm tf_dsv41_o_postnorm",
        threads: 1024,
        tg_memory: 20512,
        reserved: 1024,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn the_deepseek_v4_1_folded_launches_fit_every_apple_family() {
    use crate::contract::registry;
    assert_eq!(registry::check_metal(RECORDS, true), 0);
}
