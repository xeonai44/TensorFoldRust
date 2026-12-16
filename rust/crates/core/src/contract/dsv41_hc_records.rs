//! DeepSeek V4.1's hyper-connection launches on Metal: each reserves its thread count, so none needs an M1/M2 receipt.
//!
//! Port of `zig/src/core/contract/dsv41_hc_records.zig` (12 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[
    MetalLaunch {
        name: "dsv41 hc mix tf_dsv41_hc_mix",
        threads: 256,
        tg_memory: 800,
        reserved: 256,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 hc pre tf_dsv41_hc_pre",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
    MetalLaunch {
        name: "dsv41 hc post tf_dsv41_hc_post",
        threads: 64,
        tg_memory: 0,
        reserved: 64,
        ..MetalLaunch::DEFAULT
    },
];

#[test]
fn the_deepseek_v4_1_hyper_connection_launches_fit_every_apple_family() {
    use crate::contract::registry;
    assert_eq!(registry::check_metal(RECORDS, true), 0);
}
