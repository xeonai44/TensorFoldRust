//! DeepSeek V4.1 top-512 over fp32 score rows: one 1,024-thread group a row, which the source reserves.
//!
//! Port of `zig/src/core/contract/dsv41_topk512_records.zig` (11 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[MetalLaunch {
    name: "dsv41 topk512 tf_topk512",
    threads: 1024,
    tg_memory: 8592,
    reserved: 1024,
    m1: 1024,
    m2: 1024,
    ..MetalLaunch::DEFAULT
}];

#[test]
fn the_deepseek_v4_1_top_512_launch_fits_every_apple_family() {
    use crate::contract::registry;
    assert_eq!(registry::check_metal(RECORDS, true), 0);
}
