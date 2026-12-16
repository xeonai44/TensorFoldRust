//! DeepSeek V4.1's one-row EXL3 projection: one 32-lane simdgroup a group of
//! 32 columns, which the source reserves.
//!
//! Port of `zig/src/core/contract/dsv41_exl3_records.zig` (9 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[MetalLaunch {
    name: "dsv41 exl3 row tf_exl3_matmul_row",
    threads: 32,
    tg_memory: 0,
    reserved: 32,
    ..MetalLaunch::DEFAULT
}];

#[test]
fn the_deepseek_v4_1_one_row_exl3_launch_fits_every_apple_family() {
    use crate::contract::registry;
    assert_eq!(registry::check_metal(RECORDS, true), 0);
}
