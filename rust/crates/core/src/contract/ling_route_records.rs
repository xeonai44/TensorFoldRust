//! Ling's group-limited Metal route (tf_ling_route): one simdgroup a row, no threadgroup memory.
//!
//! Port of `zig/src/core/contract/ling_route_records.zig` (10 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[MetalLaunch {
    name: "metal ling route tf_ling_route",
    threads: 32,
    tg_memory: 0,
    m1: 1024,
    m2: 1024,
    ..MetalLaunch::DEFAULT
}];

#[test]
fn the_ling_route_launch_fits_every_apple_family() {
    use crate::contract::registry;
    assert_eq!(registry::check_metal(RECORDS, true), 0);
}
