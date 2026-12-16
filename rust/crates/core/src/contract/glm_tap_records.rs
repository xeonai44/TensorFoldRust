//! GLM-5.3-Flash's DFlash2 tap mean+scatter kernel on Metal: 256 threads and 0 bytes of threadgroup storage.
//!
//! Port of `zig/src/core/contract/glm_tap_records.zig` (11 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[MetalLaunch {
    name: "glm tap glm_tap_mean_ring",
    threads: 256,
    tg_memory: 0,
    reserved: 256,
    m1: 256,
    m2: 256,
    ..MetalLaunch::DEFAULT
}];

#[test]
fn the_glm_tap_mean_scatter_launch_fits_every_apple_family() {
    use crate::contract::registry;
    assert_eq!(registry::check_metal(RECORDS, true), 0);
}
