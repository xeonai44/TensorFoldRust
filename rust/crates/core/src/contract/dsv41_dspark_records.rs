//! DeepSeek V4.1 DSpark Metal launches (every count reserved).
//!
//! Port of `zig/src/core/contract/dsv41_dspark_records.zig` (11 lines).

use crate::contract::limits::MetalLaunch;

pub const RECORDS: &[MetalLaunch] = &[MetalLaunch {
    name: "dsv41 dspark attn tf_dsv41_attn_dspark_bf16",
    threads: 512,
    tg_memory: 4096,
    reserved: 512,
    ..MetalLaunch::DEFAULT
}];

#[test]
fn the_deepseek_v4_1_dspark_launches_fit_every_apple_family() {
    use crate::contract::registry;
    assert_eq!(registry::check_metal(RECORDS, true), 0);
}
