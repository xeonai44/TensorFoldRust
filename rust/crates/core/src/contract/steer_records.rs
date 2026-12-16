//! The steering launch's threads and threadgroup memory, for gate 5's limits.
//!
//! Port of `zig/src/core/contract/steer_records.zig` (21 lines). The launch
//! reads the constants the operator declares in [`crate::contract::steer`].

use crate::contract::limits::MetalLaunch;
use crate::contract::steer;

pub const METAL: &[MetalLaunch] = &[MetalLaunch {
    name: "qwen27 norm steer custom_kernel_q27_norm_steer_bfloat16_t_bfloat16_t_bfloat16_t_floatc_int32_t_bfloat16_t_bfloat16_t_float_float_float",
    threads: steer::THREADS as u32,
    tg_memory: steer::GROUP_MEMORY as u32,
    reserved: steer::THREADS as u32,
    ..MetalLaunch::DEFAULT
}];

#[test]
fn the_steering_launch_fits_every_apple_family() {
    use crate::contract::limits;
    let mut out = String::new();
    for l in METAL {
        for f in &limits::APPLE {
            assert_eq!(limits::metal(l, f, &mut out), 0, "{out}");
        }
    }
}
