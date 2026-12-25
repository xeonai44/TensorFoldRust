//! Kernel launches: every argument set in order, then the grid queued on a
//! stream.
//!
//! Port of `zig/src/xpu/launch.zig` (51 lines), including its upstream test.
//! The actual Level Zero dispatch needs the XPU runtime and is left
//! unported; the argument-kind classification is ported through a safe trait
//! (Rust has no comptime `@typeInfo`). 

use crate::memory::DeviceBuffer;

/// How a launch argument is passed to the kernel parameter at its position.
///
/// Upstream: `launch.zig:11  pub const ArgKind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArgKind {
    Buffer,
    Pointer,
    Float,
    Integer,
}

/// The argument kind of a kernel-launch value.
///
/// Upstream: `launch.zig:13  pub fn argKind`.
pub trait KernelArg {
    const KIND: ArgKind;
}

impl KernelArg for DeviceBuffer {
    const KIND: ArgKind = ArgKind::Buffer;
}

impl KernelArg for Option<*mut core::ffi::c_void> {
    const KIND: ArgKind = ArgKind::Pointer;
}

impl KernelArg for f32 {
    const KIND: ArgKind = ArgKind::Float;
}

impl KernelArg for u32 {
    const KIND: ArgKind = ArgKind::Integer;
}

impl KernelArg for usize {
    const KIND: ArgKind = ArgKind::Integer;
}

/// Upstream: `launch.zig:13  pub fn argKind`.
pub fn arg_kind<T: KernelArg>() -> ArgKind {
    T::KIND
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors launch.zig:44: argument kinds follow the Zig type (Rust's
    /// `comptime_int` has no type; `u32` and `usize` cover its integer
    /// positions).
    #[test]
    fn argument_kinds_follow_the_zig_type() {
        assert_eq!(arg_kind::<DeviceBuffer>(), ArgKind::Buffer);
        assert_eq!(
            arg_kind::<Option<*mut core::ffi::c_void>>(),
            ArgKind::Pointer
        );
        assert_eq!(arg_kind::<f32>(), ArgKind::Float);
        assert_eq!(arg_kind::<u32>(), ArgKind::Integer);
        assert_eq!(arg_kind::<usize>(), ArgKind::Integer);
    }
}
