// The upstream host layer threads device/buffer handles as raw pointers; the
// port keeps that topology and the documented lifetimes, so the raw-pointer
// deref lint fires on the public host surface.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

//! Vulkan: the host side (port of `zig/src/vulkan`).

pub mod attention;
pub mod arena;
pub mod commands;
#[cfg(test)]
mod commands_test;
pub mod device;
pub mod dispatch;
pub mod gdn;
pub mod gdn_plan;
pub mod greedy;
pub mod hazard;
pub mod memory;
pub mod native;
pub mod norm_mlp;
pub mod ops;
pub mod ops_q4;
pub mod params;
pub mod qwen4_dense;
pub mod runtime;
pub mod tensor;
pub mod tfq6_a8;
pub mod tfq6_abi;
pub mod tile;
pub mod vk;

pub use attention::{AttendPlan, GatePlan, RopePlan, VCopyPlan};
pub use gdn::{GateF64, GatedNormVariant, SplitVariant};
