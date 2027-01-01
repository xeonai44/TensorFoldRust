#![cfg(target_os = "macos")]
//! tensorfold-metal: the Metal host layer.
//!
//! Port of the essentials of `zig/src/metal/` for Phase 1: the device, command
//! queue, buffers and pipelines, the compute encoder, runtime kernel compilation
//! with MLX's options, and the Metal-resident checkpoint. The rest of the upstream
//! layer — indirect command buffers (`icb.zig`), residency (`residency.zig`),
//! fences and sync words (`sync.zig`), the idle keepalive (`keepalive.zig`), the
//! hardware clocks (`clock.zig`) and the ANE experiments (`ane.zig`) — ports with
//! the engines that use them (tracked in docs/ZIG-TO-RUST-MAP.md).

// The objc 0.2 macros carry internal cargo-clippy cfgs that reach our spans; they
// are the dependency's, not ours.
#![allow(unexpected_cfgs)]

pub mod ane;
pub mod built;
pub mod checkpoint;
pub mod command_session;
pub mod command_session_metal;
pub mod counter_consumer;
pub mod counters;
pub mod device;
pub mod encoder;
pub mod first_touch;
pub mod gpu_counters;
pub mod gpu_profile;
pub mod icb;
pub mod keepalive;
pub mod keepalive_host;
pub mod library;
pub mod mac_library;
pub mod objc;
pub mod owned_pass;
pub mod pass_metrics;
pub mod phase_trace;
pub mod purgeable;
pub mod pipeline;
pub mod queue_epoch;
pub mod residency;
pub mod resident;
pub mod resident_fields;
pub mod residency_policy;
pub mod sync;

pub use checkpoint::{Checkpoint, Error as CheckpointError, Tensor};
pub use device::{Buffer, Device, Gpu, MappedFile, Queue};
pub use encoder::Command;
pub use encoder::{ComputePass, Encoder, Fence};
/// The resource-option bits the families name (upstream's
/// mtl.ResourceOptions): shared storage, the hazard bits.
pub use metal::MTLResourceOptions;
pub use sync::{CommandBuffer, SharedEvent};

/// An autorelease pool around a scope (the encoding threads' rule: the
/// autoreleased objects stay until the scope ends).
pub fn pool<T>(f: impl FnOnce() -> T) -> T {
    ::objc::rc::autoreleasepool(f)
}
pub use library::{CompileOptions, Library};
pub use pipeline::{Kernels, Pipeline};

/// The metallib the build compiled and embedded (build.rs).
///
/// Upstream embeds its metallibs the same way (`build.zig:99  fn embedded` writes a
/// module whose bytes are `@embedFile`).
pub const METALLIB: &[u8] = include_bytes!(env!("TF_METALLIB_PATH"));

/// Whether the build compiled real kernels. When false the Metal toolchain was absent
/// and `METALLIB` is a placeholder; engine opens refuse and GPU tests skip.
pub fn kernels_builtin() -> bool {
    env!("TF_METAL_KERNELS") == "1"
}
