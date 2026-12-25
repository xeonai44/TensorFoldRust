//! Host-side accelerated-compute format helpers (port of `zig/src/accel/`).
//!
//! Only the pure H14 ANEC parser lives here; the DRM ioctl device layer of
//! `zig/src/accel/ane.zig` is Linux hardware-dependent.

pub mod ane_format;
pub mod ane_tasks;
