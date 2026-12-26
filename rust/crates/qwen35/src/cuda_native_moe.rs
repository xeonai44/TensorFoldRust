//! The MoE entry point's prompt-cache hooks: the same `snap_*` declarations
//! as the dense native entry point (`cuda_native_moe.zig:25-34`).

pub use crate::cuda_native::{
    snap_bytes, snap_drop, snap_restore, snap_reuses, snap_save, snap_spare, snap_trim,
};

#[allow(non_upper_case_globals)]
pub const snap_lookahead: u32 = crate::cuda_native::SNAP_LOOKAHEAD;
#[allow(non_upper_case_globals)]
pub const snap_grid: u32 = crate::cuda_native::SNAP_GRID;
