//! The Qwen3.5 CUDA native entry points' prompt-cache hooks (`snap_*`),
//! handed to the shared prompt cache (`cuda_native.zig:55-64` /
//! `cuda_native_moe.zig:25-34`).
//!
//! The safe [`Snapshots`] adapter over [`crate::cuda_reuse::Target`] mirrors
//! the Zig vtable's `snap_spare`/`snap_trim`/`snap_reuses` declarations.

use std::cell::RefCell;
use std::ffi::c_void;
use std::rc::Rc;

use tensorfold_lanes::prompt_cache::{Saved, Snapshots, StoreError};

use crate::cuda_host::ReuseError;
use crate::cuda_reuse::{self as reuse, Copy, Target};

/// Upstream: `cuda_native.zig:63  pub const snap_lookahead`.
pub const SNAP_LOOKAHEAD: u32 = 0;
/// Upstream: `cuda_native.zig:64  pub const snap_grid = E.grid_rows`.
pub const SNAP_GRID: u32 = 4096;

/// Upstream: `cuda_native.zig:55  pub const snap_bytes`.
#[must_use]
pub fn snap_bytes(target: &Target, at: u32) -> u64 {
    reuse::bytes(target, at)
}

/// Upstream: `cuda_native.zig:56  pub const snap_save`.
///
/// # Errors
/// The save's refusal.
pub fn snap_save(target: &mut Target, owner: u64, at: u32) -> Result<Copy, ReuseError> {
    target.save(owner, at)
}

/// Upstream: `cuda_native.zig:57  pub const snap_restore`.
///
/// # Errors
/// The restore's refusal.
pub fn snap_restore(
    target: &mut Target,
    owner: u64,
    copy: &mut Copy,
) -> Result<(), ReuseError> {
    target.restore(owner, copy)
}

/// Upstream: `cuda_native.zig:58  pub const snap_drop`.
pub fn snap_drop(target: &mut Target, copy: Copy) {
    target.drop_copy(copy);
}

/// Upstream: `cuda_native.zig:59  pub const snap_spare`.
#[must_use]
pub fn snap_spare(target: &Target) -> u64 {
    crate::cuda_spares::spare(target)
}

/// Upstream: `cuda_native.zig:60  pub const snap_trim`.
pub fn snap_trim(target: &mut Target, room: u64) {
    crate::cuda_spares::trim(target, room);
}

/// Upstream: `cuda_native.zig:61  pub const snap_reuses`.
#[must_use]
pub fn snap_reuses(target: &Target, at: u32) -> bool {
    crate::cuda_spares::reuses(target, at)
}

fn store_error(e: ReuseError) -> StoreError {
    match e {
        ReuseError::NotAtMark => StoreError::NotAtMark,
        ReuseError::NotReady => StoreError::CopyFailed,
        ReuseError::KeptCacheFormat | ReuseError::BadReuse => StoreError::RestoreRejected,
        _ => StoreError::CopyFailed,
    }
}

/// The `Snapshots` family face over a shared [`Target`].
pub struct Snaps {
    pub target: Rc<RefCell<Target>>,
}

impl Snapshots for Snaps {
    fn bytes(&self, at: u32) -> u64 {
        snap_bytes(&self.target.borrow(), at)
    }
    fn save(&mut self, owner: *mut c_void, at: u32) -> Result<Saved, StoreError> {
        let owner_id = owner as usize as u64;
        let mut t = self.target.borrow_mut();
        snap_save(&mut t, owner_id, at)
            .map(|c| Box::new(c) as Saved)
            .map_err(store_error)
    }
    fn restore(&mut self, owner: *mut c_void, saved: &Saved) -> Result<(), StoreError> {
        let owner_id = owner as usize as u64;
        let Some(c) = saved.downcast_ref::<Copy>() else {
            return Err(StoreError::RestoreRejected);
        };
        let mut copy = c.clone();
        let mut t = self.target.borrow_mut();
        snap_restore(&mut t, owner_id, &mut copy).map_err(store_error)
    }
    fn drop_saved(&mut self, saved: Saved) {
        if let Ok(copy) = saved.downcast::<Copy>() {
            let mut t = self.target.borrow_mut();
            snap_drop(&mut t, *copy);
        }
    }
    fn saved_ptr(saved: &Saved) -> *mut c_void {
        saved
            .downcast_ref::<Copy>()
            .map_or(std::ptr::null_mut(), |c| {
                (c as *const Copy).cast_mut().cast::<c_void>()
            })
    }
    fn spare(&mut self) -> u64 {
        snap_spare(&self.target.borrow())
    }
    fn trim(&mut self, room: u64) {
        snap_trim(&mut self.target.borrow_mut(), room);
    }
    fn reuses(&mut self, at: u32) -> bool {
        snap_reuses(&self.target.borrow(), at)
    }
    fn has_spare(&self) -> bool {
        true
    }
    fn has_trim(&self) -> bool {
        true
    }
    fn has_reuses(&self) -> bool {
        true
    }
}
