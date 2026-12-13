//! MTLResidencySet (macOS 15+): keeps a fixed set of allocations (weights,
//! KV pages) resident for a queue.
//!
//! Port of `zig/src/metal/residency.zig` (38 lines). macOS-gated.

#![cfg(target_os = "macos")]

use objc::runtime::Object;
use objc::{msg_send, sel, sel_impl};

use crate::device::Buffer;

type Id = *mut Object;

/// The residency set (upstream residency.zig:6  ResidencySet; the retained
/// id drops with the struct).
pub struct ResidencySet {
    id: Id,
}

impl ResidencySet {
    pub(crate) fn from_id(id: Id) -> ResidencySet {
        ResidencySet { id }
    }

    pub(crate) fn id(&self) -> Id {
        self.id
    }

    pub fn add(&self, buffer: &Buffer) {
        // Safety: a live set and buffer.
        unsafe {
            let _: () = msg_send![self.id, addAllocation: buffer.id()];
        }
    }

    pub fn remove(&self, buffer: &Buffer) {
        // Safety: a live set and buffer.
        unsafe {
            let _: () = msg_send![self.id, removeAllocation: buffer.id()];
        }
    }

    /// Apply the adds and removes since the last commit (upstream
    /// residency.zig:17  commit).
    pub fn commit(&self) {
        // Safety: a live set.
        unsafe {
            let _: () = msg_send![self.id, commit];
        }
    }

    pub fn request_residency(&self) {
        // Safety: a live set.
        unsafe {
            let _: () = msg_send![self.id, requestResidency];
        }
    }

    pub fn allocated_size(&self) -> u64 {
        // Safety: a live set.
        unsafe { msg_send![self.id, allocatedSize] }
    }

    pub fn count(&self) -> usize {
        // Safety: a live set.
        unsafe { msg_send![self.id, allocationCount] }
    }
}

impl Drop for ResidencySet {
    fn drop(&mut self) {
        // Safety: one retained reference from the device's new set.
        unsafe {
            let _: () = msg_send![self.id, release];
        }
    }
}

/// Where buffers a model makes or frees after its set was built report, so
/// the set follows them.
///
/// Upstream: `residency.zig:78  pub const Follow`.
pub trait Follow {
    /// A buffer was made.
    fn join(&mut self, buffer: &Buffer);

    /// A buffer is freed.
    fn leave(&mut self, buffer: &Buffer);
}
