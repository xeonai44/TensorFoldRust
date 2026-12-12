//! An allocator for tests that refuses past a byte cap and records that it did
//! (the link tests' allocation limit).
//!
//! Port of `zig/src/fabric/tp/alloc_cap.zig` (42 lines). The Zig `Allocator`
//! vtable is Rust's [`GlobalAlloc`] over [`System`]; an instance can be used
//! directly in a test without being registered as the global allocator.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// Bytes left under the cap, and whether a request was refused.
///
/// Upstream: `alloc_cap.zig:4  pub const Cap`.
#[derive(Debug)]
pub struct CapAlloc {
    left: AtomicUsize,
    over: AtomicBool,
}

impl CapAlloc {
    /// A cap of `left` bytes.
    pub fn new(left: usize) -> CapAlloc {
        CapAlloc {
            left: AtomicUsize::new(left),
            over: AtomicBool::new(false),
        }
    }

    /// The bytes left.
    pub fn left(&self) -> usize {
        self.left.load(Ordering::Relaxed)
    }

    /// Whether a request was refused.
    pub fn over(&self) -> bool {
        self.over.load(Ordering::Relaxed)
    }

    /// Charges `len`, refusing and recording when it is past the cap.
    fn take(&self, len: usize) -> bool {
        loop {
            let left = self.left.load(Ordering::Relaxed);
            if len > left {
                self.over.store(true, Ordering::Relaxed);
                return false;
            }
            if self
                .left
                .compare_exchange_weak(left, left - len, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
            {
                return true;
            }
        }
    }

    /// Refunds `len`.
    fn give(&self, len: usize) {
        self.left.fetch_add(len, Ordering::Relaxed);
    }
}

// SAFETY: every method forwards to `System` with the layout it was given, and
// the cap only ever refuses (returns null) or charges/refunds the exact bytes
// of allocations System actually made, so the pointer contracts are System's.
unsafe impl GlobalAlloc for CapAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if !self.take(layout.size()) {
            return std::ptr::null_mut();
        }
        // SAFETY: the caller's layout is valid; System's alloc has the GlobalAlloc contract.
        let p = unsafe { System.alloc(layout) };
        if p.is_null() {
            self.give(layout.size());
        }
        p
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: ptr came from this allocator with this layout.
        unsafe { System.dealloc(ptr, layout) };
        self.give(layout.size());
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if new_size == layout.size() {
            return ptr;
        }
        if new_size > layout.size() {
            let grow = new_size - layout.size();
            if !self.take(grow) {
                return std::ptr::null_mut();
            }
            // SAFETY: ptr came from this allocator with layout; new_size is the requested size.
            let p = unsafe { System.realloc(ptr, layout, new_size) };
            if p.is_null() {
                self.give(grow);
            }
            return p;
        }
        // SAFETY: as above.
        let p = unsafe { System.realloc(ptr, layout, new_size) };
        if !p.is_null() {
            self.give(layout.size() - new_size);
        }
        p
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk for this file; this one pins the refusal and the
    /// refunds on free, shrink and the refused growth.
    #[test]
    fn the_cap_refuses_past_its_limit_and_refunds_on_free() {
        let cap = CapAlloc::new(10);
        let a = Layout::from_size_align(8, 8).expect("layout");
        // SAFETY: the layouts are valid and every returned pointer is freed once.
        let p = unsafe { cap.alloc(a) };
        assert!(!p.is_null());
        assert_eq!(cap.left(), 2);
        let b = Layout::from_size_align(3, 8).expect("layout");
        assert!(unsafe { cap.alloc(b) }.is_null());
        assert!(cap.over());
        assert_eq!(cap.left(), 2);
        // a growth past the cap is refused and charges nothing
        assert!(unsafe { cap.realloc(p, a, 12) }.is_null());
        assert_eq!(cap.left(), 2);
        // a shrink refunds
        let small = Layout::from_size_align(4, 8).expect("layout");
        let q = unsafe { cap.realloc(p, a, 4) };
        assert!(!q.is_null());
        assert_eq!(cap.left(), 6);
        unsafe { cap.dealloc(q, small) };
        assert_eq!(cap.left(), 10);
    }
}
