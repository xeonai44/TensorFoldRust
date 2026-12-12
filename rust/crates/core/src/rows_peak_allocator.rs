//! Requested live/peak host allocation bytes, excluding allocator bookkeeping
//! and the filesystem page cache.
//!
//! Port of `zig/src/core/rows_peak_allocator.zig` (110 lines). The Zig
//! allocator vtable is Rust's [`GlobalAlloc`]; its spin mutex is an atomic CAS,
//! so a snapshot never sees a half-applied change.

use std::alloc::{GlobalAlloc, Layout};
use std::sync::atomic::{AtomicUsize, Ordering};

/// An allocator wrapper counting the requested bytes.
///
/// Upstream: `rows_peak_allocator.zig:7  pub const Peak`. One per use, never
/// copied; the counters are atomic, so they are read through [`snapshot`]
/// when threads run.
///
/// [`snapshot`]: Peak::snapshot
pub struct Peak<A> {
    child: A,
    live: AtomicUsize,
    peak: AtomicUsize,
}

/// One coherent read of the counters.
///
/// Upstream: `rows_peak_allocator.zig:17  pub const Snapshot`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Snapshot {
    pub live: usize,
    pub peak: usize,
}

impl<A> Peak<A> {
    /// Wraps `child`.
    pub fn new(child: A) -> Peak<A> {
        Peak {
            child,
            live: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
        }
    }

    /// The counters, coherent while another thread allocates or frees.
    ///
    /// Upstream: `rows_peak_allocator.zig:20  pub fn snapshot`.
    pub fn snapshot(&self) -> Snapshot {
        Snapshot {
            live: self.live.load(Ordering::Acquire),
            peak: self.peak.load(Ordering::Acquire),
        }
    }

    /// Replaces `old` live bytes with `new` in one step, raising the peak.
    fn change(&self, old: usize, new: usize) {
        let mut cur = self.live.load(Ordering::Relaxed);
        loop {
            let next = cur - old + new;
            match self
                .live
                .compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed)
            {
                Ok(_) => {
                    self.peak.fetch_max(next, Ordering::Relaxed);
                    return;
                }
                Err(now) => cur = now,
            }
        }
    }
}

// SAFETY: every operation forwards to the child with the same layout, and the
// counters only change after the child's operation succeeded (so a failed
// allocation, reallocation or free never misstates the live bytes).
unsafe impl<A: GlobalAlloc> GlobalAlloc for Peak<A> {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's layout is valid; the child has the GlobalAlloc contract.
        let out = unsafe { self.child.alloc(layout) };
        if !out.is_null() {
            self.change(0, layout.size());
        }
        out
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: ptr came from this allocator with this layout.
        unsafe { self.child.dealloc(ptr, layout) };
        self.change(layout.size(), 0);
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: as `alloc`.
        let out = unsafe { self.child.alloc_zeroed(layout) };
        if !out.is_null() {
            self.change(0, layout.size());
        }
        out
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: ptr came from this allocator with layout; new_size is the requested size.
        let out = unsafe { self.child.realloc(ptr, layout, new_size) };
        if !out.is_null() {
            self.change(layout.size(), new_size);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::sync::atomic::{AtomicBool, Ordering};

    /// Mirrors rows_peak_allocator.zig:90: a snapshot taken while a worker
    /// thread holds a payload sees it, and the free returns to zero.
    #[test]
    fn a_snapshot_sees_a_held_payload() {
        let peak = Peak::new(System);
        let allocated = AtomicBool::new(false);
        let release = AtomicBool::new(false);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let layout = Layout::from_size_align(4096, 8).expect("a layout");
                // SAFETY: the layout is valid and the block is freed below.
                let block = unsafe { peak.alloc(layout) };
                assert!(!block.is_null());
                allocated.store(true, Ordering::Release);
                while !release.load(Ordering::Acquire) {
                    std::thread::yield_now();
                }
                // SAFETY: block came from this allocator with this layout.
                unsafe { peak.dealloc(block, layout) };
            });
            while !allocated.load(Ordering::Acquire) {
                std::thread::yield_now();
            }
            let held = peak.snapshot();
            assert_eq!(held.live, 4096);
            assert!(held.peak >= held.live);
            release.store(true, Ordering::Release);
        });
        assert_eq!(peak.snapshot().live, 0);
        assert_eq!(peak.snapshot().peak, 4096);
        // a failed allocation changes nothing
        let too_big = Layout::from_size_align(isize::MAX as usize, 1).expect("a layout");
        // SAFETY: the layout is well formed; System refuses it.
        assert!(unsafe { peak.alloc(too_big) }.is_null());
        assert_eq!(
            peak.snapshot(),
            Snapshot {
                live: 0,
                peak: 4096
            }
        );
    }
}
