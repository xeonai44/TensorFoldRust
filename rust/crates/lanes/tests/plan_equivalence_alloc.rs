//! Allocation-work half of the planner-equivalence suite.
//!
//! Upstream: `plan_equivalence_test.zig:111  test "planner equivalence: one
//! traversal cuts full width allocation work by more than half"`. Zig wraps
//! the call in `std.testing.FailingAllocator`; this integration binary owns a
//! counting global allocator (only this one test runs in the process), so the
//! two planner calls are measured with the same allocation and byte counts.
//!
//! Labelled adaptations: `system` allocation replaces the Zig allocator;
//! cumulative allocation count and requested bytes replace
//! `FailingAllocator.allocations` / `allocated_bytes`. No production unsafe:
//! the `unsafe` blocks are the test binary's `GlobalAlloc` implementation.

mod pricing_support;

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use pricing_support::plan_before;
use tensorfold_lanes::plan_lanes::{self, Costs};
use tensorfold_lanes::shape::{self, Odds};
use tensorfold_lanes::table::Table;

struct Counting;

static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);

fn count(bytes: usize) {
    ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
    BYTES.fetch_add(bytes, Ordering::Relaxed);
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count(layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count(new_size);
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

fn snapshot() -> (usize, usize) {
    (
        ALLOCATIONS.load(Ordering::Relaxed),
        BYTES.load(Ordering::Relaxed),
    )
}

fn same_shape(want: &shape::Shape, got: &shape::Shape) {
    assert_eq!(want.parents, got.parents);
    assert_eq!(want.ranks, got.ranks);
    assert_eq!(want.depths, got.depths);
    assert_eq!(want.expected.to_bits(), got.expected.to_bits());
}

fn same_pick(want: &plan_lanes::Pick, got: &plan_lanes::Pick) {
    assert_eq!(want.choice, got.choice);
    assert_eq!(want.depth, got.depth);
    assert_eq!(want.grafts, got.grafts);
    assert_eq!(want.expected.to_bits(), got.expected.to_bits());
    assert_eq!(want.tree.is_some(), got.tree.is_some());
    if let (Some(w), Some(g)) = (&want.tree, &got.tree) {
        same_shape(w, g);
    }
}

/// Upstream: `plan_equivalence_test.zig:111`.
#[test]
fn one_traversal_cuts_full_width_allocation_work_by_more_than_half() {
    let mut table = Table::new();
    for i in 0..34usize {
        table.put(i as i64, 10.0);
    }
    let cost = Costs {
        window: &table,
        head_ms: 0.5,
        over_ms: 1.0,
        tree_over_ms: None,
        measured: None,
    };
    let odds = Odds::new(shape::START_ODDS, 4.0);
    let before = snapshot();
    let want = plan_before::pick(odds, &cost, 32, 16, None, false);
    let old = snapshot();
    let got = plan_lanes::pick(&odds, &cost, 32, 16, None, false);
    let after = snapshot();
    same_pick(&want, &got);
    let old_allocations = old.0 - before.0;
    let old_bytes = old.1 - before.1;
    let new_allocations = after.0 - old.0;
    let new_bytes = after.1 - old.1;
    assert!(
        new_allocations * 2 < old_allocations,
        "allocations: new {new_allocations} vs old {old_allocations}"
    );
    assert!(
        new_bytes * 2 < old_bytes,
        "bytes: new {new_bytes} vs old {old_bytes}"
    );
}
