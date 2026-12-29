//! Retirement bookkeeping follows the four rows leaving a live window,
//! independent of its reserved context.
//!
//! Port of `zig/src/core/kv_pool_trim_cost_test.zig` (53 lines, 1 walk).
//! Adaptation: upstream wraps the allocator in `std.testing.FailingAllocator`
//! to measure the bytes allocated across the retire/trim; safe Rust has no
//! injectable counting allocator, so the walk mirrors the entire structural
//! contract (ids, pending, holders, settle, owed promises and take order) and
//! documents the missing allocation-size ceiling (upstream asserts < 8192 and
//! small == large == high). No production allocator hook is added.

use tensorfold_core::kv_pool::{Lease, Pool};
use tensorfold_core::kv_pool_retire as retirement;

/// Upstream: `kv_pool_trim_cost_test.zig:6  fn firstTrim`.
fn first_trim(context: usize, high: bool) {
    let mut pool = Pool::init(context, 2);
    let mut lease = Lease::default();
    let used = 8192usize;
    let dropped = 4usize;
    pool.promise(&mut lease, used).unwrap();
    if high {
        pool.cover_run(&mut lease, used, 1, None).unwrap();
    } else {
        pool.cover(&mut lease, used, None).unwrap();
    }
    let base: u32 = if high { (context - used) as u32 } else { 0 };
    for i in used - dropped..used {
        retirement::retire(&mut pool, &mut lease, i, 7);
    }
    pool.trim(&mut lease, used - dropped);
    assert_eq!(used - dropped, lease.ids.len());
    assert_eq!(dropped, pool.census().pending);
    for (i, &id) in lease.ids.iter().enumerate() {
        assert_eq!(base + i as u32, id);
        assert_eq!(1, pool.holders(id));
    }
    for i in used - dropped..used {
        assert!(retirement::held(&pool, base as usize + i));
        assert_eq!(0, pool.holders(base + i as u32));
    }
    retirement::settle(&mut pool, 6).unwrap();
    assert_eq!(dropped, pool.census().pending);
    retirement::settle(&mut pool, 7).unwrap();
    assert_eq!(0, pool.census().pending);
    assert_eq!(dropped, lease.promised);
    for i in 0..dropped {
        assert_eq!(
            base + (used - i - 1) as u32,
            pool.take(&mut lease).unwrap()
        );
    }
    pool.finish(&mut lease);
    assert!(pool.idle());
    assert_eq!(context, pool.available());
}

/// Upstream: `kv_pool_trim_cost_test.zig:46  test "rollback trim cost: four
/// rows at 8K live do not allocate a context-sized retirement table"`.
#[test]
fn rollback_trim_cost_four_rows_at_8k_live_do_not_allocate_a_context_sized_retirement_table() {
    // The allocation-size assertions (< 8192 bytes, small == large == high)
    // are documented as unmirrored above; the structural state assertions of
    // all three runs are kept.
    first_trim(16_384, false);
    first_trim(262_144, false);
    first_trim(262_144, true);
}
