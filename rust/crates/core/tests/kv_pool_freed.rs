//! A tier frees frames only when the pool makes their pages reusable,
//! including after delayed readers finish.
//!
//! Port of `zig/src/core/kv_pool_freed_test.zig` (64 lines). The freed hook is
//! a boxed closure here, not a vtable context, and the second upstream walk
//! needs `kv.Tier`, which the port has not reached, so it is not mirrored.

use std::cell::Cell;
use std::rc::Rc;

use tensorfold_core::kv_pool::{Lease, Pool};

/// Upstream: `kv_pool_freed_test.zig:16  test "pool freed hook: lease, store
/// and run release notify once after the last holder"`.
#[test]
fn pool_freed_hook_lease_store_and_run_release_notify_once_after_the_last_holder() {
    for mode in 0..3 {
        let mut p = Pool::init(1, 64);
        let seen = Rc::new(Cell::new(0usize));
        let s = Rc::clone(&seen);
        p.freed = Some(Box::new(move |id| {
            assert_eq!(id, 0);
            s.set(s.get() + 1);
        }));
        let mut l = Lease::default();
        p.promise(&mut l, 1).unwrap();
        if mode == 2 {
            let id = p.claim_run(&mut l, 1).unwrap();
            p.release_run(id, 1);
            p.finish(&mut l);
        } else {
            let id = p.take(&mut l).unwrap();
            if mode == 1 {
                p.retain(id);
            }
            p.finish(&mut l);
            if mode == 1 {
                assert_eq!(seen.get(), 0);
                p.release(id);
            }
        }
        assert_eq!(seen.get(), 1);
        assert!(p.idle());
    }
}
