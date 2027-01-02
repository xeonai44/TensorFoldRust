//! A tier frees frames only when the pool makes their pages reusable,
//! including after delayed readers finish.
//!
//! Port of `zig/src/core/kv_pool_freed_test.zig` (64 lines, 2 walks). The
//! freed hook is a boxed closure here, not a vtable context; the second
//! walk now runs over the ported `kv_tier::Tier` and `kv_pool_retire`.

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

/// Upstream: `kv_pool_freed_test.zig:41  test "pool freed hook: a retired
/// pinned frame survives until its reader settles"`.
#[test]
fn pool_freed_hook_a_retired_pinned_frame_survives_until_its_reader_settles() {
    use tensorfold_core::kv_pool_retire as retirement;
    use tensorfold_core::kv_tier::{Lease as TierLease, Ticket, Tier};

    let host = vec![0u8; 64];
    let mut tier = Tier::init(host, 1, 64).unwrap();
    let mut l = TierLease::default();
    tier.reserve(&mut l, 1, 1).unwrap();
    tier.cover(&mut l, 1, None).unwrap();
    let id = l.pages.ids[0];
    let fill = tier.pin(&mut l, id).unwrap();
    let ticket: Ticket = Ticket {
        frame: fill.frame,
        generation: fill.generation,
    };
    retirement::retire(&mut tier.pool, &mut l.pages, 0, 7);
    assert!(tier.valid(id, ticket));
    assert_eq!(tier.nfree(), 0);
    retirement::settle(&mut tier.pool, 6).unwrap();
    assert!(tier.valid(id, ticket));
    tier.unpin(&mut l, id).unwrap();
    retirement::settle(&mut tier.pool, 7).unwrap();
    assert!(!tier.valid(id, ticket));
    assert_eq!(tier.nfree(), 1);
    retirement::settle(&mut tier.pool, 7).unwrap();
    assert_eq!(tier.nfree(), 1);
    tier.deinit();
}
