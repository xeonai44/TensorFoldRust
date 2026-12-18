//! The pool's change notice: once per outermost change, after nested calls
//! and rollbacks, with counts that add up.
//!
//! Port of `zig/src/core/kv_pool_notify_test.zig` (69 lines). The notice is a
//! boxed closure over shared counters (upstream's vtable context), and the
//! failing page table is a [`Table`] impl.

use std::cell::Cell;
use std::rc::Rc;

use tensorfold_core::kv_pool::{Lease, Pool, Table};

/// What the notice saw: calls, and how many had counts that did not add up.
#[derive(Clone, Default)]
struct Seen {
    calls: Rc<Cell<usize>>,
    bad: Rc<Cell<usize>>,
}

impl Seen {
    /// Install the notice on the pool.
    ///
    /// Upstream: `kv_pool_notify_test.zig:17  fn on`.
    fn on(&self, p: &mut Pool) {
        let calls = Rc::clone(&self.calls);
        let bad = Rc::clone(&self.bad);
        p.notify = Some(Box::new(move |p: &Pool| {
            calls.set(calls.get() + 1);
            let taken = p.total() - p.nfree;
            if p.available() + p.promised + taken != p.total() || p.depth != 0 {
                bad.set(bad.get() + 1);
            }
        }));
    }

    /// One notice, with consistent counts, since the last check.
    ///
    /// Upstream: `kv_pool_notify_test.zig:18  fn expectOnce`.
    fn expect_once(&self) {
        assert_eq!(self.calls.get(), 1);
        assert_eq!(self.bad.get(), 0);
        self.calls.set(0);
    }
}

/// Upstream: `kv_pool_notify_test.zig:24  test "each public change notifies
/// once, nested ones included"`.
#[test]
fn each_public_change_notifies_once_nested_ones_included() {
    let mut p = Pool::init(16, 64);
    let seen = Seen::default();
    seen.on(&mut p);
    let mut l = Lease::default();
    p.promise(&mut l, 6).unwrap();
    seen.expect_once();
    let id = p.take(&mut l).unwrap();
    seen.expect_once();
    p.cover(&mut l, 4, None).unwrap(); // three more takes inside one cover
    seen.expect_once();
    p.retain(id);
    seen.expect_once();
    p.release(id); // release calls drop
    seen.expect_once();
    let run = p.claim_run(&mut l, 2).unwrap();
    seen.expect_once();
    p.release_run(run, 2);
    seen.expect_once();
    p.finish(&mut l); // finish calls unpromise
    seen.expect_once();
    assert!(p.idle());
}

/// A page table that always refuses.
struct Refuse;

impl Table for Refuse {
    fn write(&mut self, _: &[u32], _: usize) -> Result<(), Box<dyn std::error::Error>> {
        Err("TableFailed".into())
    }
}

/// Upstream: `kv_pool_notify_test.zig:50  test "a failed cover notifies once,
/// after its rollback, with the counts it restored"`.
#[test]
fn a_failed_cover_notifies_once_after_its_rollback_with_the_counts_it_restored() {
    let mut p = Pool::init(8, 64);
    let mut l = Lease::default();
    p.promise(&mut l, 4).unwrap();
    let seen = Seen::default();
    seen.on(&mut p);
    let mut refuse = Refuse;
    assert!(p.cover(&mut l, 3, Some(&mut refuse)).is_err());
    seen.expect_once();
    assert_eq!(p.nfree, 8); // the takes went back to the promise
    assert_eq!(p.promised, 4);
    p.finish(&mut l);
}
