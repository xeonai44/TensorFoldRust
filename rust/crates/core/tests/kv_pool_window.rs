//! A lease's retired pages (C5, #2444 P4): no page is reused before its readers
//! are done, and the counts stay exact.
//!
//! Port of `zig/src/core/kv_pool_window_test.zig` (273 lines, 10 walks). Nine
//! walks are mirrored; the FailingAllocator retire sweep at `:225` is excluded
//! because safe Rust cannot inject allocation failures. The store's direct
//! pool release is either done by the test after taking the id, or queued
//! through [`Reclaim::call_releasing`] so the pool gives the page back after
//! the callback returns (upstream's ctx holds a `*Pool`).

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use tensorfold_core::kv_pool::{self as kv, Lease, Pool};
use tensorfold_core::kv_pool_retire as retirement;
use tensorfold_core::kv_reclaim::Reclaim;

/// The change notice's view (kv_pool_window_test.zig:10 Seen).
#[derive(Default)]
struct Seen {
    available: Rc<Cell<usize>>,
    bad: Rc<Cell<usize>>,
}

impl Seen {
    fn on(&self, p: &mut Pool) {
        let available = Rc::clone(&self.available);
        let bad = Rc::clone(&self.bad);
        p.notify = Some(Box::new(move |p: &Pool| {
            available.set(p.available());
            if !exact(p) {
                bad.set(bad.get() + 1);
            }
        }));
    }
}

/// Upstream: `kv_pool_window_test.zig:21  fn exact`.
fn exact(p: &Pool) -> bool {
    let mut free = 0usize;
    let mut leased = 0usize;
    let mut kept = 0usize;
    let mut alone = 0usize;
    for (i, (r, l)) in p.refs.iter().zip(&p.leased).enumerate() {
        free += usize::from(*r == 0 && !retirement::held(p, i));
        leased += usize::from(*l > 0);
        kept += usize::from(r > l);
        alone += usize::from(*r == 1 && *l == 0);
    }
    let r = &p.retired;
    for &id in &r.pending {
        if p.refs[id as usize] != 0 || r.token(id as usize) <= r.settled {
            return false;
        }
    }
    let mut marks = 0usize;
    let mut waits = 0usize;
    for (i, (&t, &id)) in r.tokens.iter().zip(&r.marked).enumerate() {
        marks += usize::from(t != 0);
        waits += usize::from(
            t > r.settled && p.refs[id as usize] == 1 && p.leased[id as usize] == 0,
        );
        let _ = i;
    }
    for (i, &id) in r.marked.iter().enumerate() {
        if r.token(id as usize) == 0 || r.slots.get(&id) != Some(&i) {
            return false;
        }
    }
    if r.slots.len() != r.tokens.len() || r.tokens.len() != r.marked.len() {
        return false;
    }
    if marks != r.marked.len() || waits != retirement::waiting(p) {
        return false;
    }
    if p.nfree < p.promised {
        return false;
    }
    free == p.nfree && leased == p.nleased && kept == p.nkept && alone == p.nreclaimable
}

/// Upstream: `kv_pool_window_test.zig:49  const Store`.
#[derive(Default)]
struct StoreState {
    held: [u32; 4],
    n: usize,
}

impl StoreState {
    fn keep(&mut self, p: &mut Pool, id: u32) {
        p.retain(id);
        self.held[self.n] = id;
        self.n += 1;
    }
    fn pop(&mut self) -> Option<u32> {
        if self.n == 0 {
            return None;
        }
        self.n -= 1;
        Some(self.held[self.n])
    }
}

struct StoreReclaim {
    st: Rc<RefCell<StoreState>>,
}

impl Reclaim for StoreReclaim {
    fn call(&mut self, _want: usize) -> bool {
        false
    }
    fn call_releasing(&mut self, _want: usize, release: &mut Vec<u32>) -> bool {
        match self.st.borrow_mut().pop() {
            Some(id) => {
                release.push(id);
                true
            }
            None => false,
        }
    }
}

/// Upstream: `kv_pool_window_test.zig:67  test "a retired page waits for its
/// readers: counts and notices unchanged until settle, then free and promised again"`.
#[test]
fn a_retired_page_waits_for_its_readers_counts_and_notices_unchanged_until_settle_then_free_and_promised_again() {
    let mut p = Pool::init(1, 64);
    let seen = Seen::default();
    seen.on(&mut p);
    let mut l = Lease::default();
    p.promise(&mut l, 1).unwrap();
    let id = p.take(&mut l).unwrap();
    retirement::retire(&mut p, &mut l, 0, 7);
    assert_eq!(retirement::NONE, l.ids[0]);
    assert_eq!(0, seen.available.get());
    assert_eq!(0, l.promised);
    assert_eq!(1, p.census().pending);
    assert!(!p.idle());
    retirement::settle(&mut p, 6).unwrap();
    assert_eq!(1, p.census().pending);
    retirement::settle(&mut p, 7).unwrap();
    assert_eq!(0, p.census().pending);
    assert_eq!(1, l.promised);
    assert_eq!(id, p.take(&mut l).unwrap());
    assert_eq!(0, seen.bad.get());
    p.finish(&mut l);
    assert!(p.idle());
}

/// Upstream: `kv_pool_window_test.zig:92  test "a retired page the store keeps
/// waits for its token whenever the store lets it go"`.
#[test]
fn a_retired_page_the_store_keeps_waits_for_its_token_whenever_the_store_lets_it_go() {
    let mut p = Pool::init(2, 64);
    let st = Rc::new(RefCell::new(StoreState::default()));
    p.join_reclaim(Box::new(StoreReclaim { st: Rc::clone(&st) })).unwrap();
    let mut l = Lease::default();
    p.promise(&mut l, 2).unwrap();
    let a = p.take(&mut l).unwrap();
    p.take(&mut l).unwrap();
    st.borrow_mut().keep(&mut p, a);
    retirement::retire(&mut p, &mut l, 0, 3);
    assert_eq!(1, p.holders(a));
    // evicted before settle: pending, not free
    let id = st.borrow_mut().pop().unwrap();
    p.release(id);
    assert_eq!(1, p.census().pending);
    assert_eq!(0, p.available());
    retirement::settle(&mut p, 3).unwrap();
    assert_eq!(1, l.promised);
    p.take(&mut l).unwrap();
    // the store holds a retired page through settle: the credit's promise
    // reclaims it, free at once
    let b = l.ids[1];
    st.borrow_mut().keep(&mut p, b);
    retirement::retire(&mut p, &mut l, 1, 4);
    retirement::settle(&mut p, 4).unwrap();
    assert_eq!(1, l.promised);
    assert_eq!(0, p.census().pending);
    p.finish(&mut l);
    assert!(p.idle());
    p.leave_reclaim(0);
}

/// Upstream: `kv_pool_window_test.zig:124  test "a store's page retired and
/// evicted after settle is free at once"`.
#[test]
fn a_stores_page_retired_and_evicted_after_settle_is_free_at_once() {
    let mut p = Pool::init(4, 64);
    let mut l = Lease::default();
    p.promise(&mut l, 1).unwrap();
    let a = p.take(&mut l).unwrap();
    p.retain(a);
    retirement::retire(&mut p, &mut l, 0, 2);
    retirement::settle(&mut p, 2).unwrap();
    p.release(a);
    assert_eq!(0, p.census().pending);
    assert_eq!(4, p.nfree);
    p.finish(&mut l);
    assert!(p.idle());
}

/// Upstream: `kv_pool_window_test.zig:140  test "no take, run or aligned run
/// gets a pending page"`.
#[test]
fn no_take_run_or_aligned_run_gets_a_pending_page() {
    let mut p = Pool::init(4, 64);
    let mut l = Lease::default();
    p.promise(&mut l, 4).unwrap();
    p.cover(&mut l, 4, None).unwrap();
    retirement::retire(&mut p, &mut l, 1, 9);
    let mut m = Lease::default();
    p.trim(&mut l, 1);
    p.unpromise(&mut l);
    p.promise(&mut m, 2).unwrap();
    assert_eq!(Some(2), p.find_run(2));
    assert_eq!(Some(2), p.find_aligned(2, 2));
    assert_eq!(None, p.find_run(3));
    assert_eq!(None, p.find_aligned(3, 1));
    p.cover_run(&mut m, 2, 2, None).unwrap();
    for id in &m.ids {
        assert_ne!(*id, 1);
    }
    retirement::settle(&mut p, 9).unwrap();
    assert_eq!(1, p.nfree);
    p.finish(&mut m);
    p.finish(&mut l);
    assert!(p.idle());
}

/// Upstream: `kv_pool_window_test.zig:164  test "a store page with readers
/// pending is not reclaimable capacity; it is once they settle"`.
#[test]
fn a_store_page_with_readers_pending_is_not_reclaimable_capacity_it_is_once_they_settle() {
    let mut p = Pool::init(1, 64);
    let mut l = Lease::default();
    p.promise(&mut l, 1).unwrap();
    let a = p.take(&mut l).unwrap();
    p.retain(a);
    retirement::retire(&mut p, &mut l, 0, 7);
    p.finish(&mut l);
    assert_eq!(0, p.reclaimable());
    assert!(!p.fits(1));
    retirement::settle(&mut p, 7).unwrap();
    assert_eq!(1, p.reclaimable());
    assert!(p.fits(1));
    p.release(a);
    assert!(p.idle());
}

/// Upstream: `kv_pool_window_test.zig:182  test "a settle that cannot grant a
/// credit fails and grants it on a later settle, once"`.
#[test]
fn a_settle_that_cannot_grant_a_credit_fails_and_grants_it_on_a_later_settle_once() {
    let mut p = Pool::init(2, 64);
    let seen = Seen::default();
    seen.on(&mut p);
    let mut l = Lease::default();
    let mut other = Lease::default();
    p.promise(&mut l, 2).unwrap();
    let a = p.take(&mut l).unwrap();
    p.take(&mut l).unwrap();
    p.retain(a);
    retirement::retire(&mut p, &mut l, 0, 3);
    retirement::retire(&mut p, &mut l, 1, 3);
    assert_eq!(retirement::settle(&mut p, 3), Err(kv::LaneMemory));
    assert_eq!(1, l.promised);
    assert_eq!(1, p.retired.credits.len());
    assert_eq!(retirement::settle(&mut p, 3), Err(kv::LaneMemory));
    assert_eq!(1, l.promised);
    p.release(a);
    retirement::settle(&mut p, 3).unwrap();
    assert_eq!(2, l.promised);
    assert_eq!(p.promise(&mut other, 1), Err(kv::LaneMemory));
    assert_eq!(0, seen.bad.get());
    p.finish(&mut l);
    assert!(p.idle());
}

/// Upstream: `kv_pool_window_test.zig:209  test "a share into an empty entry
/// takes the store's page with nothing to give back"`.
#[test]
fn a_share_into_an_empty_entry_takes_the_stores_page_with_nothing_to_give_back() {
    let mut p = Pool::init(2, 64);
    let mut held = [0u32; 1];
    assert!(p.hold(&mut held));
    let mut l = Lease::default();
    retirement::skip(&mut l, 1);
    p.share(&mut l, 0, held[0]);
    assert_eq!(held[0], l.ids[0]);
    assert_eq!(2, p.holders(held[0]));
    assert!(exact(&p));
    p.finish(&mut l);
    p.release(held[0]);
    assert!(p.idle());
}

/// Upstream: `kv_pool_window_test.zig:246  test "skipped entries name no page:
/// a take after them sits at its logical index, and finish passes them by"`.
#[test]
fn skipped_entries_name_no_page_a_take_after_them_sits_at_its_logical_index_and_finish_passes_them_by() {
    let mut p = Pool::init(4, 64);
    let mut l = Lease::default();
    retirement::skip(&mut l, 3);
    p.promise(&mut l, 1).unwrap();
    let id = p.take(&mut l).unwrap();
    assert_eq!(4, l.ids.len());
    assert_eq!(id, l.ids[3]);
    for e in &l.ids[..3] {
        assert_eq!(retirement::NONE, *e);
    }
    p.trim(&mut l, 2);
    assert_eq!(1, l.promised);
    p.finish(&mut l);
    assert!(p.idle());
}

/// Upstream: `kv_pool_window_test.zig:262  test "a lease that ends with credits
/// owed drops them: the pool is idle once its pages settle"`.
#[test]
fn a_lease_that_ends_with_credits_owed_drops_them_the_pool_is_idle_once_its_pages_settle() {
    let mut p = Pool::init(2, 64);
    let mut l = Lease::default();
    p.promise(&mut l, 2).unwrap();
    p.cover(&mut l, 2, None).unwrap();
    retirement::retire(&mut p, &mut l, 0, 5);
    p.finish(&mut l);
    assert!(!p.idle());
    retirement::settle(&mut p, 5).unwrap();
    assert!(p.idle());
}
