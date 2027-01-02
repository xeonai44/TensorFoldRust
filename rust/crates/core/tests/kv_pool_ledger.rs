//! A pool counted in a kv_ledger.Ledger (#1943): it admits exactly what it
//! admitted alone, and shares the bytes.
//!
//! Port of `zig/src/core/kv_pool_ledger_test.zig` (148 lines, 2 walks). The
//! pool's gate and the ledger's view are wired safely through the port's
//! `Ledger::counted` (shared pool counts snapshot + published ledger mirror)
//! instead of upstream's raw `*Pool`/`*Ledger` contexts; the detach still
//! clears the pool's gate (`pool.ledger_attached()` mirrors `pool.ledger ==
//! null`). Labelled adaptations: the store's reclaim callback records
//! released ids through `Reclaim::call_releasing` and models the pool counts
//! in a snapshot (it cannot borrow the pool inside its own promise); owned
//! `Vec`s replace the Zig allocators.

use std::cell::RefCell;
use std::rc::Rc;

use tensorfold_core::contract::zig_random::Random;
use tensorfold_core::kv_ledger::{Lease as BytesLease, Ledger};
use tensorfold_core::kv_pool::{Lease, Pool};
use tensorfold_core::kv_reclaim::Reclaim;

/// Upstream: `kv_pool_ledger_test.zig:30  const Store`.
#[derive(Default)]
struct Store {
    held: Vec<u32>,
    asked: Vec<usize>,
    refs: Vec<u32>,
    available: usize,
}

struct StoreHook {
    store: Rc<RefCell<Store>>,
}

impl Reclaim for StoreHook {
    fn call(&mut self, want: usize) -> bool {
        let mut release = Vec::new();
        self.call_releasing(want, &mut release)
    }

    fn call_releasing(&mut self, want: usize, release: &mut Vec<u32>) -> bool {
        let mut s = self.store.borrow_mut();
        s.asked.push(want);
        while s.available < want && !s.held.is_empty() {
            let id = s.held.remove(0);
            release.push(id);
            if let Some(r) = s.refs.get_mut(id as usize) {
                *r = r.saturating_sub(1);
            }
            if s.refs.get(id as usize).copied().unwrap_or(0) == 0 {
                s.available += 1;
            }
        }
        s.available >= want
    }
}

fn refresh(pool: &Pool, store: &Rc<RefCell<Store>>) {
    let mut s = store.borrow_mut();
    s.refs.clone_from(&pool.refs);
    s.available = pool.available();
}

/// Upstream: `kv_pool_ledger_test.zig:48  const Side`.
struct Side {
    pool: Pool,
    store: Rc<RefCell<Store>>,
    leases: [Lease; 4],
}

impl Side {
    /// Upstream: `kv_pool_ledger_test.zig:53  fn init`.
    fn init(pages: usize, page_bytes: u64) -> Side {
        let mut pool = Pool::init(pages, page_bytes);
        let store = Rc::new(RefCell::new(Store::default()));
        pool.join_reclaim(Box::new(StoreHook {
            store: Rc::clone(&store),
        }))
        .expect("the store joins");
        Side {
            pool,
            store,
            leases: std::array::from_fn(|_| Lease::default()),
        }
    }

    /// Upstream: `kv_pool_ledger_test.zig:59  fn deinit`.
    fn deinit(&mut self) {
        for l in &mut self.leases {
            self.pool.finish(l);
        }
        let held = std::mem::take(&mut self.store.borrow_mut().held);
        for id in held {
            self.pool.release(id);
        }
    }

    /// Upstream: `kv_pool_ledger_test.zig:67  fn step`.
    fn step(&mut self, op: u8, n: usize, i: usize) -> usize {
        match op {
            0 => {
                refresh(&self.pool, &self.store);
                usize::from(self.pool.promise(&mut self.leases[i], n).is_ok())
            }
            1 => {
                let l = &mut self.leases[i];
                let want = l.ids.len() + l.promised;
                self.pool.cover(l, want, None).expect("cover");
                if let Some(&id) = l.ids.first() {
                    self.pool.retain(id);
                    self.store.borrow_mut().held.push(id);
                }
                want
            }
            2 => {
                self.pool.finish(&mut self.leases[i]);
                0
            }
            3 => {
                let k = n.min(3);
                let mut ids = [0u32; 3];
                refresh(&self.pool, &self.store);
                if !self.pool.hold(&mut ids[..k]) {
                    return 0;
                }
                self.store.borrow_mut().held.extend_from_slice(&ids[..k]);
                1
            }
            _ => usize::from(self.pool.fits(n)),
        }
    }
}

/// Upstream: `kv_pool_ledger_test.zig:96  fn walk`.
fn walk(page_bytes: u64) {
    let mut alone = Side::init(24, page_bytes);
    let mut both = Side::init(24, page_bytes);
    let mut ledger = Ledger::counted(&mut both.pool, None);
    let mut rng = Random::new(1943);
    for _ in 0..4000 {
        let op = rng.uint_less_than_u8(5);
        let n = rng.uint_less_than_usize(30);
        let i = rng.uint_less_than_usize(4);
        assert_eq!(alone.step(op, n, i), both.step(op, n, i));
        assert_eq!(alone.pool.census(), both.pool.census());
        for k in 0..30 {
            assert_eq!(alone.pool.fits(k), both.pool.fits(k));
        }
    }
    assert_eq!(alone.store.borrow().asked, both.store.borrow().asked); // the same reclaims
    assert!(alone.store.borrow().asked.len() > 10 && ledger.idle());
    ledger.detach();
    assert!(!both.pool.ledger_attached());
    assert_eq!(both.pool.host_id(), None);
    alone.deinit();
    both.deinit();
}

/// Upstream: `kv_pool_ledger_test.zig:121  test "kv ledger over a pool: a walk
/// of promises, takes, holds and reclaims admits exactly what the pool alone
/// did"`.
#[test]
fn kv_ledger_over_a_pool_a_walk_of_promises_takes_holds_and_reclaims_admits_exactly_what_the_pool_alone_did()
 {
    walk(4096);
    walk(0); // pages of no bytes count one byte each, so the ledger still counts them
}

/// Upstream: `kv_pool_ledger_test.zig:126  test "kv ledger over a pool: the
/// pool's pages are a sub-count of its bytes, which leases beside them share"`.
#[test]
fn kv_ledger_over_a_pool_the_pools_pages_are_a_sub_count_of_its_bytes_which_leases_beside_them_share()
 {
    let mut p = Pool::init(8, 100);
    let mut l = Ledger::counted(&mut p, None);
    assert_eq!(800, l.total);
    let mut a = Lease::default();
    p.promise(&mut a, 3).unwrap();
    assert_eq!(500, l.free()); // promised pages count as soon as they are promised
    p.cover(&mut a, 2, None).unwrap();
    assert_eq!(500, l.free()); // taking them changes nothing in the ledger
    let mut bytes = BytesLease::default();
    l.promise(&mut bytes, 250).unwrap(); // an unpaged lease beside the pool: three pages' worth are left, not five
    assert!(p.fits(2) && !p.fits(3));
    assert!(p.promise(&mut a, 3).is_err()); // error.LaneMemory
    assert!(!l.fits(251));
    l.finish(&mut bytes);
    p.promise(&mut a, 5).unwrap();
    assert_eq!(0, l.free());
    p.finish(&mut a);
    assert!(p.idle() && l.idle() && l.free() == l.total);
    l.detach();
    assert!(!p.ledger_attached());
}
