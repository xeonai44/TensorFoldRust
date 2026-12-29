//! A pool's reclaim chain: the stores on one load's pool, asked in the
//! order they joined until enough pages are free.
//!
//! Port of `zig/src/core/kv_reclaim.zig` (38 lines).

/// One store's eviction: free its idle pages until `want` are available
/// (true: they are) (upstream kv_reclaim.zig:5 Reclaim; the fn pointer +
/// ctx become the trait).
pub trait Reclaim {
    fn call(&mut self, want: usize) -> bool;

    /// Reclaim pages a store holds in the pool, naming their ids in `release`
    /// for the pool to give back after the call. Upstream's ctx carries the
    /// pool pointer and releases directly; the queue keeps that borrow safe.
    fn call_releasing(&mut self, want: usize, _release: &mut Vec<u32>) -> bool {
        self.call(want)
    }

    /// The store's identity for the chain's repeat check; `None` opts out of
    /// duplicate detection. Upstream compares the ctx pointers
    /// (`kv_reclaim.zig:20 join`).
    fn identity(&self) -> Option<usize> {
        None
    }
}

/// Stores one pool asks at most: a family's prompt store today, room for a
/// drafter's and a second family's (upstream kv_reclaim.zig:12 most).
pub const MOST: usize = 4;

/// The stores in the order they joined; a promise or a hold asks them in
/// that order (upstream kv_reclaim.zig:15 Chain).
#[derive(Default)]
pub struct Chain {
    at: Vec<Box<dyn Reclaim>>,
}

/// The chain's refusals (upstream's set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChainError {
    Joined,
    ChainFull,
}

impl std::fmt::Display for ChainError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            ChainError::Joined => "Joined",
            ChainError::ChainFull => "ChainFull",
        })
    }
}

impl std::error::Error for ChainError {}

impl Chain {
    /// The joined stores in order.
    pub fn hooks(&self) -> &[Box<dyn Reclaim>] {
        &self.at
    }

    /// `r` joins last; a store already in the chain, or one past `MOST`,
    /// is refused. The port tells a repeat by the store's own identity:
    /// the caller passes its key with the store (upstream compares the
    /// ctx pointers).
    pub fn join(&mut self, r: Box<dyn Reclaim>) -> Result<(), ChainError> {
        if let Some(key) = r.identity()
            && self.at.iter().any(|h| h.identity() == Some(key))
        {
            return Err(ChainError::Joined);
        }
        if self.at.len() == MOST {
            return Err(ChainError::ChainFull);
        }
        self.at.push(r);
        Ok(())
    }

    /// The store at index `i` leaves and the rest keep their order
    /// (upstream kv_reclaim.zig:30 leave).
    pub fn leave(&mut self, i: usize) {
        if i < self.at.len() {
            self.at.remove(i);
        }
    }

    /// Ask each store in order until one frees enough (upstream's walk).
    pub fn reclaim(&mut self, want: usize) -> bool {
        for h in self.at.iter_mut() {
            if h.call(want) {
                return true;
            }
        }
        false
    }

    /// Ask each store in order, collecting the pool pages a store releases.
    pub fn reclaim_releasing(&mut self, want: usize, release: &mut Vec<u32>) -> bool {
        for h in self.at.iter_mut() {
            if h.call_releasing(want, release) {
                return true;
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Store {
        frees: usize,
        asked: usize,
    }

    impl Reclaim for Store {
        fn call(&mut self, want: usize) -> bool {
            self.asked += 1;
            self.frees >= want
        }
    }

    #[test]
    fn the_chain_asks_in_join_order_and_leaves_in_order() {
        // upstream carries no test in the file; the walk pins the chain
        let mut chain = Chain::default();
        chain.join(Box::new(Store { frees: 2, asked: 0 })).unwrap();
        chain.join(Box::new(Store { frees: 8, asked: 0 })).unwrap();
        assert!(chain.reclaim(8));
        // the first store was asked and refused before the second freed
        assert_eq!(chain.hooks().len(), 2);
        chain.leave(0);
        assert_eq!(chain.hooks().len(), 1);
        for _ in 0..3 {
            chain.join(Box::new(Store { frees: 1, asked: 0 })).unwrap();
        }
        assert_eq!(
            chain.join(Box::new(Store { frees: 1, asked: 0 })).err(),
            Some(ChainError::ChainFull)
        );
    }

    /// Mirrors `kv_reclaim_test.zig` (4 pool-backed walks): stores on one
    /// pool asked in join order until enough pages are free.
    mod pool_walks {
        use crate::kv_pool::{Lease, Pool};
        use crate::kv_reclaim::{ChainError, Reclaim};
        use std::cell::{Cell, RefCell};
        use std::rc::Rc;

        #[derive(Default)]
        struct Log {
            names: Vec<u8>,
            wants: Vec<usize>,
        }

        impl Log {
            fn add(&mut self, name: u8, want: usize) {
                self.names.push(name);
                self.wants.push(want);
            }
        }

        #[derive(Default)]
        struct StoreState {
            kept: RefCell<Vec<u32>>,
        }

        /// A store holding pages of the pool; asked, it names up to `step`
        /// of them for release and logs its name and the want it saw.
        struct PoolStore {
            name: u8,
            step: usize,
            log: Rc<RefCell<Log>>,
            st: Rc<StoreState>,
            /// Pages held by every store on the pool (the test's mirror of
            /// what pool.available would read after this call's releases,
            /// since the pool owns the chain holding this store).
            held: Rc<Cell<usize>>,
            total: usize,
        }

        fn fill(p: &mut Pool, st: &StoreState, held: &Cell<usize>, n: usize) {
            let mut ids = vec![0u32; n];
            assert!(p.hold(&mut ids));
            st.kept.borrow_mut().extend(ids);
            held.set(held.get() + n);
        }

        fn release_kept(p: &mut Pool, st: &StoreState, held: &Cell<usize>) {
            for id in st.kept.borrow_mut().drain(..) {
                p.release(id);
                held.set(held.get() - 1);
            }
        }

        fn hook(
            name: u8,
            step: usize,
            log: &Rc<RefCell<Log>>,
            st: &Rc<StoreState>,
            held: &Rc<Cell<usize>>,
            total: usize,
        ) -> Box<dyn Reclaim> {
            Box::new(PoolStore {
                name,
                step,
                log: log.clone(),
                st: st.clone(),
                held: held.clone(),
                total,
            })
        }

        impl Reclaim for PoolStore {
            fn call(&mut self, want: usize) -> bool {
                self.call_releasing(want, &mut Vec::new())
            }

            fn call_releasing(&mut self, want: usize, release: &mut Vec<u32>) -> bool {
                self.log.borrow_mut().add(self.name, want);
                let mut kept = self.st.kept.borrow_mut();
                for _ in 0..self.step.min(kept.len()) {
                    let id = kept.pop().expect("a kept page");
                    release.push(id);
                    self.held.set(self.held.get() - 1);
                }
                // pool.available() after this call's releases
                self.total - self.held.get() >= want
            }

            fn identity(&self) -> Option<usize> {
                Some(self.name as usize)
            }
        }

        /// Upstream `kv_reclaim_test.zig:50`.
        #[test]
        fn a_promise_asks_the_stores_in_join_order_each_with_the_pages_still_wanted() {
            let mut p = Pool::init(6, 1);
            let log = Rc::new(RefCell::new(Log::default()));
            let held = Rc::new(Cell::new(0usize));
            let (sa, sb, sc) = (
                Rc::new(StoreState::default()),
                Rc::new(StoreState::default()),
                Rc::new(StoreState::default()),
            );
            fill(&mut p, &sa, &held, 2);
            fill(&mut p, &sb, &held, 2);
            fill(&mut p, &sc, &held, 2);
            p.join_reclaim(hook(b'c', 2, &log, &sc, &held, 6)).unwrap();
            p.join_reclaim(hook(b'a', 1, &log, &sa, &held, 6)).unwrap();
            p.join_reclaim(hook(b'b', 1, &log, &sb, &held, 6)).unwrap();
            let mut l = Lease::default();
            p.promise(&mut l, 4).unwrap(); // c frees 2, a 1, b 1: all three asked, in join order
            assert_eq!(log.borrow().names, b"cab".to_vec());
            assert_eq!(log.borrow().wants, vec![4, 4, 4]);
            p.finish(&mut l);
            release_kept(&mut p, &sa, &held);
            release_kept(&mut p, &sb, &held);
            release_kept(&mut p, &sc, &held);
        }

        /// Upstream `kv_reclaim_test.zig:71`.
        #[test]
        fn the_walk_stops_once_enough_pages_are_free_a_later_store_is_never_asked() {
            let mut p = Pool::init(4, 1);
            let log = Rc::new(RefCell::new(Log::default()));
            let held = Rc::new(Cell::new(0usize));
            let (sa, sb) = (
                Rc::new(StoreState::default()),
                Rc::new(StoreState::default()),
            );
            fill(&mut p, &sa, &held, 2);
            fill(&mut p, &sb, &held, 2);
            p.join_reclaim(hook(b'a', 2, &log, &sa, &held, 4)).unwrap();
            p.join_reclaim(hook(b'b', 2, &log, &sb, &held, 4)).unwrap();
            let mut ids = [0u32; 2];
            assert!(p.hold(&mut ids));
            assert_eq!(log.borrow().names, b"a".to_vec());
            debug_assert!(sb.kept.borrow().len() == 2); // b kept its pages
            for id in ids {
                p.release(id);
            }
            release_kept(&mut p, &sa, &held);
            release_kept(&mut p, &sb, &held);
        }

        /// Upstream `kv_reclaim_test.zig:89`.
        #[test]
        fn several_stores_on_one_pool_leave_keeps_order_join_once_and_chain_holds_most() {
            let mut p = Pool::init(8, 1);
            let log = Rc::new(RefCell::new(Log::default()));
            let held = Rc::new(Cell::new(0usize));
            let names = *b"abcd";
            let states: Vec<Rc<StoreState>> = (0..4).map(|_| Rc::new(StoreState::default())).collect();
            for st in &states {
                fill(&mut p, st, &held, 2);
            }
            for (i, &name) in names.iter().enumerate() {
                p.join_reclaim(hook(name, 1, &log, &states[i], &held, 8)).unwrap();
            }
            assert_eq!(
                p.join_reclaim(hook(b'b', 1, &log, &states[1], &held, 8)).err(),
                Some(ChainError::Joined)
            );
            assert_eq!(
                p.join_reclaim(Box::new(Extra)).err(),
                Some(ChainError::ChainFull)
            );
            p.leave_reclaim(1);
            p.leave_reclaim(9); // never joined: nothing changes
            let mut l = Lease::default();
            p.promise(&mut l, 3).unwrap();
            assert_eq!(log.borrow().names, b"acd".to_vec());
            // promised pages are unavailable to the next promise too
            held.set(held.get() + 3);
            p.join_reclaim(hook(b'b', 1, &log, &states[1], &held, 8)).unwrap(); // joins again, last
            p.promise(&mut l, 3).unwrap();
            assert_eq!(log.borrow().names, b"acdacd".to_vec());
            p.finish(&mut l);
            for st in &states {
                release_kept(&mut p, st, &held);
            }
        }

        struct Extra;

        impl Reclaim for Extra {
            fn call(&mut self, _want: usize) -> bool {
                false
            }
        }

        /// Upstream `kv_reclaim_test.zig:112`.
        #[test]
        fn one_store_is_asked_as_the_single_hook_was_once_with_the_want_and_short_fails() {
            let mut p = Pool::init(4, 1);
            let log = Rc::new(RefCell::new(Log::default()));
            let held = Rc::new(Cell::new(0usize));
            let sa = Rc::new(StoreState::default());
            fill(&mut p, &sa, &held, 3);
            p.join_reclaim(hook(b'a', 1, &log, &sa, &held, 4)).unwrap();
            let mut l = Lease::default();
            p.promise(&mut l, 1).unwrap(); // one page free: nothing asked
            assert_eq!(log.borrow().names.len(), 0);
            held.set(held.get() + 1); // the promise keeps that page out of available
            assert!(p.promise(&mut l, 3).is_err()); // asked once for 3, frees 1, still short
            assert_eq!(log.borrow().names, b"a".to_vec());
            assert_eq!(log.borrow().wants, vec![3]);
            p.promise(&mut l, 1).unwrap();
            assert_eq!(log.borrow().names.len(), 1); // it fit without the store
            p.finish(&mut l);
            release_kept(&mut p, &sa, &held);
        }
    }
}
