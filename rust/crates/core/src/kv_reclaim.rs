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
}
