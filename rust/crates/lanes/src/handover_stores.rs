//! #2349: each scope's own RAM prompt store, carved from the shared one.
//! Engine thread only; a job holds a reference.
//!
//! Port of `zig/src/core/handover_stores.zig` (186 lines). Upstream's
//! allocator and raw `*Slot`/`*Store` pointers become owned boxes and slot
//! indices: the store family is cloned into each scope (so `F: Clone` is
//! needed where a scope opens), `Stores::slots` owns every `Slot`, and a
//! caller keeps the index `open` returns for the slot's lifetime. The module
//! stays engine-thread state, never shared across threads, exactly as
//! upstream's comment says.

use crate::prompt_cache::{Snapshots, Store};

/// Scopes at once, each with this many of the shared store's states and this
/// share of its bytes.
/// Upstream: `handover_stores.zig:7-9`.
pub const MAX_SCOPES: usize = 4;
pub const STATES_EACH: usize = 2;
pub const BUDGET_SHARE: u64 = 8;

/// The two refusals opening a scope store can give.
/// Upstream: `error.HandoverScope` and `error.HandoverScopes`
/// (`handover_stores.zig:36`, `:40`, `:42`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// Scope 0 is the shared store, never a scope of its own.
    HandoverScope,
    /// No room for another scope store, or the shared states cannot spare
    /// the scope's share.
    HandoverScopes,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::HandoverScope => f.write_str("HandoverScope"),
            Error::HandoverScopes => f.write_str("HandoverScopes"),
        }
    }
}

impl std::error::Error for Error {}

/// One scope's store and the job reference counter that keeps a dropped
/// scope alive until its last job ends.
/// Upstream: `Slot` (`handover_stores.zig:11-23`).
pub struct Slot<F: Snapshots> {
    pub scope: u64,
    pub store: Box<Store<F>>,
    pub refs: u32,
    pub dropped: bool,
    /// Its state came from a bundle: an empty store means the handover is
    /// gone, not a new session.
    pub imported: bool,
    /// A restore of its state failed: every later request fails, none
    /// prefills in its place.
    pub lost: bool,
}

impl<F: Snapshots> Slot<F> {
    /// Whether a request in this scope must fail rather than prefill: its
    /// handed-over state is gone.
    /// Upstream: `handover_stores.zig:20  Slot.gone`.
    pub fn gone(&self) -> bool {
        self.lost || (self.imported && self.store.entries().is_empty())
    }
}

/// Every live (or dropped-but-borrowed) scope store.
/// Upstream: `Stores` (`handover_stores.zig:25-102`).
pub struct Stores<F: Snapshots> {
    pub slots: Vec<Box<Slot<F>>>,
}

impl<F: Snapshots> Default for Stores<F> {
    fn default() -> Self {
        Stores { slots: Vec::new() }
    }
}

impl<F: Snapshots> Stores<F> {
    /// An empty store list (upstream `Stores = .{}`).
    pub fn new() -> Stores<F> {
        Stores::default()
    }

    /// Index of the live store of `scope`, if it has one. A dropped scope
    /// waiting for its last job is not live.
    /// Upstream: `handover_stores.zig:29  Stores.find`.
    pub fn find_index(&self, scope: u64) -> Option<usize> {
        self.slots
            .iter()
            .position(|x| x.scope == scope && !x.dropped)
    }

    /// The live store of `scope`, if it has one.
    /// Upstream: `handover_stores.zig:29  Stores.find`.
    pub fn find(&self, scope: u64) -> Option<&Slot<F>> {
        self.slots.iter().find(|x| x.scope == scope && !x.dropped).map(|x| &**x)
    }

    /// The live store of `scope`, mutable.
    pub fn find_mut(&mut self, scope: u64) -> Option<&mut Slot<F>> {
        self.slots
            .iter_mut()
            .find(|x| x.scope == scope && !x.dropped)
            .map(|x| &mut **x)
    }

    /// `scope`'s store, made the first time: shared family and rules, no
    /// disk; states and bytes taken from `shared`. Returns the slot's index
    /// in `slots`.
    /// Upstream: `handover_stores.zig:35  Stores.open`.
    pub fn open(&mut self, shared: &mut Store<F>, scope: u64) -> Result<usize, Error>
    where
        F: Clone,
    {
        if scope == 0 {
            return Err(Error::HandoverScope);
        }
        if let Some(i) = self.find_index(scope) {
            return Ok(i);
        }
        let live = self.slots.iter().filter(|x| !x.dropped).count();
        if live >= MAX_SCOPES {
            return Err(Error::HandoverScopes);
        }
        let bounded = shared.most != usize::MAX;
        if bounded && shared.most <= STATES_EACH {
            return Err(Error::HandoverScopes);
        }
        let bytes = shared.budget / BUDGET_SHARE;
        let mut store = Store::new(shared.family.clone(), shared.rules, bytes);
        if bounded {
            store.most = STATES_EACH;
        }
        let slot = Box::new(Slot {
            scope,
            store: Box::new(store),
            refs: 0,
            dropped: false,
            imported: false,
            lost: false,
        });
        self.slots.push(slot);
        let index = self.slots.len() - 1;
        shared.budget -= bytes;
        if bounded {
            shared.most -= STATES_EACH;
        }
        fit(shared);
        Ok(index)
    }

    /// A job takes a reference to the slot, so a later drop waits for it.
    /// Upstream: `handover_stores.zig:58  Stores.acquire`.
    pub fn acquire(x: &mut Slot<F>) {
        x.refs += 1;
    }

    /// A job done with slot `slot`: a dropped scope's store goes with its
    /// last job.
    /// Upstream: `handover_stores.zig:63  Stores.release`.
    pub fn release(&mut self, shared: &mut Store<F>, slot: usize) {
        debug_assert!(self.slots[slot].refs > 0, "release of a slot no job holds");
        self.slots[slot].refs -= 1;
        if self.slots[slot].refs == 0 && self.slots[slot].dropped {
            self.free(shared, slot);
        }
    }

    /// Forget `scope` (expired or deleted): its store now, or when its last
    /// job ends.
    /// Upstream: `handover_stores.zig:69  Stores.drop`.
    pub fn drop(&mut self, shared: &mut Store<F>, scope: u64) {
        let Some(i) = self.find_index(scope) else {
            return;
        };
        self.slots[i].dropped = true;
        if self.slots[i].refs == 0 {
            self.free(shared, i);
        }
    }

    /// Free every slot, returning each bounded scope's bytes and states to
    /// `shared` when it is given. A second deinit finds nothing.
    /// Upstream: `handover_stores.zig:75  Stores.deinit`.
    pub fn deinit(&mut self, mut shared: Option<&mut Store<F>>) {
        while let Some(mut x) = self.slots.pop() {
            let bytes = x.store.budget;
            let bounded = x.store.most != usize::MAX;
            close_store(&mut x.store);
            if let Some(sh) = shared.as_deref_mut() {
                sh.budget += bytes;
                if bounded {
                    sh.most += STATES_EACH;
                }
            }
        }
        self.slots.clear();
    }

    /// Free the slot at `slot` and give its carved budget and states back to
    /// `shared`. The scope's states are dropped through the family first.
    /// Upstream: `handover_stores.zig:89  Stores.free`.
    pub fn free(&mut self, shared: &mut Store<F>, slot: usize) {
        let mut x = self.slots.remove(slot);
        let bytes = x.store.budget;
        let bounded = x.store.most != usize::MAX;
        close_store(&mut x.store);
        drop(x);
        shared.budget += bytes;
        if bounded {
            shared.most += STATES_EACH;
        }
    }
}

/// The shared store's own entries evicted until they fit its shrunken states
/// and bytes.
/// Upstream: `handover_stores.zig:105  fn fit`.
pub fn fit<F: Snapshots>(shared: &mut Store<F>) {
    while shared.held > shared.budget || shared.entries.len() > shared.most {
        let Some(i) = shared.victim_but(None, &[], 0) else {
            return;
        };
        shared.remove(i);
        shared.counts.evicted += 1;
    }
}

/// The port's `Store::deinit` counterpart: drop every state through the
/// family (upstream `prompt_cache.zig:170  Store.deinit` frees every entry
/// regardless of borrowers; `clear` reclaims expired entries only, so an
/// outstanding lookup's borrower count is cleared first).
fn close_store<F: Snapshots>(store: &mut Store<F>) {
    for e in &mut store.entries {
        e.borrowers = 0;
    }
    store.clear();
}

#[cfg(test)]
mod tests {
    //! Upstream's three walks (`handover_stores.zig:128-186`) and the port's
    //! `fit` walk over a family that never saves or restores, matching
    //! upstream's `noBytes`/`noSave`/`noRestore`/`noDrop` (`:115-126`).

    use super::*;
    use crate::prompt_cache::{Plan, Rules, Saved, StoreError};
    use crate::prompt_cache_fake::Fake;

    /// The test-only family upstream spells as four free no-op functions.
    /// Upstream: `handover_stores.zig:115-126`.
    #[derive(Clone)]
    struct NoSnaps;

    impl Snapshots for NoSnaps {
        fn bytes(&self, _at: u32) -> u64 {
            0
        }
        fn save(
            &mut self,
            _owner: *mut core::ffi::c_void,
            _at: u32,
        ) -> Result<Saved, StoreError> {
            Err(StoreError::CopyFailed)
        }
        fn restore(
            &mut self,
            _owner: *mut core::ffi::c_void,
            _saved: &Saved,
        ) -> Result<(), StoreError> {
            Err(StoreError::CopyFailed)
        }
        fn drop_saved(&mut self, _saved: Saved) {}
        fn saved_ptr(_saved: &Saved) -> *mut core::ffi::c_void {
            std::ptr::null_mut()
        }
    }

    /// Upstream: "scopes carve their states and bytes out of the shared store
    /// and give them back" (`handover_stores.zig:128`).
    #[test]
    fn scopes_carve_their_states_and_bytes_out_of_the_shared_store_and_give_them_back() {
        let mut shared = Store::new(NoSnaps, Rules::default(), 800);
        shared.most = 16;
        let mut s: Stores<NoSnaps> = Stores::new();
        assert_eq!(s.open(&mut shared, 0), Err(Error::HandoverScope));
        let a = s.open(&mut shared, 7).unwrap();
        assert_eq!(100, s.slots[a].store.budget());
        assert_eq!(STATES_EACH, s.slots[a].store.most);
        assert!(s.slots[a].store.disk.is_none());
        assert_eq!(700, shared.budget);
        assert_eq!(16 - STATES_EACH, shared.most);
        assert_eq!(a, s.open(&mut shared, 7).unwrap());
        assert!(s.find(8).is_none());
        Stores::acquire(&mut s.slots[a]);
        s.drop(&mut shared, 7);
        assert!(s.find(7).is_none());
        assert_eq!(700, shared.budget); // still held by its job
        s.release(&mut shared, a);
        assert_eq!(800, shared.budget);
        assert_eq!(16, shared.most);
        s.deinit(Some(&mut shared));
        // A second deinit finds nothing (upstream `:86`).
        s.deinit(Some(&mut shared));
        assert_eq!(800, shared.budget);
        assert_eq!(16, shared.most);
    }

    /// Upstream: "scopes are bounded" (`handover_stores.zig:154`).
    #[test]
    fn scopes_are_bounded() {
        let mut shared = Store::new(NoSnaps, Rules::default(), 1 << 20);
        shared.most = 64;
        let mut s: Stores<NoSnaps> = Stores::new();
        for i in 1..=MAX_SCOPES as u64 {
            s.open(&mut shared, i).unwrap();
        }
        assert_eq!(s.open(&mut shared, 99), Err(Error::HandoverScopes));
        s.drop(&mut shared, 1);
        s.open(&mut shared, 99).unwrap();
        s.deinit(Some(&mut shared));
        assert_eq!(1 << 20, shared.budget);
        assert_eq!(64, shared.most);

        let mut small = Store::new(NoSnaps, Rules::default(), 1000);
        small.most = STATES_EACH;
        let mut t: Stores<NoSnaps> = Stores::new();
        assert_eq!(t.open(&mut small, 1), Err(Error::HandoverScopes));
        t.deinit(Some(&mut small));
    }

    /// Upstream: "a lost scope is gone even while a shorter state remains"
    /// (`handover_stores.zig:174`).
    #[test]
    fn a_lost_scope_is_gone_even_while_a_shorter_state_remains() {
        let mut shared = Store::new(NoSnaps, Rules::default(), 800);
        shared.most = 16;
        let mut s: Stores<NoSnaps> = Stores::new();
        let a = s.open(&mut shared, 7).unwrap();
        assert!(!s.slots[a].gone());
        s.slots[a].lost = true;
        assert!(s.slots[a].gone());
        s.deinit(Some(&mut shared));
    }

    /// The port's walk over `fit` (`handover_stores.zig:105`): shared entries
    /// leave through the policy victim until they fit the shrunken budget
    /// and states.
    #[test]
    fn fit_evicts_shared_entries_until_budget_and_most_hold() {
        let fake = Fake::default();
        let mut shared = Store::new(
            fake.clone(),
            Rules {
                min_prompt: 0,
                ..Rules::default()
            },
            1 << 20,
        );
        let words: Vec<u32> = (1..=40).collect();
        for at in [4u32, 8, 12, 16] {
            let mut f = fake.clone();
            f.pass(&mut shared, &words[..at as usize], &Plan::default());
            assert!(shared.keep_born(
                &words[..at as usize],
                at,
                at,
                std::ptr::null_mut(),
                &[],
                &[],
            ));
        }
        assert_eq!(4, shared.entries.len());
        assert!(shared.held > 200);
        shared.budget = 200;
        shared.most = 2;
        fit(&mut shared);
        assert!(shared.held <= shared.budget);
        assert!(shared.entries.len() <= shared.most);
        assert!(shared.counts.evicted >= 2);
    }
}
