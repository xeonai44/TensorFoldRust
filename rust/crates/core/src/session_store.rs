//! The prompt-session store: RAM entries and their NVMe park.
//!
//! Port of `zig/src/sessions/store.zig` (579 lines): this is the types slice;
//! the `Store` follows.

use crate::session_disk::{OwnedBlob, NONE};
use crate::session_pool::Origin;


/// A slot's bounded state (rings, carries, lookback, taps) as the family
/// snapshots it: opaque to the store.
///
/// Upstream: `store.zig:20  pub const Bounded` (a pointer and vtable; the
/// port's trait, its blobs owned as upstream allocates them).
pub trait Bounded {
    /// Its bytes.
    fn nbytes(&self) -> u64;
    /// Host copies of its pieces for a park, owned by the caller.
    fn blobs(&mut self) -> Result<Vec<OwnedBlob>, BoundedError>;
    /// Give its resources back.
    fn release(&mut self);
    /// For split-rank parking; physical residency may differ between ranks.
    fn logical_bytes(&self) -> Option<u64> {
        None
    }
}

/// Why a bounded state gave no blobs.
///
/// Upstream: the vtable's `anyerror`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoundedError(pub String);

impl std::fmt::Display for BoundedError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for BoundedError {}

/// One RAM entry's own state beside the prefix index's.
///
/// Upstream: `store.zig:50  pub const Extra` (its `*Job` is the job's id here,
/// since the jobs module is not ported yet).
pub struct Extra {
    /// RAM: the pool pages it holds, logical [0, npages).
    pub pages: Vec<u32>,
    pub bounded: Option<Box<dyn Bounded>>,
    /// A file with this key is registered on the NVMe tier.
    pub file: bool,
    pub used: u64,
    pub origin: Option<Origin>,
    /// A newer entry of its chain was parked from RAM: writing this one again
    /// is redundant.
    pub covered_by: bool,
    pub kind: u32,
    /// An unsettled park of it: the job's id.
    pub job: Option<u32>,
    pub older: u32,
    pub newer: u32,
}

impl Default for Extra {
    fn default() -> Self {
        Extra {
            pages: Vec::new(),
            bounded: None,
            file: false,
            used: 0,
            origin: None,
            covered_by: false,
            kind: 0,
            job: None,
            older: NONE,
            newer: NONE,
        }
    }
}

/// What the RAM tier and the park policy keep.
///
/// Upstream: `store.zig:34  pub const Policy`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Policy {
    /// Bounded state the RAM tier keeps (least recently used entries go past
    /// it).
    pub ram_bytes: u64,
    /// Idle chats and entry-only pool bytes: None is unlimited; zero retains no
    /// idle residency.
    pub chats: Option<u32>,
    pub resident_bytes: Option<u64>,
    /// Park an evicted chat's older turns too (default: drop them, the leaf's
    /// file covers them).
    pub park_prefixes: bool,
    /// Drop, never write, an entry a newer entry of its chain covers.
    pub skip_covered: bool,
    /// Write a newer turn as a delta on the file its leading pages came from.
    pub delta: bool,
    /// Parks and restores on the tier thread (settled by the plan).
    pub async_io: bool,
}

impl Default for Policy {
    fn default() -> Self {
        Policy {
            ram_bytes: 512 << 20,
            chats: None,
            resident_bytes: None,
            park_prefixes: false,
            skip_covered: true,
            delta: true,
            async_io: false,
        }
    }
}

/// One lookup's hit: the entry's id, whether its pages are in RAM, and its
/// position.
///
/// Upstream: `store.zig:69  pub const Hit`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Hit {
    pub id: u32,
    pub ram: bool,
    pub pos: u64,
}

/// The store's counters.
///
/// Upstream: `store.zig:80  pub const Stats`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub saves: u64,
    pub dups: u64,
    pub hits_ram: u64,
    pub hits_disk: u64,
    pub parks: u64,
    pub delta_parks: u64,
    pub drops: u64,
    pub covered_drops: u64,
    pub chat_evictions: u64,
    pub park_ns: u64,
    pub restore_ns: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The port adds this walk (upstream has none): the policy defaults the
    /// admission relies on and the zeroed counters.
    #[test]
    fn the_policy_defaults_and_counters_pin() {
        let p = Policy::default();
        assert_eq!(p.ram_bytes, 512 << 20);
        assert_eq!(p.chats, None);
        assert_eq!(p.resident_bytes, None);
        assert!(!p.park_prefixes);
        assert!(p.skip_covered && p.delta && !p.async_io);
        assert_eq!(Stats::default(), Stats { saves: 0, dups: 0, hits_ram: 0, hits_disk: 0, parks: 0, delta_parks: 0, drops: 0, covered_drops: 0, chat_evictions: 0, park_ns: 0, restore_ns: 0 });
        assert_eq!(Hit::default(), Hit { id: 0, ram: false, pos: 0 });
    }
    /// The port adds this walk: a bounded state's bytes, owned blobs and
    /// release through the trait, and an entry's chain ends start at none.
    #[test]
    fn a_bounded_state_and_an_entries_defaults() {
        use std::cell::Cell;
        use std::rc::Rc;
        struct Fake {
            released: Rc<Cell<u32>>,
        }
        impl Bounded for Fake {
            fn nbytes(&self) -> u64 {
                12
            }
            fn blobs(&mut self) -> Result<Vec<OwnedBlob>, BoundedError> {
                Ok(vec![OwnedBlob { name: "taps".into(), bytes: vec![1, 2] }])
            }
            fn release(&mut self) {
                self.released.set(self.released.get() + 1);
            }
            fn logical_bytes(&self) -> Option<u64> {
                Some(8)
            }
        }
        let released = Rc::new(Cell::new(0));
        let mut b: Box<dyn Bounded> = Box::new(Fake { released: Rc::clone(&released) });
        assert_eq!(b.nbytes(), 12);
        assert_eq!(b.logical_bytes(), Some(8));
        assert_eq!(b.blobs().unwrap(), [OwnedBlob { name: "taps".into(), bytes: vec![1, 2] }]);
        b.release();
        assert_eq!(released.get(), 1);
        let e = Extra::default();
        assert_eq!((e.job, e.older, e.newer), (None, NONE, NONE));
        assert!(!e.file && e.bounded.is_none() && e.pages.is_empty());
    }

}
