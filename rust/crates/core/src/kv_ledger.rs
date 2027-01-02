//! A byte budget that admitted requests promise from: leases' bytes, and a
//! paged pool's pages as a sub-count.
//!
//! Port of `zig/src/core/kv_ledger.zig` (182 lines).

use crate::kv_pool::{Pool, PoolCounts, PoolLink};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

/// The bytes one holder (an admitted job) has promised past its standing
/// stream, if it is `bound` to one (upstream kv_ledger.zig:5 Lease).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Lease {
    pub bytes: u64,
    pub bound: bool,
}

/// Streams paid for at load each at `each` bytes: a job takes one free
/// (upstream kv_ledger.zig:8 Standing).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Standing {
    pub each: u64,
    pub streams: u32,
}

/// A paged pool's counts in pages, and the bytes a page counts for
/// (upstream kv_ledger.zig:11 Pages).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Pages {
    pub total: usize,
    pub available: usize,
    pub reclaimable: usize,
    pub unit: u64,
}

/// A pool the ledger counts: its counts, and its way back to its own pages
/// (upstream kv_ledger.zig:14 Counted; the fn pointers become the trait).
pub trait CountedPool: Send {
    fn read(&self) -> Pages;
    fn detach(&mut self);
}

/// A paged pool's counts snapshot as the ledger reads them (upstream
/// `ledger.count`'s `Counted` view over a pool).
struct PoolView {
    link: Arc<PoolLink>,
    counts: Arc<PoolCounts>,
}

impl CountedPool for PoolView {
    fn read(&self) -> Pages {
        let (total, available, reclaimable, unit) = self.counts.read();
        Pages {
            total,
            available,
            reclaimable,
            unit,
        }
    }

    fn detach(&mut self) {
        self.link.clear();
    }
}

/// The ledger counters a pool's gate reads without borrowing the ledger
/// across threads. `Ledger` publishes them on every mutation; the gate
/// computes `want` from them and the pool's counts snapshot.
#[derive(Default)]
struct LedgerMirror {
    total: AtomicU64,
    promised: AtomicU64,
    standing_each: AtomicU64,
    standing_streams: AtomicU32,
}

impl LedgerMirror {
    fn publish(&self, l: &Ledger) {
        self.total.store(l.total, Ordering::Release);
        self.promised.store(l.promised, Ordering::Release);
        self.standing_each.store(l.standing.each, Ordering::Release);
        self.standing_streams
            .store(l.standing.streams, Ordering::Release);
    }

    fn want(&self, pages: Pages, n: usize) -> usize {
        let total = self.total.load(Ordering::Acquire);
        let promised = self.promised.load(Ordering::Acquire);
        let each = self.standing_each.load(Ordering::Acquire);
        let streams = self.standing_streams.load(Ordering::Acquire);
        let free = total
            .saturating_sub(each.saturating_mul(u64::from(streams)))
            .saturating_sub(promised)
            .saturating_sub((pages.total - pages.available) as u64 * pages.unit);
        let short = (n as u64).saturating_mul(pages.unit).saturating_sub(free);
        let unit = pages.unit.max(1);
        pages
            .available
            .saturating_add(short.div_ceil(unit) as usize)
    }
}

/// What streams' caches may take at once; the caller serializes every call
/// (upstream kv_ledger.zig:21 Ledger).
#[derive(Default)]
pub struct Ledger {
    pub total: u64,
    /// the leases' bytes, the pool's pages apart
    pub promised: u64,
    /// in `total`, never promised: a job bound to one promises only what it
    /// adds past it
    pub standing: Standing,
    /// the jobs on standing streams now
    pub bound: u32,
    /// a paged family's pool
    pub pool: Option<Box<dyn CountedPool>>,
    /// Mirror of the counters for the pool's gate.
    mirror: Arc<LedgerMirror>,
}

/// The ledger's refusal (upstream's `error.LaneMemory`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LaneMemory;

impl std::fmt::Display for LaneMemory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("LaneMemory")
    }
}

impl std::error::Error for LaneMemory {}

impl Ledger {
    /// A byte ledger with a total and no standing streams.
    pub fn new(total: u64) -> Ledger {
        let l = Ledger {
            total,
            ..Ledger::default()
        };
        l.publish();
        l
    }

    fn publish(&self) {
        self.mirror.publish(self);
    }

    /// Set the standing streams and publish the change to a pool's gate.
    pub fn set_standing(&mut self, standing: Standing) {
        self.standing = standing;
        self.publish();
    }

    /// A ledger whose whole budget is `c`'s pages: a paged family's alone
    /// admits exactly what its pool did (upstream kv_ledger.zig:29 ofPages).
    pub fn of_pages(c: Box<dyn CountedPool>) -> Ledger {
        let n = c.read();
        let l = Ledger {
            total: n.total as u64 * n.unit,
            pool: Some(c),
            ..Ledger::default()
        };
        l.publish();
        l
    }

    /// A ledger counting `pool`'s pages and routed back into the pool's
    /// promises, optionally recording the host that counts it (upstream
    /// `lane_host_ledger.count` and `kv_pool_ledger_test.zig:10 counted`).
    pub fn counted(pool: &mut Pool, host: Option<usize>) -> Ledger {
        pool.publish_counts();
        let (link, counts) = pool.ledger_parts();
        let view = PoolView {
            link,
            counts: Arc::clone(&counts),
        };
        let l = Ledger::of_pages(Box::new(view));
        let mirror = Arc::clone(&l.mirror);
        let gate = Box::new(move |n: usize| {
            let (total, available, reclaimable, unit) = counts.read();
            mirror.want(
                Pages {
                    total,
                    available,
                    reclaimable,
                    unit,
                },
                n,
            )
        });
        pool.install_gate(host, gate);
        l
    }

    fn pages(&self) -> Pages {
        match &self.pool {
            Some(c) => c.read(),
            None => Pages {
                total: 0,
                available: 0,
                reclaimable: 0,
                unit: 1,
            },
        }
    }

    /// Bytes free now, nothing reclaimed (upstream kv_ledger.zig:40 free).
    pub fn free(&self) -> u64 {
        let n = self.pages();
        self.total
            .saturating_sub(self.standing.each.saturating_mul(self.standing.streams as u64))
            .saturating_sub(self.promised)
            .saturating_sub((n.total - n.available) as u64 * n.unit)
    }

    /// What a job costing `bytes` promises now: past a standing stream's
    /// bytes while one is free (upstream kv_ledger.zig:46 price).
    pub fn price(&self, bytes: u64) -> u64 {
        if self.bound < self.standing.streams {
            bytes.saturating_sub(self.standing.each)
        } else {
            bytes
        }
    }

    /// Whether a job costing `bytes` fits beside what is promised now, the
    /// store's reclaimable pages counted as room (upstream kv_ledger.zig:51
    /// fits).
    pub fn fits(&self, bytes: u64) -> bool {
        let n = self.pages();
        self.price(bytes) <= self.free() + n.reclaimable as u64 * n.unit
    }

    /// Whether `bytes` more fit now with nothing reclaimed (upstream
    /// kv_ledger.zig:57 holds).
    pub fn holds(&self, bytes: u64) -> bool {
        bytes <= self.free()
    }

    /// The pool's available pages at which `n` more pages fit (upstream
    /// kv_ledger.zig:62 want).
    pub fn want(&self, n: usize) -> usize {
        let c = self.pages();
        let short = (n as u64).saturating_mul(c.unit).saturating_sub(self.free());
        c.available
            .saturating_add(short.div_ceil(c.unit) as usize)
    }

    /// `want` for the pool's gate, the ledger the context (upstream
    /// kv_ledger.zig:69 wantOf).
    pub fn want_of(l: &Ledger, n: usize) -> usize {
        l.want(n)
    }

    /// The pool counts on its own pages again and leaves this ledger
    /// (upstream kv_ledger.zig:75 detach).
    pub fn detach(&mut self) {
        let Some(mut c) = self.pool.take() else {
            return;
        };
        c.detach();
        self.publish();
    }

    /// Promise a job costing `bytes` to an empty `lease`, on a free standing
    /// stream first (upstream kv_ledger.zig:82 promise).
    pub fn promise(&mut self, lease: &mut Lease, bytes: u64) -> Result<(), LaneMemory> {
        assert!(lease.bytes == 0 && !lease.bound, "an empty lease");
        let p = self.price(bytes);
        if !self.holds(p) {
            return Err(LaneMemory);
        }
        lease.bound = self.bound < self.standing.streams;
        self.bound += u32::from(lease.bound);
        self.promised += p;
        lease.bytes = p;
        self.publish();
        Ok(())
    }

    /// `lease` raised to a job costing `bytes` (upstream kv_ledger.zig:93
    /// grow).
    pub fn grow(&mut self, lease: &mut Lease, bytes: u64) -> Result<(), LaneMemory> {
        let p = if lease.bound {
            bytes.saturating_sub(self.standing.each)
        } else {
            bytes
        };
        if p <= lease.bytes {
            return Ok(());
        }
        if !self.holds(p - lease.bytes) {
            return Err(LaneMemory);
        }
        self.promised += p - lease.bytes;
        lease.bytes = p;
        self.publish();
        Ok(())
    }

    /// `lease`'s bytes and standing stream go back; an empty lease returns
    /// nothing (upstream kv_ledger.zig:102 finish).
    pub fn finish(&mut self, lease: &mut Lease) {
        self.promised -= lease.bytes;
        self.bound -= u32::from(lease.bound);
        *lease = Lease::default();
        self.publish();
    }

    /// No lease holds bytes or a standing stream; the standing streams
    /// themselves stay (upstream kv_ledger.zig:109 idle).
    pub fn idle(&self) -> bool {
        self.promised == 0 && self.bound == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_promise_fits_up_to_the_total_and_not_a_byte_past_it() {
        // upstream kv_ledger.zig:114's test
        let mut l = Ledger { total: 10, ..Ledger::default() };
        let mut a = Lease::default();
        let mut b = Lease::default();
        l.promise(&mut a, 6).unwrap();
        assert!(l.fits(4));
        assert!(!l.fits(5));
        assert_eq!(l.promise(&mut b, 5), Err(LaneMemory));
        assert_eq!(l.promised, 6);
        assert_eq!(b.bytes, 0);
        l.promise(&mut b, 4).unwrap();
        assert!(!l.fits(1));
        assert!(l.fits(0));
    }

    #[test]
    fn finish_returns_a_lease_once_and_leaves_the_ledger_idle() {
        // upstream kv_ledger.zig:129's test
        let mut l = Ledger { total: 8, ..Ledger::default() };
        let mut a = Lease::default();
        l.promise(&mut a, 8).unwrap();
        assert!(!l.idle());
        l.finish(&mut a);
        assert!(l.idle());
        l.finish(&mut a); // an empty lease returns nothing
        assert!(l.idle());
        l.promise(&mut a, 3).unwrap(); // an emptied lease takes a new promise
        assert_eq!(l.promised, 3);
    }

    #[test]
    fn a_zero_total_admits_only_empty_promises() {
        // upstream kv_ledger.zig:142's test
        let mut l = Ledger::default();
        let mut a = Lease::default();
        assert!(l.fits(0));
        assert_eq!(l.promise(&mut a, 1), Err(LaneMemory));
        assert!(l.idle());
    }

    #[test]
    fn a_standing_stream_takes_the_first_job_which_promises_only_what_it_adds_past_it() {
        // upstream kv_ledger.zig:150's test
        let mut l = Ledger {
            total: 30,
            standing: Standing { each: 10, streams: 1 },
            ..Ledger::default()
        };
        let mut a = Lease::default();
        let mut b = Lease::default();
        let mut c = Lease::default();
        assert_eq!(l.free(), 20); // the standing stream is never promised to anyone
        assert!(l.fits(30) && !l.fits(31)); // a free standing stream pays its first 10
        l.promise(&mut a, 12).unwrap();
        assert!(a.bound && a.bytes == 2 && l.bound == 1);
        assert!(l.fits(18) && !l.fits(19)); // no standing stream left: full price
        l.promise(&mut b, 18).unwrap();
        assert!(!b.bound);
        assert_eq!(l.promise(&mut c, 1), Err(LaneMemory));
        l.finish(&mut a); // its standing stream is free again: the next job is bound
        assert!(!l.idle());
        l.promise(&mut c, 10).unwrap();
        assert!(c.bound && c.bytes == 0);
        l.finish(&mut b);
        assert!(!l.idle()); // a bound job of no bytes still holds its stream
        l.finish(&mut c);
        assert!(l.idle()); // the standing stream itself is not left at stop
        assert_eq!(l.free(), 20);
    }

    #[test]
    fn no_standing_stream_prices_every_job_in_full_as_before() {
        // upstream kv_ledger.zig:174's test
        let mut l = Ledger { total: 10, ..Ledger::default() };
        let mut a = Lease::default();
        assert_eq!(l.price(7), 7);
        l.promise(&mut a, 7).unwrap();
        assert!(!a.bound && a.bytes == 7);
        l.finish(&mut a);
        assert!(l.idle());
    }

    /// A paged pool with a page unit and its detach counted.
    struct Pool {
        pages: Pages,
        detached: std::cell::Cell<usize>,
    }

    impl CountedPool for Pool {
        fn read(&self) -> Pages {
            self.pages
        }
        fn detach(&mut self) {
            self.detached.set(self.detached.get() + 1);
        }
    }

    #[test]
    fn a_paged_ledger_counts_the_pools_pages_and_detaches_them() {
        let pool = Pool {
            pages: Pages { total: 10, available: 4, reclaimable: 2, unit: 16 },
            detached: std::cell::Cell::new(0),
        };
        let mut l = Ledger::of_pages(Box::new(pool));
        // ten pages of sixteen bytes, six in use
        assert_eq!(l.total, 160);
        assert_eq!(l.free(), 4 * 16);
        // the reclaimable pages count as room for fits, not for holds
        assert!(l.fits(6 * 16) && !l.holds(6 * 16));
        assert!(l.fits(4 * 16));
        // want: the available pages plus what the shortfall needs
        assert_eq!(l.want(5), 4 + 1);
        assert_eq!(l.want(4), 4);
        assert_eq!(Ledger::want_of(&l, 5), 5);
        l.detach();
        assert!(l.pool.is_none());
        assert_eq!(l.free(), 160);
    }
}
