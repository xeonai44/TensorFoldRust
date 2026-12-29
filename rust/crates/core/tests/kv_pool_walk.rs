//! Seeded walks over every pool transition: after each one the kept counts
//! equal main's scan of every page.
//!
//! Port of `zig/src/core/kv_pool_walk_test.zig` (241 lines, 1 walk). The walk,
//! transition mix, PRNG seed/draws and model are mirrored with the core
//! `zig_random::Random` restatement of `std.Random.DefaultPrng`.
//!
//! Blocker/adaptation: Zig's `Flaky` allocator fails `Vec` growth at chosen
//! steps, exercising `adopt`'s rollback and `OutOfMemory` in cover/coverRun.
//! Safe Rust allocations cannot be injected to fail, so `oom` and `rollbacks`
//! stay zero (no `Flaky` seam); every other transition, table upload failure,
//! reclaim chain ask and model check is kept. Reclaim releases page ids through
//! `Reclaim::call_releasing`, with the callback tracking the simulated pool
//! refs snapshot updated before each promise (upstream's callback holds `*Pool`).

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use tensorfold_core::contract::zig_random::Random;
use tensorfold_core::kv_pool::{self as kv, CoverError, Lease, Pool, Table};
use tensorfold_core::kv_reclaim::Reclaim;

const MOST: usize = 40;

/// Upstream: `kv_pool_walk_test.zig:10  fn scanned`.
fn scanned(p: &Pool) -> (kv::Census, usize) {
    let mut kept = 0usize;
    let mut leased = 0usize;
    let mut reclaimable = 0usize;
    for (r, l) in p.refs.iter().zip(&p.leased) {
        kept += usize::from(r > l);
        leased += usize::from(*l > 0);
        reclaimable += usize::from(*r == 1 && *l == 0);
    }
    (
        kv::Census {
            total: p.total(),
            free: p.nfree,
            promised: p.promised,
            kept,
            leased,
            pending: 0,
        },
        reclaimable,
    )
}

/// Upstream: `kv_pool_walk_test.zig:23  fn agrees`.
fn agrees(p: &Pool) {
    let (census, reclaimable) = scanned(p);
    assert_eq!(census, p.census());
    assert_eq!(reclaimable, p.reclaimable());
    for need in 0..p.total() + 2 {
        assert_eq!(
            p.nfree - p.promised + reclaimable >= need,
            p.fits(need),
            "need {need}"
        );
    }
    let c = census;
    assert_eq!(
        c.promised == 0 && c.leased == 0 && c.free + c.kept == c.total,
        p.idle()
    );
}

/// Upstream: `kv_pool_walk_test.zig:57  const Seen`.
#[derive(Default, Clone)]
struct Seen {
    refused: usize,
    oom: usize,
    uploads: usize,
    past: usize,
    not_held: usize,
    aligned: usize,
    runs: usize,
    reclaims: usize,
    shares: usize,
    adopts: usize,
    rollbacks: usize,
}

#[derive(Clone, Copy, Default)]
struct Run {
    start: u32,
    k: usize,
}

/// Shared state the reclaim callback reads: the store's holds and the pool's
/// refs snapshot taken before each promise (upstream's callback reads `*Pool`).
struct Shared {
    store: [u32; MOST],
    refs: Vec<u32>,
    available: usize,
    reclaims: usize,
}

impl Default for Shared {
    fn default() -> Shared {
        Shared { store: [0; MOST], refs: Vec::new(), available: 0, reclaims: 0 }
    }
}

struct WalkReclaim {
    shared: Rc<RefCell<Shared>>,
}

impl Reclaim for WalkReclaim {
    fn call(&mut self, want: usize) -> bool {
        let mut release = Vec::new();
        self.call_releasing(want, &mut release)
    }
    fn call_releasing(&mut self, want: usize, release: &mut Vec<u32>) -> bool {
        let mut s = self.shared.borrow_mut();
        s.reclaims += 1;
        let mut avail = s.available;
        for id in 0..MOST {
            while s.store[id] > 0 && avail < want {
                s.store[id] -= 1;
                release.push(id as u32);
                let r = &mut s.refs[id];
                *r = r.saturating_sub(1);
                if *r == 0 {
                    avail += 1;
                }
            }
        }
        s.available = avail;
        avail >= want
    }
}

/// Upstream: `kv_pool_walk_test.zig:91  fn table`: no table, or one whose
/// write fails while `upload_fails` is set.
struct UploadTable {
    fails: Rc<Cell<bool>>,
}

impl Table for UploadTable {
    fn write(&mut self, _ids: &[u32], _from: usize) -> Result<(), Box<dyn std::error::Error>> {
        if self.fails.get() {
            return Err("UploadFailed".into());
        }
        Ok(())
    }
}

struct Walk {
    pool: Pool,
    rnd: Random,
    leases: [Lease; 5],
    runs: [Run; 6],
    nruns: usize,
    in_run: [bool; MOST],
    shared: Rc<RefCell<Shared>>,
    upload_fails: Rc<Cell<bool>>,
    seen: Seen,
}

impl Walk {
    fn failed(&mut self, err: CoverError) {
        match err {
            CoverError::PastReservation => self.seen.past += 1,
            CoverError::Table(b) => {
                if b.to_string() == "UploadFailed" {
                    self.seen.uploads += 1;
                } else {
                    panic!("unexpected table error: {b}");
                }
            }
        }
    }

    fn claim(&mut self, li: usize) {
        if self.nruns == self.runs.len() {
            return;
        }
        let k = 1 + self.rnd.uint_less_than_usize(3);
        let start = match self.pool.claim_run(&mut self.leases[li], k) {
            Some(s) => s,
            None => return,
        };
        for id in start..start + k as u32 {
            self.in_run[id as usize] = true;
        }
        self.runs[self.nruns] = Run { start, k };
        self.nruns += 1;
        self.seen.runs += 1;
    }

    fn unclaim(&mut self, i: usize) {
        let r = self.runs[i];
        self.pool.release_run(r.start, r.k);
        for id in r.start..r.start + r.k as u32 {
            self.in_run[id as usize] = false;
        }
        self.nruns -= 1;
        self.runs[i] = self.runs[self.nruns];
    }

    /// Upstream: `kv_pool_walk_test.zig:132  fn page`.
    fn page(&mut self) -> u32 {
        let li = self.rnd.uint_less_than_usize(self.leases.len());
        if !self.leases[li].ids.is_empty() && self.rnd.boolean() {
            let at = self.rnd.uint_less_than_usize(self.leases[li].ids.len());
            return self.leases[li].ids[at];
        }
        self.rnd.uint_less_than_u32(self.pool.total() as u32)
    }

    /// Upstream: `kv_pool_walk_test.zig:139  fn step`.
    fn step(&mut self) {
        let li = self.rnd.uint_less_than_usize(self.leases.len());
        let id = self.page();
        let shared = self.pool.refs[id as usize] > 0 && !self.in_run[id as usize];
        self.upload_fails.set(self.rnd.uint_less_than_u8(5) == 0);
        // Upstream draws the flaky allocator toggle here; keep the stream aligned,
        // but safe Rust has no injectable allocator failure.
        let _flaky_fail = self.rnd.uint_less_than_u8(6) == 0;
        let action = self.rnd.uint_less_than_u8(13);
        match action {
            0 => {
                let n = self.rnd.uint_less_than_usize(5);
                {
                    let mut s = self.shared.borrow_mut();
                    s.refs.clone_from(&self.pool.refs);
                    s.available = self.pool.available();
                }
                if self.pool.promise(&mut self.leases[li], n).is_err() {
                    self.seen.refused += 1;
                }
            }
            1 => self.pool.unpromise(&mut self.leases[li]),
            2 => match self.pool.take(&mut self.leases[li]) {
                Ok(_) => {}
                Err(_) => self.seen.past += 1,
            },
            3 => {
                let target = self.leases[li].ids.len() + self.rnd.uint_less_than_usize(4);
                if self.rnd.boolean() {
                    let mut scratch = UploadTable { fails: Rc::clone(&self.upload_fails) };
                    if let Err(e) = self.pool.cover(&mut self.leases[li], target, Some(&mut scratch)) {
                        self.failed(e);
                    }
                } else if let Err(e) = self.pool.cover(&mut self.leases[li], target, None) {
                    self.failed(e);
                }
            }
            4 => {
                let n = self.rnd.uint_less_than_usize(5);
                let step = 1 + self.rnd.uint_less_than_usize(4);
                let run = self.leases[li].ids.is_empty()
                    && n > 1
                    && self.leases[li].promised >= n
                    && self.pool.find_aligned(n, step).is_some();
                let use_table = self.rnd.boolean();
                let res = if use_table {
                    let mut scratch = UploadTable { fails: Rc::clone(&self.upload_fails) };
                    self.pool.cover_run(&mut self.leases[li], n, step, Some(&mut scratch))
                } else {
                    self.pool.cover_run(&mut self.leases[li], n, step, None)
                };
                match res {
                    Ok(()) => self.seen.aligned += usize::from(run),
                    Err(e) => self.failed(e),
                }
            }
            5 => self.claim(li),
            6 => {
                if self.nruns > 0 {
                    let i = self.rnd.uint_less_than_usize(self.nruns);
                    self.unclaim(i);
                }
            }
            7 => {
                if shared {
                    self.pool.retain(id);
                    self.shared.borrow_mut().store[id as usize] += 1;
                }
            }
            8 => {
                if self.pool.drop(id).is_ok() {
                    self.shared.borrow_mut().store[id as usize] -= 1;
                } else {
                    assert_eq!(0, self.shared.borrow().store[id as usize]);
                    self.seen.not_held += 1;
                }
            }
            9 => {
                if shared {
                    self.pool.retain(id);
                    self.pool.adopt(&mut self.leases[li], &[id]);
                    self.seen.adopts += 1;
                }
            }
            10 => {
                if shared && !self.leases[li].ids.is_empty() {
                    let at = self.rnd.uint_less_than_usize(self.leases[li].ids.len());
                    self.pool.share(&mut self.leases[li], at, id);
                    self.seen.shares += 1;
                }
            }
            11 => {
                if self.shared.borrow().store[id as usize] > 0 {
                    self.pool.release(id);
                    self.shared.borrow_mut().store[id as usize] -= 1;
                }
            }
            12 => self.pool.finish(&mut self.leases[li]),
            _ => unreachable!(),
        }
    }

    /// Upstream: `kv_pool_walk_test.zig:195  fn model`.
    fn model(&mut self) {
        let mut mapped = [0u32; MOST];
        let mut promised = 0usize;
        for l in &self.leases {
            promised += l.promised;
            for id in &l.ids {
                mapped[*id as usize] += 1;
            }
        }
        assert_eq!(promised, self.pool.promised);
        let mut listed = [0u32; MOST];
        for &id in &self.pool.free[..self.pool.nfree] {
            listed[id as usize] += 1;
        }
        let store = self.shared.borrow().store;
        for id in 0..self.pool.total() {
            let run = u32::from(self.in_run[id]);
            assert_eq!(mapped[id] + run, self.pool.leased[id]);
            assert_eq!(store[id] + mapped[id] + run, self.pool.refs[id]);
            assert_eq!(u32::from(self.pool.refs[id] == 0), listed[id]);
        }
    }

    /// Upstream: `kv_pool_walk_test.zig:214  fn drain`.
    fn drain(&mut self) {
        for l in &mut self.leases {
            self.pool.finish(l);
        }
        while self.nruns > 0 {
            self.unclaim(0);
        }
        let ids: Vec<(usize, u32)> = self
            .shared
            .borrow()
            .store
            .iter()
            .enumerate()
            .map(|(id, n)| (id, *n))
            .collect();
        for (id, mut n) in ids {
            while n > 0 {
                self.pool.release(id as u32);
                n -= 1;
                self.shared.borrow_mut().store[id] -= 1;
            }
        }
        agrees(&self.pool);
        assert!(self.pool.idle());
        assert_eq!(self.pool.total(), self.pool.nfree);
    }
}

/// Upstream: `kv_pool_walk_test.zig:224  test "page accounting: seeded walks
/// over every transition keep the counts equal to main's full scan"`.
#[test]
fn page_accounting_seeded_walks_over_every_transition_keep_the_counts_equal_to_mains_full_scan() {
    let mut all = Seen::default();
    for seed in 0..96usize {
        let shared = Rc::new(RefCell::new(Shared::default()));
        let mut w = Walk {
            pool: Pool::init(8 + seed % (MOST - 7), 4096),
            rnd: Random::new(0x7f4a_0000 + seed as u64),
            leases: std::array::from_fn(|_| Lease::default()),
            runs: [Run::default(); 6],
            nruns: 0,
            in_run: [false; MOST],
            shared: Rc::clone(&shared),
            upload_fails: Rc::new(Cell::new(false)),
            seen: Seen::default(),
        };
        if seed % 3 != 0 {
            w.pool
                .join_reclaim(Box::new(WalkReclaim { shared: Rc::clone(&shared) }))
                .unwrap();
        }
        for _ in 0..500 {
            w.step();
            agrees(&w.pool);
            w.model();
        }
        w.drain();
        w.seen.reclaims = shared.borrow().reclaims;
        all.refused += w.seen.refused;
        all.oom += w.seen.oom;
        all.uploads += w.seen.uploads;
        all.past += w.seen.past;
        all.not_held += w.seen.not_held;
        all.aligned += w.seen.aligned;
        all.runs += w.seen.runs;
        all.reclaims += w.seen.reclaims;
        all.shares += w.seen.shares;
        all.adopts += w.seen.adopts;
        all.rollbacks += w.seen.rollbacks;
    }
    assert!(all.refused > 0);
    assert!(all.uploads > 0);
    assert!(all.past > 0);
    assert!(all.not_held > 0);
    assert!(all.aligned > 0);
    assert!(all.runs > 0);
    assert!(all.reclaims > 0);
    assert!(all.shares > 0);
    assert!(all.adopts > 0);
    // `oom` and `rollbacks` are unreachable without an injectable failing allocator.
    assert_eq!(0, all.oom);
    assert_eq!(0, all.rollbacks);
}
