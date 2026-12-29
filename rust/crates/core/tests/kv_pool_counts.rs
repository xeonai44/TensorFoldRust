//! Independent array census after ownership changes, rollback, and
//! deterministic mixed lease/cache traffic.
//!
//! Port of `zig/src/core/kv_pool_counts_test.zig` (247 lines, 4 walks). Three
//! walks are mirrored; the FailingAllocator sweep at `:171` is excluded because
//! safe Rust cannot inject allocation failures into `Vec` growth. The mixed
//! traffic walk uses the core `zig_random::Random` restatement of
//! `std.Random.DefaultPrng` (same seed and draws).

use tensorfold_core::contract::zig_random::Random;
use tensorfold_core::kv_pool::{self as kv, Census, CoverError, Lease, Pool, Table};

/// Upstream: `kv_pool_counts_test.zig:7  fn scan`.
fn scan(p: &Pool) {
    let mut free = 0usize;
    let mut kept = 0usize;
    let mut leased = 0usize;
    let mut reclaimable = 0usize;
    for (id, (r, l)) in p.refs.iter().zip(&p.leased).enumerate() {
        assert!(r >= l);
        if *r == 0 {
            free += 1;
        }
        if r > l {
            kept += 1;
        }
        if *l != 0 {
            leased += 1;
        }
        if *r == 1 && *l == 0 {
            reclaimable += 1;
        }
        let listed = p.free[..p.nfree].iter().filter(|f| **f as usize == id).count();
        assert_eq!(if *r == 0 { 1 } else { 0 }, listed);
    }
    assert_eq!(free, p.nfree);
    assert!(p.promised <= free);
    assert_eq!(
        Census {
            total: p.refs.len(),
            free,
            promised: p.promised,
            kept,
            leased,
            pending: 0,
        },
        p.census()
    );
    assert_eq!(reclaimable, p.reclaimable());
    for need in 0..p.total() + 2 {
        assert_eq!(free - p.promised + reclaimable >= need, p.fits(need), "need {need}");
    }
    assert_eq!(p.promised == 0 && leased == 0 && free + kept == p.total(), p.idle());
}

/// Upstream: `kv_pool_counts_test.zig:32  test "page accounting: overlapping
/// cache and multiple lease holders count unique pages"`.
#[test]
fn page_accounting_overlapping_cache_and_multiple_lease_holders_count_unique_pages() {
    let mut p = Pool::init(8, 4096);
    let (mut a, mut b, mut c, mut d) = (Lease::default(), Lease::default(), Lease::default(), Lease::default());
    scan(&p);
    p.promise(&mut a, 4).unwrap();
    scan(&p);
    let id = p.take(&mut a).unwrap();
    scan(&p);
    p.take(&mut a).unwrap();
    scan(&p);
    p.retain(id);
    scan(&p);
    p.retain(id);
    scan(&p);
    p.drop(id).unwrap();
    scan(&p);
    p.finish(&mut a);
    scan(&p);
    assert_eq!(1, p.reclaimable());
    p.retain(id);
    scan(&p);
    p.adopt(&mut b, &[id]);
    scan(&p);
    p.retain(id);
    p.adopt(&mut c, &[id]);
    scan(&p);
    p.promise(&mut d, 1).unwrap();
    p.take(&mut d).unwrap();
    scan(&p);
    p.share(&mut d, 0, id);
    scan(&p);
    p.share(&mut d, 0, id);
    scan(&p);
    assert_eq!(1, p.census().kept);
    assert_eq!(1, p.census().leased);
    p.drop(id).unwrap();
    scan(&p);
    assert_eq!(p.drop(id), Err(kv::NotHeld));
    scan(&p);
    p.finish(&mut b);
    scan(&p);
    p.finish(&mut c);
    scan(&p);
    p.finish(&mut d);
    scan(&p);
    assert_eq!(p.drop(id), Err(kv::NotHeld));
    scan(&p);
    assert!(p.idle());
    // finish drops its ids; finish leaves nothing promised
    p.finish(&mut a);
    scan(&p);
}

/// Upstream: `kv_pool_counts_test.zig:90  const FailingTable`.
struct FailingTable {
    calls: usize,
    fail_at: usize,
}

impl Table for FailingTable {
    fn write(&mut self, _ids: &[u32], _from: usize) -> Result<(), Box<dyn std::error::Error>> {
        let fail = self.calls == self.fail_at;
        self.calls += 1;
        if fail {
            return Err("UploadFailed".into());
        }
        Ok(())
    }
}

/// Upstream: `kv_pool_counts_test.zig:106  test "page accounting: contiguous
/// runs and table failures conserve every page class"`.
#[test]
fn page_accounting_contiguous_runs_and_table_failures_conserve_every_page_class() {
    let mut p = Pool::init(32, 4096);
    let mut a = Lease::default();
    p.promise(&mut a, 8).unwrap();
    scan(&p);
    let start = p.claim_run(&mut a, 3).unwrap();
    scan(&p);
    assert_eq!(3, p.census().leased);
    p.release_run(start, 3);
    scan(&p);
    p.unpromise(&mut a);
    scan(&p);
    p.promise(&mut a, 8).unwrap();
    let mut table = FailingTable { calls: 0, fail_at: 0 };
    let e = p.cover_run(&mut a, 4, 4, Some(&mut table)).unwrap_err();
    assert_eq!(e.to_string(), "UploadFailed");
    scan(&p);
    assert_eq!(8, a.promised);
    assert_eq!(0, a.ids.len());
    p.cover_run(&mut a, 4, 4, Some(&mut table)).unwrap();
    scan(&p);
    assert_eq!(0, a.ids[0] % 4);
    table.fail_at = table.calls;
    let e = p.cover(&mut a, 8, Some(&mut table)).unwrap_err();
    assert_eq!(e.to_string(), "UploadFailed");
    scan(&p);
    assert_eq!(4, a.ids.len());
    assert_eq!(4, a.promised);
    assert!(matches!(p.cover(&mut a, 9, None), Err(CoverError::PastReservation)));
    scan(&p);
    p.finish(&mut a);
    scan(&p);
    assert!(p.idle());
}

/// Upstream: `kv_pool_counts_test.zig:185  test "page accounting: deterministic
/// mixed traffic agrees with an independent ownership model"`.
#[test]
fn page_accounting_deterministic_mixed_traffic_agrees_with_an_independent_ownership_model() {
    const PAGES: usize = 32;
    let mut p = Pool::init(PAGES, 4096);
    let mut leases: [Lease; 6] = std::array::from_fn(|_| Lease::default());
    let mut held = [0u32; PAGES];
    let mut rng = Random::new(0x591e_4392);
    for _ in 0..4096 {
        let li = rng.uint_less_than_usize(leases.len());
        let id = rng.uint_less_than_u32(PAGES as u32);
        match rng.uint_less_than_u8(7) {
            0 => {
                if p.available() > 0 {
                    p.promise(&mut leases[li], 1).unwrap();
                    scan(&p);
                    p.take(&mut leases[li]).unwrap();
                }
            }
            1 => {
                if p.refs[id as usize] > 0 && held[id as usize] < 4 {
                    p.retain(id);
                    held[id as usize] += 1;
                }
            }
            2 => {
                if held[id as usize] > 0 {
                    p.drop(id).unwrap();
                    held[id as usize] -= 1;
                }
            }
            3 => {
                if !leases[li].ids.is_empty()
                    && p.refs[id as usize] > 0
                    && !leases[li].ids.contains(&id)
                {
                    let idx = rng.uint_less_than_usize(leases[li].ids.len());
                    p.share(&mut leases[li], idx, id);
                }
            }
            4 => {
                if p.refs[id as usize] > 0 && !leases[li].ids.contains(&id) {
                    p.retain(id);
                    scan(&p);
                    p.adopt(&mut leases[li], &[id]);
                }
            }
            5 => p.finish(&mut leases[li]),
            6 => {
                if p.available() > 0 {
                    let n = p.available().min(3);
                    p.promise(&mut leases[li], n).unwrap();
                    scan(&p);
                    let target = leases[li].ids.len() + n;
                    p.cover_run(&mut leases[li], target, 4, None).unwrap();
                }
            }
            _ => unreachable!(),
        }
        scan(&p);
        let mut mapped = [0u32; PAGES];
        for lease in &leases {
            for &page in &lease.ids {
                mapped[page as usize] += 1;
            }
        }
        for page in 0..PAGES {
            assert_eq!(mapped[page], p.leased[page]);
            assert_eq!(mapped[page] + held[page], p.refs[page]);
        }
    }
    for lease in &mut leases {
        p.finish(lease);
        scan(&p);
    }
    for (id, n) in held.iter_mut().enumerate() {
        while *n > 0 {
            p.release(id as u32);
            scan(&p);
            *n -= 1;
        }
    }
    assert!(p.idle());
    assert_eq!(PAGES, p.nfree);
}
