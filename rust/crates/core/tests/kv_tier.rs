//! The host tier: two currencies, eviction order, pins, generations, canonical
//! rows, lockstep ranks, mutants.
//!
//! Port of `zig/src/core/kv_tier_test.zig` (591 lines, 21 walks) and
//! `zig/src/core/kv_tier_digest_test.zig` (37 lines, 1 walk).
//!
//! Adaptation notes:
//! - Upstream defers `close`/`finish`; Rust's RAII drops the tier and its
//!   host/device buffers, and tests explicitly finish only when later
//!   assertions need the finished state.
//! - The failing allocator in the geometry walk has no counterpart because the
//!   port takes no allocator; the walk still proves each invalid geometry
//!   refuses before any mapping state is built.
//! - `std.Random.DefaultPrng` is the bit-exact port
//!   [`tensorfold_core::contract::zig_random::Random`], so the random serving
//!   loop and rank lockstep walks keep upstream seeds and draw order.

mod kv_tier {

use tensorfold_core::contract::zig_random::Random;
use tensorfold_core::kv_tier::{self as kt, Error, Fault, Fill, Lease, Ticket, Tier};

const PAGE_BYTES: usize = 8;
type TestResult = Result<(), Box<dyn std::error::Error>>;

/// A tier of `pages` logical pages and `frames` frames over a host store and a
/// fake device.
struct Rig {
    dev: Vec<u8>,
    tier: Tier,
}

impl Rig {
    /// Upstream: `kv_tier_test.zig:46  fn open`.
    fn open(pages: usize, frames: usize) -> Rig {
        let host = vec![0u8; pages * PAGE_BYTES];
        let dev = vec![0u8; frames * PAGE_BYTES];
        let tier = Tier::init(host, frames, PAGE_BYTES as u64).unwrap();
        Rig { dev, tier }
    }

    /// Upstream: `kv_tier_test.zig:62  fn frame`.
    fn frame(&self, f: u32) -> &[u8] {
        let s = f as usize * PAGE_BYTES;
        &self.dev[s..s + PAGE_BYTES]
    }

    fn frame_mut(&mut self, f: u32) -> &mut [u8] {
        let s = f as usize * PAGE_BYTES;
        &mut self.dev[s..s + PAGE_BYTES]
    }

    /// Upstream: `kv_tier_test.zig:67  fn lease`.
    fn lease(&mut self, pages: usize, frames: usize) -> Lease {
        self.lease_lent(pages, frames, 0).unwrap()
    }

    /// Upstream: `kv_tier_test.zig:72  fn leaseLent`.
    fn lease_lent(
        &mut self,
        pages: usize,
        frames: usize,
        lent: usize,
    ) -> Result<Lease, Box<dyn std::error::Error>> {
        let mut l = Lease::default();
        if let Err(e) = self.tier.reserve(&mut l, pages, frames) {
            self.tier.finish(&mut l);
            return Err(e.into());
        }
        if let Err(e) = self.tier.cover(&mut l, pages, None) {
            self.tier.finish(&mut l);
            return Err(e.to_string().into());
        }
        if let Err(e) = self.tier.lend(&mut l, lent) {
            self.tier.finish(&mut l);
            return Err(e.into());
        }
        Ok(l)
    }

    /// Upstream: `kv_tier_test.zig:82  fn pin`: pin `id`, copying its
    /// canonical rows in on a miss.
    fn pin(&mut self, l: &mut Lease, id: u32) -> Result<Fill, kt::Error> {
        let f = self.tier.pin(l, id)?;
        if f.miss {
            let Rig { dev, tier } = self;
            let host = tier.host_page(id);
            let s = f.frame as usize * PAGE_BYTES;
            dev[s..s + PAGE_BYTES].copy_from_slice(host);
        }
        Ok(f)
    }

    /// Upstream: `kv_tier_test.zig:89  fn write`: write `b` into every row
    /// byte of the pinned page and flush it to the host store.
    fn write(&mut self, l: &Lease, id: u32, b: u8) {
        let tk = self.tier.resident(id).unwrap();
        self.frame_mut(tk.frame).fill(b);
        self.tier.mark_dirty(l, id).unwrap();
    }

    /// Upstream: `kv_tier_test.zig:95  fn flush`.
    fn flush(&mut self, id: u32) {
        let tk = self.tier.resident(id).unwrap();
        let Rig { dev, tier } = self;
        let s = tk.frame as usize * PAGE_BYTES;
        tier.host_page(id).copy_from_slice(&dev[s..s + PAGE_BYTES]);
        tier.sync(id);
    }
}

/// Upstream: `kv_tier_test.zig:13  test "tier geometry: zero page bytes,
/// partial host pages, zero frames and zero pages refuse before allocation"`.
#[test]
fn tier_geometry_zero_page_bytes_partial_host_pages_zero_frames_and_zero_pages_refuse_before_allocation() {
    struct Case {
        bytes: usize,
        frames: usize,
        page: u64,
    }
    for c in [
        Case {
            bytes: 8,
            frames: 1,
            page: 0,
        },
        Case {
            bytes: 7,
            frames: 1,
            page: PAGE_BYTES as u64,
        },
        Case {
            bytes: 9,
            frames: 1,
            page: PAGE_BYTES as u64,
        },
        Case {
            bytes: 8,
            frames: 0,
            page: PAGE_BYTES as u64,
        },
        Case {
            bytes: 0,
            frames: 1,
            page: PAGE_BYTES as u64,
        },
    ] {
        let host = vec![0u8; c.bytes];
        let res = Tier::init(host, c.frames, c.page);
        assert_eq!(res.err(), Some(Error::BadTierGeometry));
    }
}

/// Upstream: `kv_tier_test.zig:30  test "tier geometry: one byte, one page and
/// one frame is the smallest valid tier"`.
#[test]
fn tier_geometry_one_byte_one_page_and_one_frame_is_the_smallest_valid_tier() {
    let mut tier = Tier::init(vec![7], 1, 1).unwrap();
    assert_eq!(tier.pool.total(), 1);
    assert_eq!(tier.count(), 1);
    let host = tier.host_page(0);
    assert_eq!(host, &[7]);
    tier.deinit();
}

/// Upstream: `kv_tier_test.zig:102  test "two currencies: a promise that fits
/// one and not the other takes nothing, and finishing returns both"`.
#[test]
fn two_currencies_a_promise_that_fits_one_and_not_the_other_takes_nothing_and_finishing_returns_both() {
    let mut r = Rig::open(8, 3);
    let mut a = r.lease(4, 2);
    assert_eq!(r.tier.reserve(&mut a, 1, 2).unwrap_err(), Error::FrameMemory); // frames: 2 + 2 > 3
    assert_eq!(a.pages.promised, 0);
    assert_eq!(r.tier.promised(), 2);
    let mut b = Lease::default();
    assert_eq!(r.tier.reserve(&mut b, 5, 1).unwrap_err(), Error::LaneMemory); // pages: 4 + 5 > 8
    assert_eq!(r.tier.promised(), 2); // the frame promise was not kept
    assert_eq!(r.tier.pool.promised, 0);
    assert!(!r.tier.fits(5, 1) && r.tier.fits(4, 1) && !r.tier.fits(4, 2));
    let mut c = r.lease(4, 1);
    assert!(!r.tier.fits(1, 0)); // every page is promised or taken
    r.tier.finish(&mut a);
    r.tier.finish(&mut c);
    r.tier.finish(&mut b);
    assert!(r.tier.idle());
    r.tier.audit().unwrap();
}

/// Upstream: `kv_tier_test.zig:125  test "a lease cannot pin more frames than
/// it promised, and a failed batch pins nothing"`.
#[test]
fn a_lease_cannot_pin_more_frames_than_it_promised_and_a_failed_batch_pins_nothing() {
    let mut r = Rig::open(8, 4);
    let mut a = r.lease(4, 2);
    let mut out = [Fill::default(); 3];
    let ids = a.pages.ids.clone();
    assert_eq!(
        r.tier.fill(&mut a, &ids[..3], &mut out).unwrap_err(),
        Error::FrameMemory
    );
    assert_eq!(r.tier.census().pinned, 0);
    assert_eq!(a.pins.len(), 0);
    assert!(r.tier.resident(ids[0]).is_none() && r.tier.resident(ids[1]).is_none()); // misses unmapped
    r.tier.fill(&mut a, &ids[..2], &mut out[..2]).unwrap();
    assert!(out[0].miss && out[1].miss);
    assert_eq!(r.tier.census().pinned, 2);
    assert_eq!(r.tier.pin(&mut a, ids[2]).unwrap_err(), Error::FrameMemory);
    r.tier.finish(&mut a);
    assert!(r.tier.idle());
}

/// Upstream: `kv_tier_test.zig:145  test "eviction takes the least recently
/// used unpinned frame, and a touch moves a page to the back"`.
#[test]
fn eviction_takes_the_least_recently_used_unpinned_frame_and_a_touch_moves_a_page_to_the_back() {
    let mut r = Rig::open(8, 3);
    let mut a = r.lease(6, 1);
    let ids = a.pages.ids.clone();
    for &id in &ids[..3] {
        // one frame promised: pin, read, unpin, three times over
        r.pin(&mut a, id).unwrap();
        r.tier.unpin(&mut a, id).unwrap();
    }
    assert_eq!(r.tier.census().resident, 3);
    r.tier.touch(ids[0]); // order now 1, 2, 0
    let f = r.pin(&mut a, ids[3]).unwrap(); // evicts page 1
    assert!(f.miss);
    assert!(
        r.tier.resident(ids[1]).is_none()
            && r.tier.resident(ids[0]).is_some()
            && r.tier.resident(ids[2]).is_some()
    );
    r.tier.unpin(&mut a, ids[3]).unwrap();
    assert_eq!(r.tier.evict(1), 1); // page 2 is next
    assert!(r.tier.resident(ids[2]).is_none() && r.tier.resident(ids[0]).is_some());
    assert_eq!(r.tier.evict(5), 2); // 0 and 3: all that is left
    assert_eq!(r.tier.census().free, 3);
    r.tier.audit().unwrap();
    r.tier.finish(&mut a);
}

/// Upstream: `kv_tier_test.zig:170  test "pinned frames are never evicted, and
/// a dirty page stays until its rows reach the host store"`.
#[test]
fn pinned_frames_are_never_evicted_and_a_dirty_page_stays_until_its_rows_reach_the_host_store() {
    let mut r = Rig::open(8, 2);
    let mut a = r.lease(2, 1);
    let mut b = r.lease(2, 1);
    let pa = a.pages.ids[0];
    let pb = b.pages.ids.clone();
    r.pin(&mut a, pa).unwrap();
    r.write(&a, pa, 7);
    r.pin(&mut b, pb[0]).unwrap();
    r.tier.unpin(&mut b, pb[0]).unwrap();
    r.pin(&mut b, pb[1]).unwrap(); // the one frame that can go is pb[0]'s
    assert!(r.tier.resident(pa).is_some() && r.tier.resident(pb[0]).is_none());
    assert_eq!(r.tier.unpin(&mut a, pa).unwrap_err(), Error::Dirty);
    assert_eq!(r.tier.evict(2), 0); // pa pinned and dirty, pb[1] pinned
    r.tier.unpin(&mut b, pb[1]).unwrap();
    assert_eq!(r.tier.evict(2), 1); // only pb[1]
    assert!(r.tier.resident(pa).is_some());
    assert_eq!(r.tier.canonical(pa).unwrap_err(), Error::Unsynced);
    r.flush(pa);
    r.tier.unpin(&mut a, pa).unwrap();
    assert_eq!(r.tier.canonical(pa).unwrap()[3], 7);
    assert_eq!(r.tier.evict(2), 1);
    r.tier.finish(&mut a);
    r.tier.finish(&mut b);
    assert!(r.tier.idle());
}

/// Upstream: `kv_tier_test.zig:201  fn staleAccepted`: whether a table entry
/// written before a frame was dropped and filled again with the same page is
/// taken for current.
fn stale_accepted(fault: Fault) -> bool {
    let mut r = Rig::open(4, 1);
    r.tier.set_fault(fault);
    let mut a = r.lease(2, 1);
    let p = a.pages.ids.clone();
    let f0 = r.pin(&mut a, p[0]).unwrap();
    let old = Ticket {
        frame: f0.frame,
        generation: f0.generation,
    };
    r.tier.unpin(&mut a, p[0]).unwrap();
    r.pin(&mut a, p[1]).unwrap(); // the only frame is recycled
    r.tier.unpin(&mut a, p[1]).unwrap();
    r.pin(&mut a, p[0]).unwrap(); // and returns to the first page: same frame, new contents
    r.tier.unpin(&mut a, p[0]).unwrap();
    let valid = r.tier.valid(p[0], old);
    r.tier.finish(&mut a);
    valid
}

/// Upstream: `kv_tier_test.zig:219  test "generations: a recycled frame is not
/// read through a table written before"`.
#[test]
fn generations_a_recycled_frame_is_not_read_through_a_table_written_before() {
    assert!(!stale_accepted(Fault::None));
    assert!(stale_accepted(Fault::KeepGeneration)); // mutation: without the generation the stale table passes
}

/// Upstream: `kv_tier_test.zig:225  fn pinnedSurvives`: whether a frame a call
/// pins survives another stream's miss.
fn pinned_survives(fault: Fault) -> bool {
    let mut r = Rig::open(4, 2);
    r.tier.set_fault(fault);
    let mut a = r.lease(1, 1);
    let mut b = r.lease(2, 1);
    let pa = a.pages.ids[0];
    r.pin(&mut a, pa).unwrap(); // the oldest stamp, and pinned
    let bid0 = b.pages.ids[0];
    let bid1 = b.pages.ids[1];
    r.pin(&mut b, bid0).unwrap();
    r.tier.unpin(&mut b, bid0).unwrap();
    r.pin(&mut b, bid1).unwrap();
    let survives = r.tier.resident(pa).is_some();
    r.tier.finish(&mut a);
    r.tier.finish(&mut b);
    survives
}

/// Upstream: `kv_tier_test.zig:242  test "pin rule: the frame a call holds
/// survives a miss; mutation: ignoring pins evicts it"`.
#[test]
fn pin_rule_the_frame_a_call_holds_survives_a_miss_mutation_ignoring_pins_evicts_it() {
    assert!(pinned_survives(Fault::None));
    assert!(!pinned_survives(Fault::IgnorePins));
}

/// Upstream: `kv_tier_test.zig:247  test "freeing a page (its last holder lets
/// go) frees its frame; a page the store still holds keeps it"`.
#[test]
fn freeing_a_page_its_last_holder_lets_go_frees_its_frame_a_page_the_store_still_holds_keeps_it() {
    let mut r = Rig::open(4, 2);
    let mut a = r.lease(2, 2);
    let p = a.pages.ids.clone(); // ids outlive the lease
    r.pin(&mut a, p[0]).unwrap();
    r.write(&a, p[0], 5);
    r.flush(p[0]);
    r.pin(&mut a, p[1]).unwrap();
    r.tier.pool.retain(p[0]); // the prompt store keeps the first page
    r.tier.finish(&mut a);
    assert!(r.tier.resident(p[0]).is_some() && r.tier.resident(p[1]).is_none());
    assert_eq!(r.tier.census().free, 1);
    assert_eq!(r.tier.canonical(p[0]).unwrap()[0], 5);
    r.tier.pool.drop(p[0]).unwrap();
    assert!(r.tier.resident(p[0]).is_none() && r.tier.idle());
    r.tier.audit().unwrap();
}

/// A fake serving loop: streams open, pin, write, flush, unpin, finish; every
/// row read equals the page's last write (`kv_tier_test.zig:270 Sim`).
struct Sim {
    r: Rig,
    rng: Random,
    slots: [Option<Lease>; 3],
    /// The byte last written to a page (0: none).
    model: [u8; 16],
    next: u8,
    misses: usize,
    reads: usize,
}

impl Sim {
    /// Upstream: `kv_tier_test.zig:279  fn open`.
    fn open(seed: u64, frames: usize) -> Sim {
        Sim {
            r: Rig::open(16, frames),
            rng: Random::new(seed),
            slots: [None, None, None],
            model: [0u8; 16],
            next: 1,
            misses: 0,
            reads: 0,
        }
    }

    /// Upstream: `kv_tier_test.zig:289  fn check`.
    fn check(&mut self, id: u32, tk: Ticket) {
        if self.model[id as usize] == 0 {
            return;
        }
        let expected = self.model[id as usize];
        for &x in self.r.frame(tk.frame) {
            assert_eq!(expected, x);
        }
        self.reads += 1;
    }

    /// Upstream: `kv_tier_test.zig:295  fn step`.
    fn step(&mut self) -> TestResult {
        let op = self.rng.uint_less_than_u32(100);
        let k = self.rng.uint_less_than_usize(self.slots.len());
        let Some(mut l) = self.slots[k].take() else {
            if op < 60 {
                self.slots[k] = self.r.lease_lent(4, 3, 1).ok();
            }
            return Ok(());
        };
        let ids_len = l.pages.ids.len();
        let id = l.pages.ids[self.rng.uint_less_than_usize(ids_len)];
        let mut finished = false;
        match op {
            0..=34 => {
                let f = match self.r.pin(&mut l, id) {
                    Ok(f) => f,
                    Err(e) => {
                        if e == Error::FrameMemory
                            && l.pins.len() + l.lent.len() >= l.frames
                        {
                            self.slots[k] = Some(l);
                            return Ok(());
                        }
                        return Err(e.into());
                    }
                };
                self.misses += usize::from(f.miss);
                self.check(
                    id,
                    Ticket {
                        frame: f.frame,
                        generation: f.generation,
                    },
                );
            }
            35..=59 => {
                if !l.pins.is_empty() {
                    let p = l.pins[self.rng.uint_less_than_usize(l.pins.len())];
                    self.model[p as usize] = self.next;
                    self.next = if self.next == 255 { 1 } else { self.next + 1 };
                    self.r.write(&l, p, self.model[p as usize]);
                }
            }
            60..=79 => {
                if !l.pins.is_empty() {
                    let p = l.pins[self.rng.uint_less_than_usize(l.pins.len())];
                    if self.r.tier.is_dirty(p) {
                        self.r.flush(p);
                    }
                    self.r.tier.unpin(&mut l, p)?;
                }
            }
            80..=89 => {
                let _ = self.r.tier.evict(1);
            }
            _ => {
                for p in l.pins.clone() {
                    if self.r.tier.is_dirty(p) {
                        self.r.flush(p);
                    }
                }
                for p in l.pages.ids.clone() {
                    self.model[p as usize] = 0;
                }
                self.r.tier.finish(&mut l);
                finished = true;
            }
        }
        if !finished {
            self.slots[k] = Some(l);
        }
        self.r.tier.audit()?;
        for f in 0..self.r.tier.count() {
            let frame = f as u32;
            let p = self.r.tier.page_of(frame);
            if p != kt::NONE && !self.r.tier.is_dirty(p) {
                let generation = self.r.tier.generation(frame);
                self.check(p, Ticket { frame, generation });
            }
        }
        Ok(())
    }
}

/// Upstream: `kv_tier_test.zig:339  test "a random serving loop with fewer
/// frames than pages: the audit holds, every read equals the last write, and
/// it ends idle"`.
#[test]
fn a_random_serving_loop_with_fewer_frames_than_pages_holds_the_audit_and_write_invariant_and_ends_idle()
{
    for seed in [1u64, 2, 3] {
        let mut s = Sim::open(seed, 6);
        for _ in 0..4000 {
            s.step().unwrap();
        }
        assert!(s.misses > 100 && s.reads > 500);
        for k in 0..s.slots.len() {
            if let Some(mut l) = s.slots[k].take() {
                for p in l.pins.clone() {
                    if s.r.tier.is_dirty(p) {
                        s.r.flush(p);
                    }
                }
                s.r.tier.finish(&mut l);
            }
        }
        let _ = s.r.tier.evict(100);
        assert!(s.r.tier.idle());
    }
}

/// Upstream: `kv_tier_test.zig:356  test "two ranks in lockstep: the same
/// openings and pins give the same frames, generations and order, step after
/// step"`.
#[test]
fn two_ranks_in_lockstep_give_the_same_frames_generations_and_order_step_after_step() {
    let mut a = Sim::open(9, 6);
    let mut b = Sim::open(9, 6);
    for _ in 0..3000 {
        a.step().unwrap();
        b.step().unwrap();
        assert_eq!(a.r.tier.digest(), b.r.tier.digest());
    }
}

/// Upstream: `kv_tier_test.zig:370  test "two ranks: a step only one rank takes
/// is caught by the digest at once"`.
#[test]
fn two_ranks_a_step_only_one_rank_takes_is_caught_by_the_digest_at_once() {
    let mut a = Sim::open(9, 6);
    let mut b = Sim::open(9, 6);
    let mut caught: Option<usize> = None;
    for i in 0..3000 {
        a.step().unwrap();
        if i == 1500 {
            let _ = b.r.tier.evict(1); // rank 1 evicts instead of the step rank 0 took
        } else {
            b.step().unwrap();
        }
        if a.r.tier.digest() != b.r.tier.digest() {
            caught = Some(i);
            break;
        }
    }
    assert!(caught.is_some());
}

/// Upstream: `kv_tier_test.zig:389  test "ranks agree on the smaller shape
/// before they open"`.
#[test]
fn ranks_agree_on_the_smaller_shape_before_they_open() {
    let a = kt::Shape {
        host_pages: 100,
        frames: 40,
    };
    let b = kt::Shape {
        host_pages: 90,
        frames: 48,
    };
    assert_eq!(
        kt::Shape::agree(a, b),
        kt::Shape {
            host_pages: 90,
            frames: 40
        }
    );
    assert_eq!(kt::Shape::agree(a, b), kt::Shape::agree(b, a));
}

/// Upstream: `kv_tier_test.zig:396  test "lent frames: counted in the frame
/// promise, never victims or mapped, back at finish with a new generation"`.
#[test]
fn lent_frames_counted_in_the_frame_promise_never_victims_or_mapped_back_at_finish_with_a_new_generation()
{
    let mut r = Rig::open(8, 4);
    let mut a = r.lease_lent(4, 3, 2).unwrap(); // two lent, one left to pin
    assert_eq!(r.tier.census().lent, 2);
    assert_eq!(a.lent.len(), 2);
    assert_eq!(r.tier.lend(&mut a, 2).unwrap_err(), Error::FrameMemory);
    let gen0 = r.tier.generation(a.lent[0]);
    let mut b = r.lease(4, 1);
    let ids = a.pages.ids.clone();
    let lent_frames = a.lent.clone();
    r.pin(&mut a, ids[0]).unwrap();
    assert_eq!(r.tier.pin(&mut a, ids[1]).unwrap_err(), Error::FrameMemory); // lent frames used the promise
    r.tier.unpin(&mut a, ids[0]).unwrap();
    let b_ids = b.pages.ids.clone();
    for id in b_ids {
        // misses cycle through the two frames left; the lent ones are never taken
        r.pin(&mut b, id).unwrap();
        r.tier.unpin(&mut b, id).unwrap();
        r.pin(&mut a, ids[1]).unwrap();
        r.tier.unpin(&mut a, ids[1]).unwrap();
        for &f in &lent_frames {
            assert_eq!(r.tier.page_of(f), kt::NONE);
        }
    }
    assert!(r.tier.evict(10) <= 2); // only mapped frames can go, the lent ones are not among them
    r.tier.audit().unwrap();
    let lent0 = a.lent[0];
    r.tier.finish(&mut a);
    assert_ne!(r.tier.generation(lent0), gen0);
    assert_eq!(r.tier.census().lent, 0);
    r.tier.finish(&mut b);
    assert!(r.tier.idle());
    r.tier.audit().unwrap();
}

/// Upstream: `kv_tier_test.zig:429  test "ranks lending a different count are
/// told apart by the digest"`.
#[test]
fn ranks_lending_a_different_count_are_told_apart_by_the_digest() {
    let mut a = Rig::open(8, 4);
    let mut b = Rig::open(8, 4);
    let mut la = a.lease_lent(4, 3, 2).unwrap();
    let mut lb = b.lease_lent(4, 3, 2).unwrap();
    assert_eq!(a.tier.digest(), b.tier.digest());
    b.tier.lend(&mut lb, 0).unwrap();
    let mut lc = b.lease_lent(0, 1, 1).unwrap();
    assert_ne!(a.tier.digest(), b.tier.digest());
    b.tier.finish(&mut lc);
    b.tier.finish(&mut lb);
    a.tier.finish(&mut la);
}

/// Upstream: `kv_tier_test.zig:447  test "a lent run is consecutive frames,
/// leaves the free frames, and comes back at finish"`.
#[test]
fn a_lent_run_is_consecutive_frames_leaves_the_free_frames_and_comes_back_at_finish() {
    let mut r = Rig::open(8, 6);
    let mut a = r.lease(2, 4);
    let a0 = a.pages.ids[0];
    r.pin(&mut a, a0).unwrap(); // a mapped frame in the way
    let first = r.tier.lend_run(&mut a, 3).unwrap();
    assert_eq!(r.tier.census().lent, 3);
    for (i, &f) in a.lent.iter().enumerate() {
        assert_eq!(first + i as u32, f);
    }
    r.tier.audit().unwrap();
    let mut b = r.lease(2, 2);
    assert_eq!(r.tier.lend_run(&mut b, 3).unwrap_err(), Error::FrameMemory); // past b's promise
    let b_ids = b.pages.ids.clone();
    r.pin(&mut b, b_ids[0]).unwrap();
    r.pin(&mut b, b_ids[1]).unwrap();
    assert_eq!(r.tier.nfree(), 0); // 1 mapped (a) + 3 lent + 2 mapped (b)
    r.tier.finish(&mut a);
    r.tier.finish(&mut b);
    assert!(r.tier.idle());
    r.tier.audit().unwrap();
    let mut c = r.lease(1, 6);
    assert_eq!(r.tier.lend_run(&mut c, 6).unwrap(), 0);
    r.tier.finish(&mut c);
}

/// Upstream: `kv_tier_test.zig:473  fn failedFillReads`: a failed batch, then
/// the same pages pinned again through the rig: the frames must equal the host
/// pages.
fn failed_fill_reads(fault: Fault) -> bool {
    let mut r = Rig::open(8, 4);
    r.tier.set_fault(fault);
    for k in 0..8u32 {
        r.tier.host_page(k).fill((1 + k) as u8); // page k holds k + 1
    }
    r.dev.fill(0xee); // the frames hold something else
    let mut a = r.lease(4, 2);
    let ids = a.pages.ids.clone();
    let mut out = [Fill::default(); 3];
    assert_eq!(
        r.tier.fill(&mut a, &ids[..3], &mut out).unwrap_err(),
        Error::FrameMemory
    );
    r.tier.audit().unwrap();
    let mut reads_host = true;
    for &id in &ids[..2] {
        let f = r.pin(&mut a, id).unwrap();
        let s = f.frame as usize * PAGE_BYTES;
        let frame: [u8; PAGE_BYTES] = r.dev[s..s + PAGE_BYTES].try_into().unwrap();
        let host = r.tier.host_page(id);
        if &frame[..] != host {
            reads_host = false;
        }
    }
    r.tier.finish(&mut a);
    reads_host
}

/// Upstream: `kv_tier_test.zig:493  test "a failed batch leaves no miss
/// mapped: the pages pinned again read the host rows; mutation: keeping the
/// mapping reads stale frames"`.
#[test]
fn a_failed_batch_leaves_no_miss_mapped_and_mutation_keeping_the_mapping_reads_stale_frames() {
    assert!(failed_fill_reads(Fault::None));
    assert!(!failed_fill_reads(Fault::KeepFailedMiss));
}

/// Upstream: `kv_tier_test.zig:498  test "a failed batch moves the generation
/// of the frames it unmapped"`.
#[test]
fn a_failed_batch_moves_the_generation_of_the_frames_it_unmapped() {
    let mut r = Rig::open(4, 2);
    let mut a = r.lease(3, 2);
    let ids = a.pages.ids.clone();
    let mut out = [Fill::default(); 3];
    let before = [r.tier.generation(0), r.tier.generation(1)];
    assert_eq!(
        r.tier.fill(&mut a, &ids[..3], &mut out).unwrap_err(),
        Error::FrameMemory
    );
    assert!(r.tier.generation(0) != before[0] && r.tier.generation(1) != before[1]);
    assert_eq!(r.tier.census().free, 2);
    r.tier.finish(&mut a);
}

/// Upstream: `kv_tier_test.zig:512  test "dirty needs a pin by the lease: an
/// unpinned frame cannot be marked; mutation: a dirty frame nobody pins starves
/// a lease inside its promise"`.
#[test]
fn dirty_needs_a_pin_by_the_lease_and_mutation_an_unpinned_dirty_frame_starves_a_lease() {
    let mut r = Rig::open(4, 2);
    let mut a = r.lease(1, 1);
    let mut b = r.lease(1, 1);
    let pa = a.pages.ids[0];
    r.pin(&mut a, pa).unwrap();
    r.tier.unpin(&mut a, pa).unwrap();
    assert_eq!(r.tier.mark_dirty(&a, pa).unwrap_err(), Error::NotPinned);
    assert_eq!(r.tier.mark_dirty(&b, pa).unwrap_err(), Error::NotPinned); // pinned by nobody of b
    r.tier.audit().unwrap();
    // the mutant lets the mark through on a frame no lease pins, and the only frame is then stuck
    let mut m = Rig::open(4, 2);
    m.tier.set_fault(Fault::UnpinnedDirty);
    let mut c = m.lease(2, 1);
    let mut d = m.lease(1, 1);
    let c_ids = c.pages.ids.clone();
    for &pc in &c_ids {
        // both frames hold c's pages, unpinned
        m.pin(&mut c, pc).unwrap();
        m.tier.unpin(&mut c, pc).unwrap();
    }
    for &pc in &c_ids {
        m.tier.mark_dirty(&c, pc).unwrap();
    }
    let d0 = d.pages.ids[0];
    assert_eq!(m.pin(&mut d, d0).unwrap_err(), Error::FrameMemory);
    m.tier.finish(&mut d);
    m.tier.finish(&mut c);
    r.tier.finish(&mut a);
    r.tier.finish(&mut b);
}

/// Upstream: `kv_tier_test.zig:544  fn endsWithForeignDirty`: a lease that
/// pins a dirty page it does not own, after the owner let go of its pin:
/// whether it may end.
fn ends_with_foreign_dirty(fault: Fault) -> bool {
    let mut r = Rig::open(4, 2);
    r.tier.set_fault(fault);
    let mut a = r.lease(1, 1);
    let mut b = r.lease(1, 1);
    let pa = a.pages.ids[0];
    r.pin(&mut a, pa).unwrap();
    r.pin(&mut b, pa).unwrap();
    r.write(&a, pa, 9);
    r.tier.unpin(&mut a, pa).unwrap(); // b still pins it
    let ok = r.tier.can_finish(&b);
    if ok {
        r.tier.finish(&mut b);
        r.flush(pa); // too late for a real stream; the test only wants the tier consistent to close
    } else {
        r.flush(pa);
        r.tier.finish(&mut b);
    }
    r.tier.finish(&mut a);
    ok
}

/// Upstream: `kv_tier_test.zig:568  test "a stream cannot end while it holds
/// the last pin of a dirty page, its own table or not; mutation: ignoring dirty
/// lets it"`.
#[test]
fn a_stream_cannot_end_while_it_holds_the_last_pin_of_a_dirty_page_and_mutation_ignoring_dirty_lets_it()
{
    assert!(!ends_with_foreign_dirty(Fault::None));
    assert!(ends_with_foreign_dirty(Fault::IgnoreDirty));
}

/// Upstream: `kv_tier_test.zig:573  test "a stream ends cleanly once the dirty
/// pages it pins are flushed, and one that shares a dirty page of its own
/// cannot"`.
#[test]
fn a_stream_ends_cleanly_once_dirty_pages_are_flushed_and_a_shared_dirty_page_owns_blocks_it() {
    let mut r = Rig::open(4, 2);
    let mut a = r.lease(2, 2);
    let p = a.pages.ids.clone();
    r.pin(&mut a, p[0]).unwrap();
    r.write(&a, p[0], 3);
    assert!(r.tier.can_finish(&a)); // its own page and its only holder: the page goes with it
    r.tier.pool.retain(p[0]);
    assert!(!r.tier.can_finish(&a)); // now another holder would read rows the host lacks
    r.flush(p[0]);
    assert!(r.tier.can_finish(&a));
    let keep = p[0];
    r.tier.finish(&mut a);
    r.tier.pool.drop(keep).unwrap();
    assert!(r.tier.idle());
}

/// Upstream: `kv_tier_digest_test.zig:6  test "ranks holding different dirty
/// pages are told apart by the digest"`.
#[test]
fn ranks_holding_different_dirty_pages_are_told_apart_by_the_digest() {
    let mut a = Tier::init(vec![0u8; 32], 4, 8).unwrap();
    let mut b = Tier::init(vec![0u8; 32], 4, 8).unwrap();
    let mut la = Lease::default();
    let mut lb = Lease::default();
    a.reserve(&mut la, 4, 2).unwrap();
    a.cover(&mut la, 4, None).unwrap();
    b.reserve(&mut lb, 4, 2).unwrap();
    b.cover(&mut lb, 4, None).unwrap();
    let ids = la.pages.ids.clone();
    assert_eq!(ids, lb.pages.ids);
    for i in [1u32, 2] {
        a.pin(&mut la, ids[i as usize]).unwrap();
        b.pin(&mut lb, ids[i as usize]).unwrap();
    }
    assert_eq!(a.digest(), b.digest());
    a.mark_dirty(&la, ids[1]).unwrap(); // a's rows are not in its store; b's still are
    assert_ne!(a.digest(), b.digest());
    b.mark_dirty(&lb, ids[2]).unwrap(); // both hold one unflushed page, a different one
    assert_ne!(a.digest(), b.digest());
    b.sync(ids[2]);
    a.sync(ids[1]);
    assert_eq!(a.digest(), b.digest());
    b.finish(&mut lb);
    a.finish(&mut la);
}
} // mod kv_tier
