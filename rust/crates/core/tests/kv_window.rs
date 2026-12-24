//! A stream's window pages over a real pool: the checkpoints' geometry, the
//! live bound, band tables, keeps, resumes.
//!
//! Port of `zig/src/core/kv_window_test.zig` (266 lines, 9 walks). All nine
//! walks are mirrored.
//!
//! Adaptations:
//! - No allocator arguments: `parts` returns owned [`Band`]s, whose ids drop
//!   automatically instead of being freed by a deferred loop.
//! - The device table is a [`Tables`] impl (upstream's ctx + write pointer);
//!   its `UploadFailed` refusal is a boxed error checked by name.
//! - The kept-page store names its page in the pool's release queue
//!   ([`Reclaim::call_releasing`]) instead of holding a `*Pool` and calling
//!   `release` from inside the callback; the pool gives the page back right
//!   after the callback, before the promise is retried.
//! - `resumeAt` is `resume_at`; `Window` is built by literal without a
//!   partial default for `Geometry`.

mod kv_window {

use std::cell::RefCell;
use std::rc::Rc;

use tensorfold_core::kv_pool::{Lease, Pool};
use tensorfold_core::kv_pool_retire as retirement;
use tensorfold_core::kv_reclaim::Reclaim;
use tensorfold_core::kv_window::{self as win, Band, Geometry, Tables, Window};

/// Upstream: `kv_window_test.zig:9  test "the checkpoints' sliding layers
/// fill their pages: Gemma 4 31B and Kolibri-1 exactly, Gemma 4 26B-A4B with
/// a fifth spare"`.
#[test]
fn the_checkpoints_sliding_layers_fill_their_pages_gemma_4_31b_and_kolibri_1_exactly_gemma_4_26b_a4b_with_a_fifth_spare() {
    let g31 = win::geometry(1024, 1, 256, 50, 2 * 16 * 256 * 2, 256 * 10 * 2 * 4 * 512 * 2).unwrap();
    assert_eq!(g31.per_band, 5);
    assert_eq!(g31.bands, 10);
    assert_eq!(g31.padding, 0);
    let kolibri = win::geometry(513, 64, 512, 40, 2 * 4 * 128 * 2, 512 * 10 * 2 * 4 * 128 * 2).unwrap();
    assert_eq!(kolibri.per_band, 10);
    assert_eq!(kolibri.bands, 4);
    assert_eq!(kolibri.padding, 0);
    let g26 = win::geometry(1024, 1, 256, 25, 2 * 8 * 256 * 2, 256 * 5 * 2 * 2 * 512 * 2).unwrap();
    assert_eq!(g26.per_band, 2);
    assert_eq!(g26.bands, 13);
    assert_eq!(g26.padding, 1 << 20); // of 5 MiB
    expect_error(
        win::geometry(1024, 1, 256, 4, 1 << 20, 1 << 20),
        "WindowPageTooSmall",
    );
}

/// Upstream: `kv_window_test.zig:25  test "a forward at c loads from first(c):
/// the window's first key, rounded down to the kernels' widest tile"`.
#[test]
fn a_forward_at_c_loads_from_first_c_the_windows_first_key_rounded_down_to_the_kernels_widest_tile() {
    let g = win::geometry(1024, 64, 256, 1, 8, 2048).unwrap();
    assert_eq!(win::first(g, 0), 0);
    assert_eq!(win::first(g, 1023), 0);
    assert_eq!(win::first(g, 1024), 0); // key 1, rounded to 0
    assert_eq!(win::first(g, 2000), 960); // key 977
    let one = win::geometry(1024, 1, 256, 1, 8, 2048).unwrap();
    assert_eq!(win::first(one, 2000), 977);
}

/// Each band's table as the device would hold it: logical page j of band b at
/// rows[b][j]. Upstream: `kv_window_test.zig:36  const Device`.
struct Device {
    rows: [[u32; 64]; 2],
    fail: bool,
}

impl Default for Device {
    fn default() -> Self {
        Device {
            rows: [[0xdead; 64]; 2],
            fail: false,
        }
    }
}

impl Tables for Device {
    fn write(&mut self, band: u32, ids: &[u32], from: usize) -> Result<(), Box<dyn std::error::Error>> {
        if self.fail {
            return Err("UploadFailed".into());
        }
        self.rows[band as usize][from..from + ids.len()].copy_from_slice(ids);
        Ok(())
    }
}

fn window(g: Geometry) -> Window {
    Window {
        lease: Lease::default(),
        g,
        low: 0,
    }
}

/// Every page a forward from `k` through `end` can load is held, every band,
/// and its table names it. Upstream: `kv_window_test.zig:50  fn live`.
fn live(w: &Window, d: &Device, k: u32, end: u32) {
    let lo = win::first(w.g, k) / w.g.rows;
    for j in lo..end.div_ceil(w.g.rows) {
        for b in 0..w.g.bands {
            let id = w.lease.ids[j as usize * w.g.bands as usize + b as usize];
            assert_ne!(id, retirement::NONE);
            assert_eq!(id, d.rows[b as usize][j as usize]);
        }
    }
}

/// Upstream: `kv_window_test.zig:59  fn exactPool`.
fn exact_pool(p: &Pool) {
    let mut free = 0usize;
    for (i, r) in p.refs.iter().enumerate() {
        free += usize::from(*r == 0 && !retirement::held(p, i));
    }
    assert_eq!(free, p.nfree);
}

/// A refusal by its upstream error name.
fn expect_error<T: std::fmt::Debug>(result: Result<T, win::Error>, name: &str) {
    let err = result.expect_err("expected a refusal");
    assert_eq!(err.to_string(), name);
}

/// Upstream: `kv_window_test.zig:65  test "a prefill in chunks, then decode:
/// held and unsettled pages stay within the promise, and each band's table
/// follows"`.
#[test]
fn a_prefill_in_chunks_then_decode_held_and_unsettled_pages_stay_within_the_promise_and_each_bands_table_follows() {
    let g = win::geometry(512, 1, 128, 4, 8, 2 * 128 * 8).unwrap(); // two layers a band, two bands
    let mut pool = Pool::init(64, 2 * 128 * 8);
    let mut dev = Device::default();
    let mut w = window(g);
    let bound = win::promise(g, 256, 0);
    pool.promise(&mut w.lease, bound).unwrap();
    let mut token: u64 = 0;
    let mut at: u32 = 0;
    while at < 2048 {
        token += 1;
        // this step's retired pages still owe their promise
        w.step(&mut pool, at, at + 256, token, &mut dev).unwrap();
        let held = w
            .lease
            .ids
            .iter()
            .filter(|id| **id != retirement::NONE)
            .count();
        assert!(held + pool.census().pending <= bound);
        live(&w, &dev, at, at + 256);
        let lo = win::first(g, at) / g.rows;
        for row in &dev.rows {
            for v in &row[..lo as usize] {
                assert_eq!(*v, retirement::NONE);
            }
        }
        // the forward's work is done
        retirement::settle(&mut pool, token).unwrap();
        at += 256;
    }
    for _ in 0..300 {
        // decode, one row a step
        token += 1;
        w.step(&mut pool, at, at + 1, token, &mut dev).unwrap();
        live(&w, &dev, at, at + 1);
        retirement::settle(&mut pool, token).unwrap();
        at += 1;
    }
    exact_pool(&pool);
    assert_eq!(pool.census().pending, 0);
    w.finish(&mut pool);
}

/// Upstream: `kv_window_test.zig:98  test "a keep's parts are each band's
/// pages from first(at), and a resume places copies at their logical index"`.
#[test]
fn a_keeps_parts_are_each_bands_pages_from_first_at_and_a_resume_places_copies_at_their_logical_index() {
    let g = win::geometry(300, 1, 128, 2, 8, 128 * 8).unwrap(); // one layer a band, two bands
    let mut pool = Pool::init(32, 128 * 8);
    let mut dev = Device::default();
    let mut w = window(g);
    pool.promise(&mut w.lease, win::promise(g, 256, 0)).unwrap();
    w.step(&mut pool, 0, 512, 1, &mut dev).unwrap();
    retirement::settle(&mut pool, 1).unwrap();
    // retires pages below first(512) = 213: page 0
    w.step(&mut pool, 512, 700, 2, &mut dev).unwrap();
    retirement::settle(&mut pool, 2).unwrap();
    let out: Vec<Band> = w.parts(700).unwrap(); // rows [401, 700): pages 3 to 5, the last partial
    for (b, o) in out.iter().enumerate() {
        assert_eq!(o.base, 3);
        assert_eq!(o.ids.len(), 3);
        for (k, id) in o.ids.iter().enumerate() {
            let j = 3 + k;
            assert_eq!(*id, w.lease.ids[j * 2 + b]);
        }
    }
    expect_error(w.parts(400), "WindowPagesGone"); // page 0 is gone
    w.finish(&mut pool);

    let mut r = window(g);
    pool.promise(&mut r.lease, win::promise(g, 256, 0)).unwrap();
    r.resume_at(&mut pool, 700, 3, &mut dev).unwrap();
    assert_eq!(r.lease.ids.len(), 12); // 3 pages skipped, 3 taken, a band each
    for id in &r.lease.ids[..6] {
        assert_eq!(*id, retirement::NONE);
    }
    for id in &r.lease.ids[6..] {
        assert_ne!(*id, retirement::NONE);
    }
    assert_eq!(r.lease.ids[6], dev.rows[0][3]);
    assert_eq!(r.lease.ids[7], dev.rows[1][3]);
    // decode on from the resume: nothing below first(700) to retire
    r.step(&mut pool, 700, 701, 3, &mut dev).unwrap();
    retirement::settle(&mut pool, 3).unwrap();
    r.finish(&mut pool);
}

/// Upstream: `kv_window_test.zig:133  test "a step that cannot take a page
/// fails with every count exact, and the window still finishes clean"`.
#[test]
fn a_step_that_cannot_take_a_page_fails_with_every_count_exact_and_the_window_still_finishes_clean() {
    let g = win::geometry(256, 1, 128, 1, 8, 128 * 8).unwrap();
    let mut pool = Pool::init(4, 128 * 8);
    let mut dev = Device::default();
    let mut w = window(g);
    pool.promise(&mut w.lease, 2).unwrap();
    expect_error(w.step(&mut pool, 0, 512, 1, &mut dev), "PastReservation");
    exact_pool(&pool);
    w.finish(&mut pool);
    assert!(pool.idle());
}

/// Upstream: `kv_window_test.zig:146  test "a step that fails to take or to
/// map leaves nothing taken, and its retry is the step it would have been"`.
#[test]
fn a_step_that_fails_to_take_or_to_map_leaves_nothing_taken_and_its_retry_is_the_step_it_would_have_been() {
    let g = win::geometry(256, 1, 128, 2, 8, 128 * 8).unwrap(); // two bands
    let mut pool = Pool::init(16, 128 * 8);
    let mut dev = Device::default();
    let mut w = window(g);
    pool.promise(&mut w.lease, 3).unwrap(); // one band set short of what the step wants
    expect_error(w.step(&mut pool, 0, 256, 1, &mut dev), "PastReservation");
    assert_eq!(w.lease.ids.len(), 0); // no half set of bands
    assert_eq!(w.lease.promised, 3);
    pool.promise(&mut w.lease, 1).unwrap();
    dev.fail = true;
    expect_error(w.step(&mut pool, 0, 256, 2, &mut dev), "UploadFailed");
    assert_eq!(w.lease.ids.len(), 0);
    dev.fail = false;
    w.step(&mut pool, 0, 256, 3, &mut dev).unwrap();
    live(&w, &dev, 0, 256);
    exact_pool(&pool);
    w.finish(&mut pool);
}

/// Upstream: `kv_window_test.zig:167  test "a step that fails while it
/// retires leaves what it retired to the caller's settle, and finish leaves
/// the pool idle"`.
#[test]
fn a_step_that_fails_while_it_retires_leaves_what_it_retired_to_the_callers_settle_and_finish_leaves_the_pool_idle() {
    let g = win::geometry(128, 1, 128, 1, 8, 128 * 8).unwrap();
    let mut pool = Pool::init(16, 128 * 8);
    let mut dev = Device::default();
    let mut w = window(g);
    pool.promise(&mut w.lease, win::promise(g, 256, 0)).unwrap();
    w.step(&mut pool, 0, 512, 1, &mut dev).unwrap();
    retirement::settle(&mut pool, 1).unwrap();
    dev.fail = true; // the retired pages' table write fails
    expect_error(w.step(&mut pool, 400, 401, 2, &mut dev), "UploadFailed");
    assert_eq!(pool.census().pending, 2); // pages 0 and 1: forward 1 may still read them
    expect_error(w.parts(300), "WindowPagesGone"); // its pages are gone
    dev.fail = false;
    // forward 2 never ran: the retry writes their tables
    w.step(&mut pool, 400, 401, 3, &mut dev).unwrap();
    assert_eq!(dev.rows[0][0], retirement::NONE);
    // forward 3 done: every page retired so far is free
    retirement::settle(&mut pool, 3).unwrap();
    assert_eq!(pool.census().pending, 0);
    w.finish(&mut pool);
    assert!(pool.idle());
}

/// Upstream: `kv_window_test.zig:190  test "a step settles nothing: a page
/// retired for forward t stays out of take, runs and available() until
/// settle(t)"`.
#[test]
fn a_step_settles_nothing_a_page_retired_for_forward_t_stays_out_of_take_runs_and_available_until_settle_t() {
    let g = win::geometry(128, 1, 128, 1, 8, 128 * 8).unwrap(); // one band
    let mut pool = Pool::init(8, 128 * 8);
    let mut dev = Device::default();
    let mut w = window(g);
    pool.promise(&mut w.lease, win::promise(g, 128, 0)).unwrap();
    w.step(&mut pool, 0, 128, 4, &mut dev).unwrap();
    retirement::settle(&mut pool, 4).unwrap();
    let mut a = Lease::default();
    pool.promise(&mut a, 1).unwrap();
    let page = pool.take(&mut a).unwrap();
    retirement::retire(&mut pool, &mut a, 0, 5); // forward 5, queued, is the last to read it
    pool.finish(&mut a); // its lease ends; the page still waits for forward 5
    let before = pool.available();
    // the window's step for forward 5: retires its page 0, takes two
    w.step(&mut pool, 256, 384, 5, &mut dev).unwrap();
    for id in &w.lease.ids {
        assert_ne!(*id, page);
    }
    assert!(retirement::held(&pool, page as usize));
    assert_eq!(pool.census().pending, 2); // a's page and the window's page 0
    assert_eq!(before, pool.available());
    for n in 1..=pool.total() {
        if let Some(at) = pool.find_run(n) {
            assert!(page < at || page >= at + n as u32);
        }
    }
    exact_pool(&pool);
    retirement::settle(&mut pool, 5).unwrap(); // forward 5's work is done
    assert!(!retirement::held(&pool, page as usize));
    assert_eq!(pool.census().pending, 0);
    assert_eq!(before + 1, pool.available()); // a's page; the window's comes back as its promise
    exact_pool(&pool);
    w.finish(&mut pool);
}

/// A prompt store that keeps window pages and lets one go when the pool asks.
/// Upstream: `kv_window_test.zig:221  const Kept`.
#[derive(Default)]
struct Kept {
    held: [u32; 4],
    n: usize,
}

struct KeptReclaim {
    state: Rc<RefCell<Kept>>,
}

impl Reclaim for KeptReclaim {
    fn call(&mut self, _want: usize) -> bool {
        // without the pool's release queue this store cannot let a page go
        false
    }

    fn call_releasing(&mut self, _want: usize, release: &mut Vec<u32>) -> bool {
        let mut s = self.state.borrow_mut();
        if s.n == 0 {
            return false;
        }
        s.n -= 1;
        release.push(s.held[s.n]);
        true
    }
}

/// Upstream: `kv_window_test.zig:234  test "a full pool: a kept page the window
/// retires is the store's alone, reclaimed for its credit at settle"`.
#[test]
fn a_full_pool_a_kept_page_the_window_retires_is_the_stores_alone_reclaimed_for_its_credit_at_settle() {
    let g = win::geometry(128, 1, 128, 1, 8, 128 * 8).unwrap();
    let bound = win::promise(g, 128, 0);
    let mut pool = Pool::init(bound, 128 * 8); // room for this window alone
    let store = Rc::new(RefCell::new(Kept::default()));
    pool.join_reclaim(Box::new(KeptReclaim {
        state: Rc::clone(&store),
    }))
    .unwrap();
    let mut dev = Device::default();
    let mut w = window(g);
    pool.promise(&mut w.lease, bound).unwrap();
    w.step(&mut pool, 0, 256, 1, &mut dev).unwrap();
    retirement::settle(&mut pool, 1).unwrap();
    let out = w.parts(128).unwrap(); // a keep at 128: page 0
    pool.retain(out[0].ids[0]);
    {
        let mut s = store.borrow_mut();
        s.held[0] = out[0].ids[0];
        s.n = 1;
    }
    drop(out);
    let mut token: u64 = 1;
    let mut at: u32 = 256;
    while at < 1024 {
        // each step retires a page while the pool has no free page beyond
        // the promise
        token += 1;
        w.step(&mut pool, at, at + 128, token, &mut dev).unwrap();
        // a round's end: no keep or restore holds the store's page
        retirement::settle(&mut pool, token).unwrap();
        assert_eq!(pool.census().pending, 0);
        at += 128;
    }
    assert_eq!(store.borrow().n, 0); // reclaimed for a credit
    w.finish(&mut pool);
    assert!(pool.idle());
    pool.leave_reclaim(0);
}
} // mod kv_window
