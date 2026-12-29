//! The page pool's own host walks: layout arithmetic, the load plan, leases,
//! tables, runs, store holds and reclaim.
//!
//! Port of `zig/src/core/kv_pool_test.zig` (538 lines, 22 tests). Twenty-one
//! walks are mirrored here; the FailingAllocator OOM sweep at
//! `kv_pool_test.zig:289` is excluded because safe Rust allocations cannot be
//! injected to fail at chosen indices (`Vec` growth aborts on OOM).
//!
//! Adaptations:
//! - `Pool::init` takes no allocator and returns `Pool` (not an error union).
//! - `Table` is a trait implemented by the test tables (upstream's ctx + write
//!   function pointer); `CoverError::Table` carries the refusal.
//! - `Reclaim` hooks use [`Reclaim::call_releasing`] to name pool pages for
//!   release after the callback returns, since the pool owns its chain and
//!   cannot be re-entered safely (upstream's ctx carries a `*Pool`).
//! - `adopt` cannot fail (infallible `Vec` growth), so the table-failure walk's
//!   growth helper is unchanged and no OOM rollback arm exists.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use tensorfold_core::kv_pool::{
    self as kv, Budget, CoverError, Layout, Lease, Plan, Pool, Table,
};
use tensorfold_core::kv_reclaim::Reclaim;

const MIB: u64 = 1 << 20;

/// Nemotron 3.5 Lightning on CUDA (kv_pool_test.zig:12).
fn nemotron() -> Layout {
    Layout {
        fixed_bytes: 64 * MIB,
        token_bytes: 7 << 10,
        page_tokens: 512,
        snap_bytes: 48 * MIB,
        run_bytes: 0,
        full_layers: 0,
        window: None,
    }
}

fn layout(fixed_bytes: u64, token_bytes: u64, page_tokens: u32, snap_bytes: u64, run_bytes: u64) -> Layout {
    Layout {
        fixed_bytes,
        token_bytes,
        page_tokens,
        snap_bytes,
        run_bytes,
        full_layers: 0,
        window: None,
    }
}

/// Upstream: `kv_pool_test.zig:18  test "a 2,048-token prompt with 4,096 reply
/// tokens and a 16-row window reserves 13 pages of 512 rows, 45.5 MiB"`.
#[test]
fn a_2048_token_prompt_with_4096_reply_tokens_and_a_16_row_window_reserves_13_pages_of_512_rows_45_5_mib() {
    let l = nemotron();
    assert_eq!(3584 * 1024, l.page_bytes());
    assert_eq!(13, l.need(2048, 4096, 16));
    assert_eq!(45 * MIB + MIB / 2, 13 * l.page_bytes());
    assert_eq!(12, l.need(2000, 4096, 16));
    assert_eq!(1, l.need(1, 0, 16));
    assert_eq!(2, l.need(497, 0, 16));
    assert_eq!(1, l.need(496, 0, 16));
}

/// Upstream: `kv_pool_test.zig:28  test "the plan: the room pays the engine's
/// own sequence, the other streams' fixed parts, slots and copied KV, then pages"`.
#[test]
fn the_plan_the_room_pays_the_engines_own_sequence_the_other_streams_fixed_parts_slots_and_copied_kv_then_pages() {
    let g: u64 = 1 << 30;
    let l = nemotron();
    let p = kv::plan(
        &l,
        &Budget { room: 40 * g, engine: g, lanes: 4, cache: 2 * g, ..Budget::default() },
    )
    .unwrap();
    assert_eq!(4, p.lanes);
    assert_eq!(21, p.snaps);
    assert_eq!(2 * g - 21 * 48 * MIB, p.copied);
    assert_eq!(((40 * g - g - 3 * 64 * MIB - 2 * g) / l.page_bytes()) as usize, p.pages);
    let named = kv::plan(
        &l,
        &Budget { room: 40 * g, engine: g, lanes: 1, cache: 2 * g, snaps: Some(4), ..Budget::default() },
    )
    .unwrap();
    assert_eq!(4, named.snaps);
    assert_eq!(2 * g - 4 * 48 * MIB, named.copied);
    let none = kv::plan(
        &l,
        &Budget { room: 40 * g, engine: g, lanes: 2, ..Budget::default() },
    )
    .unwrap();
    assert_eq!(0, none.snaps);
    assert_eq!(0, none.copied);
    assert_eq!(((39 * g - 64 * MIB) / l.page_bytes()) as usize, none.pages);
    let small = 2 * g + 2 * (64 * MIB + l.page_bytes()) + MIB;
    assert_eq!(
        3,
        kv::plan(
            &l,
            &Budget { room: small, engine: 2 * g, lanes: 8, ..Budget::default() }
        )
        .unwrap()
        .lanes
    );
    assert_eq!(
        kv::plan(
            &l,
            &Budget { room: small, engine: 2 * g, lanes: 8, fixed: true, ..Budget::default() }
        ),
        Err(kv::Error::TooMany)
    );
    assert_eq!(
        kv::plan(
            &l,
            &Budget { room: g, engine: 2 * g, lanes: 1, ..Budget::default() }
        ),
        Err(kv::Error::NoStream)
    );
    let tight = kv::plan(
        &l,
        &Budget {
            room: small - MIB + 200 * MIB,
            engine: 2 * g,
            lanes: 3,
            cache: 16 * g,
            ..Budget::default()
        },
    )
    .unwrap();
    assert_eq!(2, tight.pages);
    assert_eq!(2, tight.snaps);
    assert_eq!(104 * MIB, tight.copied);
    let bounded = kv::plan(
        &l,
        &Budget {
            room: 40 * g,
            engine: g,
            lanes: 4,
            window: 16384 + 16,
            ..Budget::default()
        },
    )
    .unwrap();
    assert_eq!(3 * 33, bounded.pages);
    assert_eq!(kv::split(2 * g, 48 * MIB, None).snaps, p.snaps);
    assert_eq!(kv::MOST_SNAPS, kv::split(16 * g, 48 * MIB, Some(1000)).snaps);
}

/// Upstream: `kv_pool_test.zig:59  test "a family without snapshot slots
/// (snap_bytes 0) keeps its whole cache as copied rows beside the pages"`.
#[test]
fn a_family_without_snapshot_slots_keeps_its_whole_cache_as_copied_rows_beside_the_pages() {
    let g: u64 = 1 << 30;
    let copies = layout(180 * MIB, 13_056, 512, 0, 0);
    let s = kv::split(16 * g, 0, None);
    assert_eq!(0, s.snaps);
    assert_eq!(16 * g, s.copied);
    assert_eq!(16 * g, kv::split(16 * g, 0, Some(4)).copied);
    let p = kv::plan(
        &copies,
        &Budget { room: 60 * g, engine: 0, lanes: 4, cache: 16 * g, ..Budget::default() },
    )
    .unwrap();
    assert_eq!(0, p.snaps);
    assert_eq!(16 * g, p.copied);
    assert_eq!(((44 * g - 3 * 180 * MIB) / copies.page_bytes()) as usize, p.pages);
}

/// Upstream: `kv_pool_test.zig:73  test "the engine's own sequence on pages: a
/// window of them comes first, then the others' fixed parts, the cache, the rest"`.
#[test]
fn the_engines_own_sequence_on_pages_a_window_of_them_comes_first_then_the_others_fixed_parts_the_cache_the_rest() {
    let g: u64 = 1 << 30;
    let glm = layout(180 * MIB, 13_056, 512, 0, 0);
    let window: u64 = 1_048_576 + 8;
    let floor = glm.pages(window) as u64 * glm.page_bytes();
    assert_eq!(2049, glm.pages(window));
    let p = kv::plan(
        &glm,
        &Budget {
            room: 24 * g,
            engine: 0,
            lanes: 4,
            cache: 8 * g,
            window,
            engine_paged: true,
            ..Budget::default()
        },
    )
    .unwrap();
    assert_eq!(4, p.lanes);
    assert_eq!(8 * g, p.copied);
    assert_eq!(((16 * g - 3 * 180 * MIB) / glm.page_bytes()) as usize, p.pages);
    let each = 180 * MIB + glm.page_bytes();
    let tight = kv::plan(
        &glm,
        &Budget {
            room: floor + 3 * each + g,
            engine: 0,
            lanes: 4,
            cache: 16 * g,
            window,
            engine_paged: true,
            ..Budget::default()
        },
    )
    .unwrap();
    assert_eq!(g, tight.copied);
    assert_eq!(2049 + 3, tight.pages);
    assert_eq!(
        kv::plan(
            &glm,
            &Budget { room: floor - 1, engine: 0, lanes: 4, window, engine_paged: true, ..Budget::default() }
        ),
        Err(kv::Error::NoStream)
    );
    let alone = kv::plan(
        &glm,
        &Budget { room: floor + each - 1, engine: 0, lanes: 4, window, engine_paged: true, ..Budget::default() },
    )
    .unwrap();
    assert_eq!(1, alone.lanes);
    assert_eq!(2049, alone.pages);
    assert_eq!(
        kv::plan(
            &glm,
            &Budget {
                room: floor + each - 1,
                engine: 0,
                lanes: 4,
                fixed: true,
                window,
                engine_paged: true,
                ..Budget::default()
            }
        ),
        Err(kv::Error::TooMany)
    );
    let bounded = kv::plan(
        &glm,
        &Budget {
            room: 100 * g,
            engine: 0,
            lanes: 2,
            window: 8192 + 8,
            engine_paged: true,
            ..Budget::default()
        },
    )
    .unwrap();
    assert_eq!(2 * 17, bounded.pages);
    let room = floor + 3 * each + 8 * g;
    assert!(kv::holds(
        &glm,
        &Budget { room, engine: 0, lanes: 4, cache: 8 * g, window, engine_paged: true, ..Budget::default() }
    ));
    assert!(!kv::holds(
        &glm,
        &Budget { room: room - 1, engine: 0, lanes: 4, cache: 8 * g, window, engine_paged: true, ..Budget::default() }
    ));
    assert!(!kv::holds(
        &glm,
        &Budget { room: floor - 1, engine: 0, lanes: 1, window, engine_paged: true, ..Budget::default() }
    ));
    assert_eq!(
        8 * g,
        kv::plan(
            &glm,
            &Budget { room, engine: 0, lanes: 4, cache: 8 * g, window, engine_paged: true, ..Budget::default() }
        )
        .unwrap()
        .copied
    );
}

/// Upstream: `kv_pool_test.zig:107  test "the engine's own sequence on pages:
/// the windows the room would hold come before the cache"`.
#[test]
fn the_engines_own_sequence_on_pages_the_windows_the_room_would_hold_come_before_the_cache() {
    let g: u64 = 1 << 30;
    let tp2 = layout(180 * MIB, 13_056, 512, 0, 0);
    let tp3 = layout(131 * MIB, 13_056, 512, 0, 0);
    let page = tp2.page_bytes();
    let short: u64 = 131_072 + 8;
    let room2 = 9 * g + g / 2;
    let p = kv::plan(
        &tp2,
        &Budget { room: room2, engine: 0, lanes: 4, cache: 16 * g, window: short, engine_paged: true, ..Budget::default() },
    )
    .unwrap();
    assert_eq!(4, p.lanes);
    assert_eq!(4 * 257, p.pages);
    assert_eq!(room2 - 4 * 257 * page - 3 * 180 * MIB, p.copied);
    assert!(kv::holds(
        &tp2,
        &Budget { room: room2, engine: 0, lanes: 4, cache: p.copied, window: short, engine_paged: true, ..Budget::default() }
    ));
    assert!(!kv::holds(
        &tp2,
        &Budget { room: room2, engine: 0, lanes: 4, cache: p.copied + 1, window: short, engine_paged: true, ..Budget::default() }
    ));
    let long: u64 = 1_048_576 + 8;
    let each = 180 * MIB + page;
    let one = kv::plan(
        &tp2,
        &Budget {
            room: 2049 * page + 7 * each + g,
            engine: 0,
            lanes: 8,
            cache: 16 * g,
            window: long,
            engine_paged: true,
            ..Budget::default()
        },
    )
    .unwrap();
    assert_eq!(8, one.lanes);
    assert_eq!(2049 + 7, one.pages);
    assert_eq!(g, one.copied);
    let room3 = 38 * g;
    let t = kv::plan(
        &tp3,
        &Budget { room: room3, engine: 0, lanes: 8, cache: 16 * g, window: long, engine_paged: true, ..Budget::default() },
    )
    .unwrap();
    assert_eq!(8, t.lanes);
    assert_eq!(2 * 2049, t.pages);
    assert_eq!(room3 - 2 * 2049 * page - 7 * 131 * MIB, t.copied);
}

/// Upstream: `kv_pool_test.zig:137  test "the engine's own sequence on pages:
/// an asked cache comes before every window but the engine's own"`.
#[test]
fn the_engines_own_sequence_on_pages_an_asked_cache_comes_before_every_window_but_the_engines_own() {
    let g: u64 = 1 << 30;
    let tp3 = layout(291 * MIB, 13_056, 512, 0, 0);
    let page = tp3.page_bytes();
    let long: u64 = 1_048_576 + 8;
    let room = 40 * g;
    let unasked = kv::plan(
        &tp3,
        &Budget { room, engine: 0, lanes: 4, cache: 16 * g, window: long, engine_paged: true, ..Budget::default() },
    )
    .unwrap();
    assert_eq!(3 * 2049, unasked.pages);
    assert_eq!(room - 3 * 2049 * page - 3 * 291 * MIB, unasked.copied);
    assert_eq!(16 * g - unasked.copied, unasked.taken);
    let asked = kv::plan(
        &tp3,
        &Budget {
            room,
            engine: 0,
            lanes: 4,
            cache: 4 * g,
            window: long,
            engine_paged: true,
            asked: true,
            ..Budget::default()
        },
    )
    .unwrap();
    assert_eq!(4, asked.lanes);
    assert_eq!(4 * g, asked.copied);
    assert_eq!(0, asked.taken);
    assert_eq!(((room - 3 * 291 * MIB - 4 * g) / page) as usize, asked.pages);
    let shared = kv::plan(
        &tp3,
        &Budget {
            room,
            engine: 0,
            lanes: 4,
            cache: 4 * g,
            window: long,
            engine_paged: true,
            kept_ppm: 1_000_000,
            asked: true,
            ..Budget::default()
        },
    )
    .unwrap();
    assert_eq!(4 * g, shared.kept);
    assert_eq!(
        kv::plan(
            &tp3,
            &Budget {
                room,
                engine: 0,
                lanes: 4,
                cache: 16 * g,
                window: long,
                engine_paged: true,
                kept_ppm: 1_000_000,
                ..Budget::default()
            }
        )
        .unwrap()
        .pages,
        shared.pages
    );
    let mut last: u64 = 0;
    let mut r: u64 = 14 * g;
    while r <= 64 * g {
        let p = kv::plan(
            &tp3,
            &Budget {
                room: r,
                engine: 0,
                lanes: 4,
                cache: 4 * g,
                window: long,
                engine_paged: true,
                asked: true,
                ..Budget::default()
            },
        )
        .unwrap();
        assert!(p.copied >= last);
        last = p.copied;
        r += 64 * MIB;
    }
    let edge = 2049 * page + 3 * (291 * MIB + page) + 4 * g;
    assert!(kv::holds(
        &tp3,
        &Budget { room: edge, engine: 0, lanes: 4, cache: 4 * g, window: long, engine_paged: true, asked: true, ..Budget::default() }
    ));
    assert!(!kv::holds(
        &tp3,
        &Budget { room: edge - 1, engine: 0, lanes: 4, cache: 4 * g, window: long, engine_paged: true, asked: true, ..Budget::default() }
    ));
    assert_eq!(
        4 * g,
        kv::plan(
            &tp3,
            &Budget { room: edge, engine: 0, lanes: 4, cache: 4 * g, window: long, engine_paged: true, asked: true, ..Budget::default() }
        )
        .unwrap()
        .copied
    );
}

/// Upstream: `kv_pool_test.zig:174  test "a cache holds when the room past the
/// engine and every stream's fixed part and page is at least its bytes"`.
#[test]
fn a_cache_holds_when_the_room_past_the_engine_and_every_streams_fixed_part_and_page_is_at_least_its_bytes() {
    let g: u64 = 1 << 30;
    let l = nemotron();
    let streams = 3 * (64 * MIB + l.page_bytes());
    assert!(kv::holds(
        &l,
        &Budget { room: g + streams + 16 * g, engine: g, lanes: 4, cache: 16 * g, ..Budget::default() }
    ));
    assert!(!kv::holds(
        &l,
        &Budget { room: g + streams + 16 * g - 1, engine: g, lanes: 4, cache: 16 * g, ..Budget::default() }
    ));
    let p = kv::plan(
        &l,
        &Budget { room: g + streams + 16 * g, engine: g, lanes: 4, cache: 16 * g, ..Budget::default() },
    )
    .unwrap();
    assert_eq!(16 * g, p.snaps as u64 * l.snap_bytes + p.copied);
    assert!(!kv::holds(
        &l,
        &Budget { room: g, engine: 2 * g, lanes: 4, cache: 0, ..Budget::default() }
    ));
}

/// Upstream: `kv_pool_test.zig:184  test "a promise holds pages from every
/// other lease, take turns it into pages, finish gives all of it back"`.
#[test]
fn a_promise_holds_pages_from_every_other_lease_take_turns_it_into_pages_finish_gives_all_of_it_back() {
    let mut p = Pool::init(8, 100);
    let mut a = Lease::default();
    let mut b = Lease::default();
    p.promise(&mut a, 5).unwrap();
    assert_eq!(3, p.available());
    assert_eq!(p.promise(&mut b, 4), Err(kv::LaneMemory));
    assert_eq!(0, b.promised);
    p.cover(&mut a, 3, None).unwrap();
    assert_eq!(2, a.promised);
    assert_eq!(3, p.available());
    assert!(matches!(p.cover(&mut a, 6, None), Err(CoverError::PastReservation)));
    assert_eq!(3, a.ids.len());
    assert_eq!(2, a.promised);
    p.finish(&mut a);
    p.promise(&mut b, 8).unwrap();
    p.cover(&mut b, 8, None).unwrap();
    assert_eq!(0, p.available());
    p.finish(&mut b);
    assert!(p.idle());
    assert_eq!(8, p.nfree);
}

/// Upstream: `kv_pool_test.zig:208  test "a page released with no holder is
/// refused, and so is a store's release of a page only a stream holds"`.
#[test]
fn a_page_released_with_no_holder_is_refused_and_so_is_a_stores_release_of_a_page_only_a_stream_holds() {
    let mut p = Pool::init(4, 100);
    assert_eq!(p.drop(2), Err(kv::NotHeld));
    let mut a = Lease::default();
    p.promise(&mut a, 1).unwrap();
    let id = p.take(&mut a).unwrap();
    assert_eq!(p.drop(id), Err(kv::NotHeld));
    p.retain(id);
    p.drop(id).unwrap();
    assert_eq!(p.drop(id), Err(kv::NotHeld));
    p.finish(&mut a);
    assert_eq!(p.drop(id), Err(kv::NotHeld));
    assert!(p.idle());
}

/// Upstream: `kv_pool_test.zig:224  const Tables` (the failing device page
/// tables).
struct Tables {
    writes: usize,
    fail_at: Option<usize>,
    entries: [[u32; 64]; 4],
}

impl Tables {
    fn new(fail_at: Option<usize>) -> Tables {
        Tables { writes: 0, fail_at, entries: [[u32::MAX; 64]; 4] }
    }
}

struct TableRef<'a> {
    tables: &'a RefCell<Tables>,
    k: usize,
}

impl Table for TableRef<'_> {
    fn write(&mut self, ids: &[u32], from: usize) -> Result<(), Box<dyn std::error::Error>> {
        let mut t = self.tables.borrow_mut();
        let fail = t.fail_at == Some(t.writes);
        t.writes += 1;
        if fail {
            return Err("UploadFailed".into());
        }
        t.entries[self.k][from..ids.len()].copy_from_slice(&ids[from..]);
        Ok(())
    }
}

/// Upstream: `kv_pool_test.zig:248  fn growth` (three streams growing in turn,
/// a fourth adopting a page; the first error stops it, the pool left as it was).
fn growth(p: &mut Pool, tables: &RefCell<Tables>, leases: &mut [Lease; 4]) -> Result<(), CoverError> {
    for (i, l) in leases[..3].iter_mut().enumerate() {
        p.promise(l, 4 + i).unwrap();
    }
    for n in 1..5 {
        for (k, l) in leases.iter_mut().take(3).enumerate() {
            let before = (l.ids.len(), l.promised, p.nfree, p.promised);
            let mut table = TableRef { tables, k };
            if let Err(e) = p.cover(l, n, Some(&mut table)) {
                assert_eq!(before, (l.ids.len(), l.promised, p.nfree, p.promised));
                return Err(e);
            }
        }
    }
    p.retain(leases[0].ids[0]);
    let shared = leases[0].ids[0];
    p.adopt(&mut leases[3], &[shared]);
    Ok(())
}

/// Upstream: `kv_pool_test.zig:262  fn settle`.
fn settle(p: &mut Pool, tables: &Tables, leases: &mut [Lease; 4]) {
    for (k, l) in leases.iter_mut().enumerate() {
        let covered = if k < 3 { l.ids.len() } else { 0 };
        assert_eq!(&l.ids[..covered], &tables.entries[k][..covered]);
        p.finish(l);
    }
    assert!(p.idle());
    assert_eq!(p.total(), p.nfree);
}

/// Upstream: `kv_pool_test.zig:272  test "every table upload failure in turn
/// rolls back what it took: nothing leaked, nothing freed twice"`.
#[test]
fn every_table_upload_failure_in_turn_rolls_back_what_it_took_nothing_leaked_nothing_freed_twice() {
    let mut k: usize = 0;
    loop {
        let mut p = Pool::init(16, 100);
        let tables = RefCell::new(Tables::new(Some(k)));
        let mut leases = [Lease::default(), Lease::default(), Lease::default(), Lease::default()];
        let failed = match growth(&mut p, &tables, &mut leases) {
            Ok(()) => false,
            Err(e) => {
                assert_eq!(e.to_string(), "UploadFailed");
                true
            }
        };
        settle(&mut p, &tables.borrow(), &mut leases);
        if !failed {
            break;
        }
        k += 1;
    }
    assert_eq!(12, k);
}

/// Upstream: `kv_pool_test.zig:305  test "a promise that does not fit asks the
/// store to reclaim first, and fails only when it still does not fit"`.
#[test]
fn a_promise_that_does_not_fit_asks_the_store_to_reclaim_first_and_fails_only_when_it_still_does_not_fit() {
    let mut p = Pool::init(4, 100);
    struct Kept {
        held: Rc<RefCell<Vec<u32>>>,
    }
    impl Reclaim for Kept {
        fn call(&mut self, _want: usize) -> bool {
            self.held.borrow_mut().clear();
            true
        }
        fn call_releasing(&mut self, _want: usize, release: &mut Vec<u32>) -> bool {
            let mut h = self.held.borrow_mut();
            release.append(&mut *h);
            true
        }
    }
    let held = Rc::new(RefCell::new(Vec::new()));
    let store = Kept { held: Rc::clone(&held) };
    let mut a = Lease::default();
    p.promise(&mut a, 3).unwrap();
    p.cover(&mut a, 3, None).unwrap();
    for id in a.ids.clone() {
        p.retain(id);
        held.borrow_mut().push(id);
    }
    p.finish(&mut a);
    assert_eq!(1, p.available());
    assert_eq!(3, p.reclaimable());
    assert!(p.fits(4) && !p.fits(5));
    p.join_reclaim(Box::new(store)).unwrap();
    let mut b = Lease::default();
    assert_eq!(p.promise(&mut b, 5), Err(kv::LaneMemory));
    assert_eq!(0, b.promised);
    p.promise(&mut b, 4).unwrap();
    p.finish(&mut b);
    assert!(p.idle());
}

/// Upstream: `kv_pool_test.zig:339  test "a run: consecutive pages from the
/// top, from the stream's promise, back whole; KV pages fill from the bottom"`.
#[test]
fn a_run_consecutive_pages_from_the_top_from_the_streams_promise_back_whole_kv_pages_fill_from_the_bottom() {
    let mut p = Pool::init(10, 1);
    let l = layout(0, 1, 4, 0, 9);
    assert_eq!(3, l.run_pages());
    assert_eq!(1 + 3, l.need(1, 0, 0));
    let mut x = Lease::default();
    p.promise(&mut x, l.need(5, 0, 0)).unwrap();
    assert_eq!(Some(7), p.claim_run(&mut x, 3));
    assert_eq!(2, x.promised);
    p.cover(&mut x, 2, None).unwrap();
    assert_eq!(0, x.ids[0]);
    assert_eq!(1, x.ids[1]);
    assert_eq!(5, p.available());
    assert_eq!(0, p.reclaimable());
    let mut y = Lease::default();
    assert_eq!(None, p.claim_run(&mut y, 3));
    p.promise(&mut y, 4).unwrap();
    assert_eq!(Some(4), p.claim_run(&mut y, 3));
    let mut z = Lease::default();
    p.promise(&mut z, 1).unwrap();
    p.cover(&mut z, 1, None).unwrap();
    assert_eq!(None, p.find_run(2));
    p.release_run(7, 3);
    assert_eq!(Some(7), p.find_run(3));
    p.release_run(4, 3);
    p.finish(&mut x);
    p.finish(&mut y);
    p.finish(&mut z);
    assert!(p.idle());
    assert_eq!(10, p.available());
}

/// Upstream: `kv_pool_test.zig:375  test "coverRun: a lease's pages as one run
/// from a multiple of the alignment while one is free, else scattered"`.
#[test]
fn cover_run_a_leases_pages_as_one_run_from_a_multiple_of_the_alignment_while_one_is_free_else_scattered() {
    let mut p = Pool::init(10, 1);
    let mut x = Lease::default();
    p.promise(&mut x, 3).unwrap();
    p.cover_run(&mut x, 3, 4, None).unwrap();
    assert_eq!(x.ids, [4, 5, 6]);
    assert_eq!(0, x.promised);
    let mut y = Lease::default();
    p.promise(&mut y, 2).unwrap();
    p.cover_run(&mut y, 2, 4, None).unwrap();
    assert_eq!(y.ids, [8, 9]);
    let mut z = Lease::default();
    p.promise(&mut z, 1).unwrap();
    p.cover(&mut z, 1, None).unwrap();
    let mut w = Lease::default();
    p.promise(&mut w, 2).unwrap();
    p.cover_run(&mut w, 2, 4, None).unwrap();
    assert_eq!(w.ids, [1, 2]);
    p.finish(&mut w);
    p.finish(&mut x);
    p.promise(&mut w, 4).unwrap();
    p.cover_run(&mut w, 4, 1, None).unwrap();
    assert_eq!(w.ids, [4, 5, 6, 7]);
    p.finish(&mut w);
    p.finish(&mut y);
    p.finish(&mut z);
    assert!(p.idle());
    assert_eq!(10, p.available());
}

/// Upstream: `kv_pool_test.zig:407  test "the plan with a run: each stream pays
/// its run's pages beside its first page, the window bound adds them"`.
#[test]
fn the_plan_with_a_run_each_stream_pays_its_runs_pages_beside_its_first_page_the_window_bound_adds_them() {
    let g: u64 = 1 << 30;
    let mut l = nemotron();
    l.run_bytes = 10 * l.page_bytes() - 1;
    let p = kv::plan(
        &l,
        &Budget { room: 40 * g, engine: g, lanes: 4, window: 16384 + 16, ..Budget::default() },
    )
    .unwrap();
    assert_eq!(3 * (33 + 10), p.pages);
    let small = 2 * g + 2 * (64 * MIB + 11 * l.page_bytes()) + MIB;
    assert_eq!(
        3,
        kv::plan(
            &l,
            &Budget { room: small, engine: 2 * g, lanes: 8, ..Budget::default() }
        )
        .unwrap()
        .lanes
    );
    assert_eq!(nemotron().need(2048, 4096, 16) + 10, l.need(2048, 4096, 16));
}

/// Upstream: `kv_pool_test.zig:418  test "combined page plan: the engine window
/// comes before extra streams and their recurrent runs"`.
#[test]
fn combined_page_plan_the_engine_window_comes_before_extra_streams_and_their_recurrent_runs() {
    let l = layout(10, 3, 4, 0, 13);
    let b = Budget {
        room: 152,
        engine: 5,
        lanes: 3,
        fixed: true,
        cache: 19,
        window: 9,
        engine_paged: true,
        ..Budget::default()
    };
    let p = kv::plan(&l, &b).unwrap();
    assert_eq!(3, p.lanes);
    assert_eq!(9, p.pages);
    assert_eq!(19, p.copied);
    assert!(kv::holds(&l, &b));
    let mut tight = b;
    tight.room -= 1;
    assert_eq!(18, kv::plan(&l, &tight).unwrap().copied);
    assert!(!kv::holds(&l, &tight));
    tight.room = 132;
    assert_eq!(kv::plan(&l, &tight), Err(kv::Error::TooMany));
    tight.room = 40;
    assert_eq!(kv::plan(&l, &tight), Err(kv::Error::NoStream));
    assert!(!kv::holds(&l, &tight));
}

/// Upstream: `kv_pool_test.zig:437  test "combined page cap: all three windows
/// and only the two extra streams' recurrent runs"`.
#[test]
fn combined_page_cap_all_three_windows_and_only_the_two_extra_streams_recurrent_runs() {
    let l = layout(10, 3, 4, 0, 13);
    let mut b = Budget {
        room: 1000,
        engine: 5,
        lanes: 3,
        window: 9,
        engine_paged: true,
        ..Budget::default()
    };
    assert_eq!(13, kv::plan(&l, &b).unwrap().pages);
    b.lanes = 1;
    assert_eq!(3, kv::plan(&l, &b).unwrap().pages);
    b.lanes = 3;
    b.engine_paged = false;
    assert_eq!(10, kv::plan(&l, &b).unwrap().pages);
}

/// Upstream: `kv_pool_test.zig:449  test "TF_KV_SHARE's plan: the cache's kept
/// share becomes pool pages past the windows, the rest stays copies"`.
#[test]
fn tf_kv_shares_plan_the_caches_kept_share_becomes_pool_pages_past_the_windows_the_rest_stays_copies() {
    let l = layout(10, 3, 4, 0, 0);
    let b = Budget {
        room: 10_000,
        engine: 5,
        lanes: 3,
        cache: 120,
        window: 9,
        engine_paged: true,
        ..Budget::default()
    };
    let copies = kv::plan(&l, &b).unwrap();
    let mut shared = b;
    shared.kept_ppm = 500_000;
    let pages = kv::plan(&l, &shared).unwrap();
    assert_eq!(copies.lanes, pages.lanes);
    assert_eq!(copies.copied - 60, pages.copied);
    assert_eq!(copies.pages + 60 / l.page_bytes() as usize, pages.pages);
    assert_eq!(60, pages.kept);
    shared.kept_ppm = 0;
    assert_eq!(copies, kv::plan(&l, &shared).unwrap());
}

/// Upstream: `kv_pool_test.zig:464  test "the store holds free pages itself:
/// never promised ones, released back to the free list"`.
#[test]
fn the_store_holds_free_pages_itself_never_promised_ones_released_back_to_the_free_list() {
    let mut p = Pool::init(4, 1);
    let mut l = Lease::default();
    p.promise(&mut l, 2).unwrap();
    let mut ids = [0u32; 2];
    assert!(p.hold(&mut ids));
    assert!(!p.hold(&mut ids[..1]));
    assert_eq!(2, p.census().kept);
    for id in ids {
        p.release(id);
    }
    p.finish(&mut l);
    assert!(p.idle());
    assert_eq!(4, p.available());
}

/// Upstream: `kv_pool_test.zig:479  const Shed`.
struct Shed {
    kept: Rc<RefCell<Vec<u32>>>,
    calls: Rc<Cell<usize>>,
}

impl Reclaim for Shed {
    fn call(&mut self, _want: usize) -> bool {
        self.calls.set(self.calls.get() + 1);
        self.kept.borrow_mut().clear();
        true
    }
    fn call_releasing(&mut self, _want: usize, release: &mut Vec<u32>) -> bool {
        self.calls.set(self.calls.get() + 1);
        let mut k = self.kept.borrow_mut();
        release.append(&mut *k);
        !release.is_empty()
    }
}

/// Upstream: `kv_pool_test.zig:491  test "a hold past the free pages asks the
/// store to reclaim first, as a promise does"`.
#[test]
fn a_hold_past_the_free_pages_asks_the_store_to_reclaim_first_as_a_promise_does() {
    let mut p = Pool::init(3, 1);
    let mut old = [0u32; 3];
    assert!(p.hold(&mut old));
    let calls = Rc::new(Cell::new(0));
    let shed = Shed { kept: Rc::new(RefCell::new(old.to_vec())), calls: Rc::clone(&calls) };
    p.join_reclaim(Box::new(shed)).unwrap();
    let mut ids = [0u32; 2];
    assert!(p.hold(&mut ids));
    assert_eq!(1, calls.get());
    for id in ids {
        p.release(id);
    }
    assert!(p.idle());
}

/// Upstream: `kv_pool_test.zig:505  test "TF_KV_SHARE's slots alone (GLM): the
/// cache keeps the slots it holds, the named count at most, and the rest is pages"`.
#[test]
fn tf_kv_shares_slots_alone_the_cache_keeps_the_slots_it_holds_the_named_count_at_most_and_the_rest_is_pages() {
    let g: u64 = 1 << 30;
    let glm = layout(180 * MIB, 13_056, 512, 180 * MIB, 0);
    let b = Budget {
        room: 80 * g,
        engine: 0,
        lanes: 4,
        cache: g,
        snaps: Some(16),
        window: 262_144 + 8,
        engine_paged: true,
        slots_only: true,
        ..Budget::default()
    };
    let p = kv::plan(&glm, &b).unwrap();
    assert_eq!(5, p.snaps);
    assert_eq!(0, p.copied);
    assert_eq!(g - 5 * 180 * MIB, p.kept);
    let mut two = b;
    two.snaps = Some(2);
    let q = kv::plan(&glm, &two).unwrap();
    assert_eq!(2, q.snaps);
    assert_eq!(g - 2 * 180 * MIB, q.kept);
    let mut copies = two;
    copies.slots_only = false;
    let r = kv::plan(&glm, &copies).unwrap();
    assert_eq!(2, r.snaps);
    assert_eq!(g - 2 * 180 * MIB, r.copied);
    assert_eq!(0, r.kept);
    assert!(q.pages > r.pages && q.pages > p.pages);
    let mut many = b;
    many.snaps = Some(100);
    many.cache = 16 * g;
    assert_eq!(kv::MOST_SNAPS, kv::plan(&glm, &many).unwrap().snaps);
}

/// Upstream: `kv_pool_test.zig:531  test "kv safety: Qwen flag-unset plan keeps
/// main's window and run figures at one and eight streams"`.
#[test]
fn kv_safety_qwen_flag_unset_plan_keeps_mains_window_and_run_figures_at_one_and_eight_streams() {
    let l = layout(32, 2, 16, 0, 64);
    for lanes in [1u32, 8] {
        for all in [false, true] {
            let p = kv::plan(
                &l,
                &Budget { room: 10000, engine: 0, lanes, fixed: true, window: 128, engine_paged: all, ..Budget::default() },
            )
            .unwrap();
            let expected: usize = if lanes == 1 {
                if all { 8 } else { 0 }
            } else if all {
                78
            } else {
                70
            };
            assert_eq!(Plan { lanes, snaps: 0, copied: 0, pages: expected, kept: 0, taken: 0 }, p);
        }
    }
}
