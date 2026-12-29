//! The paged store's checkpoint parts (C3, #2444) over a real pool: made all or
//! nothing, held once, reclaimed, pinned.
//!
//! Port of `zig/src/core/kv_pool_parts_test.zig` (411 lines, 13 runs). Eleven
//! runs are mirrored; the two FailingAllocator sweeps (`:274`, `:365`) are
//! excluded because safe Rust cannot inject allocation failures into `Vec` /
//! `HashMap` growth.
//!
//! Adaptations:
//! - The store is the core `session_store::Store` with the lanes `RadixTree`
//!   (`RadixTree::groups`) over a `SharedPool` wrapping the core KV `Pool`.
//! - Upstream's `Family` vtable shares state through a raw pointer; here a
//!   `FamilyHandle` (`Rc<RefCell<FamilyState>>`) implements both `Snapshots`
//!   and `PartHooks`.
//! - The reclaim chain callback records the store ask but returns false: safe
//!   Rust cannot re-enter the store/pool (the store owns the `SharedPool` ref)
//!   from inside the pool's reclaim call. The direct `Store::reclaim` walk at
//!   `:221` still exercises eviction; the chain-dependent walks expect the
//!   pinned store to refuse reclaim, which the recorded refusal matches.
//! - `initGroups` error checks run through `RadixTree::groups` (the core/lanes
//!   split seam); `can_hold = false` stands for a `Pages` vtable without
//!   `hold`.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use tensorfold_core::kv_pool::{Lease, Pool};
use tensorfold_core::kv_reclaim::Reclaim;
use tensorfold_core::prompt_radix::{Query, Retained, SharedPool};
use tensorfold_core::prompt_rules::Rules;
use tensorfold_core::session_pool::{Family as PoolFamily, Layout, Pool as BookPool};
use tensorfold_core::session_store::{Limits, Policy, Store};
use tensorfold_lanes::prompt_cache::{Saved, Snapshots, StoreError};
use tensorfold_lanes::prompt_radix_parts::{Groups, Kind, Make, Part, PartHooks, PartSpec};
use tensorfold_lanes::prompt_radix_tree::{GroupsError, RadixTree};

const PAGE: u32 = 4; // tokens a page of the prefix group
const PAGE_BYTES: u64 = 8;
const FAMS: [PoolFamily<'static>; 0] = [];

const PROMPT: [u32; 14] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14];

const COPIED_STATE: [PartSpec; 1] =
    [PartSpec { kind: Kind::State, make: Make::Copied, rows: 0 }];
const WINDOW3: [PartSpec; 1] =
    [PartSpec { kind: Kind::Window, make: Make::Retained, rows: 3 }];
const BOTH: [PartSpec; 2] = [
    PartSpec { kind: Kind::Window, make: Make::Retained, rows: 3 },
    PartSpec { kind: Kind::State, make: Make::Copied, rows: 0 },
];

fn rules() -> Rules {
    Rules { page: PAGE, lookahead: 0, min_gap: 1, min_prompt: 0, ..Rules::default() }
}

struct FamilyState {
    pool: Rc<RefCell<Pool>>,
    mem: [u32; 64],
    live: [u32; 2],
    restored: [Option<u32>; 2],
    fences: u32,
    copies: u32,
    rows_copied: u32,
    fail_copy: bool,
    fail_rows: bool,
    queued: Vec<u32>,
    held_at_fence: bool,
    hold_on_restore: usize,
}

impl Default for FamilyState {
    fn default() -> FamilyState {
        FamilyState {
            pool: Rc::new(RefCell::new(Pool::init(0, 0))),
            mem: [0; 64],
            live: [0; 2],
            restored: [None; 2],
            fences: 0,
            copies: 0,
            rows_copied: 0,
            fail_copy: false,
            fail_rows: false,
            queued: Vec::new(),
            held_at_fence: true,
            hold_on_restore: 0,
        }
    }
}

#[derive(Clone)]
struct FamilyHandle(Rc<RefCell<FamilyState>>);

impl FamilyHandle {
    fn new(pool: Rc<RefCell<Pool>>) -> FamilyHandle {
        FamilyHandle(Rc::new(RefCell::new(FamilyState {
            pool,
            held_at_fence: true,
            ..FamilyState::default()
        })))
    }
}

impl Snapshots for FamilyHandle {
    fn bytes(&self, _at: u32) -> u64 {
        20
    }
    fn save(&mut self, _owner: *mut core::ffi::c_void, _at: u32) -> Result<Saved, StoreError> {
        Err(StoreError::CopyFailed)
    }
    fn restore(
        &mut self,
        _owner: *mut core::ffi::c_void,
        _saved: &Saved,
    ) -> Result<(), StoreError> {
        Ok(())
    }
    fn drop_saved(&mut self, _saved: Saved) {}
    fn saved_ptr(_saved: &Saved) -> *mut core::ffi::c_void {
        std::ptr::null_mut()
    }
}

impl PartHooks for FamilyHandle {
    fn bytes(&self, _group: u32, _at: u32) -> u64 {
        20
    }
    fn copy(
        &mut self,
        _owner: *mut core::ffi::c_void,
        group: u32,
        _at: u32,
        dst: Part,
    ) -> Result<(), tensorfold_lanes::Error> {
        let mut f = self.0.borrow_mut();
        for id in &dst.ids {
            f.mem[*id as usize] = f.live[group as usize];
        }
        f.queued = dst.ids.clone();
        if f.fail_copy {
            return Err(tensorfold_lanes::Error::Backend("CopyFailed".into()));
        }
        f.copies += 1;
        Ok(())
    }
    fn restore(
        &mut self,
        _owner: *mut core::ffi::c_void,
        group: u32,
        src: Part,
    ) -> Result<(), tensorfold_lanes::Error> {
        let (hold, pool) = {
            let f = self.0.borrow();
            (f.hold_on_restore, Rc::clone(&f.pool))
        };
        if hold > 0 {
            let mut ids = [0u32; 8];
            if !pool.borrow_mut().hold(&mut ids[..hold]) {
                return Err(tensorfold_lanes::Error::Backend("NoPages".into()));
            }
            for id in &ids[..hold] {
                pool.borrow_mut().release(*id);
            }
        }
        let mut f = self.0.borrow_mut();
        f.restored[group as usize] = Some(f.mem[src.ids[0] as usize]);
        Ok(())
    }
    fn copy_rows(
        &mut self,
        _owner: *mut core::ffi::c_void,
        _group: u32,
        src: u32,
        dst: u32,
        rows: u32,
    ) -> Result<(), tensorfold_lanes::Error> {
        let mut f = self.0.borrow_mut();
        if f.fail_rows {
            return Err(tensorfold_lanes::Error::Backend("CopyFailed".into()));
        }
        f.mem[dst as usize] = f.mem[src as usize];
        f.rows_copied += rows;
        Ok(())
    }
    fn fence(&mut self, _owner: *mut core::ffi::c_void) {
        let mut f = self.0.borrow_mut();
        f.fences += 1;
        let queued = std::mem::take(&mut f.queued);
        let pool = Rc::clone(&f.pool);
        for id in queued {
            f.held_at_fence = f.held_at_fence && pool.borrow().holders(id) > 0;
        }
    }
}

// Add the field through a second state wrapper would be noisy; redefine with the
// field directly below is not possible after the impls, so store it in a side
// cell keyed by the handle instead.
/// A reclaim hook that records the ask and refuses (never evicts the pinned
/// entry); see the module note on Rust's store/pool ownership boundary.
struct RecordingReclaim {
    calls: Rc<Cell<u32>>,
}

impl Reclaim for RecordingReclaim {
    fn call(&mut self, _want: usize) -> bool {
        self.calls.set(self.calls.get() + 1);
        false
    }
    fn call_releasing(&mut self, _want: usize, _release: &mut Vec<u32>) -> bool {
        self.calls.set(self.calls.get() + 1);
        false
    }
}

struct World {
    kv: Rc<RefCell<Pool>>,
    family: FamilyHandle,
    reclaims: Rc<Cell<u32>>,
    store: Option<Store<'static>>,
}

impl World {
    fn init(specs: &[PartSpec], pages: usize) -> World {
        let kv = Rc::new(RefCell::new(Pool::init(pages, PAGE_BYTES)));
        let family = FamilyHandle::new(Rc::clone(&kv));
        let book_pool =
            BookPool::init(Layout { families: &FAMS, page: PAGE }, pages as u64 * PAGE as u64, 1, 0)
                .unwrap();
        let mut store = Store::new(book_pool, Policy::default());
        let r = rules();
        let groups = Groups { prefix_rows: &[], parts: specs, legacy: false, tails: false };
        let tree = RadixTree::groups(
            Box::new(family.clone()),
            Some(Box::new(family.clone())),
            PAGE as usize,
            r.lookahead as usize,
            &groups,
            r,
            true,
        )
        .unwrap();
        let page_only = groups.none();
        store.rules = r;
        store.page_only = page_only;
        store.tails = false;
        let mut store =
            store.with_radix(Box::new(tree)).with_radix_pages(Box::new(SharedPool::new(Rc::clone(&kv))));
        store.limit(Limits { pages, snaps: 8 });
        let reclaims = Rc::new(Cell::new(0));
        kv.borrow_mut()
            .join_reclaim(Box::new(RecordingReclaim { calls: Rc::clone(&reclaims) }))
            .unwrap();
        World { kv, family, reclaims, store: Some(store) }
    }
    fn store(&mut self) -> &mut Store<'static> {
        self.store.as_mut().unwrap()
    }
    fn deinit(&mut self) {
        if let Some(mut s) = self.store.take() {
            s.deinit();
        }
        self.kv.borrow_mut().leave_reclaim(0);
        assert!(self.kv.borrow().idle());
        assert_eq!(self.kv.borrow().available(), self.kv.borrow().total());
    }
    fn lease(&mut self, n: usize) -> Lease {
        let mut l = Lease::default();
        self.kv.borrow_mut().promise(&mut l, n).unwrap();
        self.kv.borrow_mut().cover(&mut l, n, None).unwrap();
        l
    }
}

fn held_pages(s: &Store<'_>) -> usize {
    s.tree.as_ref().unwrap().held_pages()
}

fn snaps(s: &Store<'_>) -> usize {
    s.tree.as_ref().unwrap().snaps()
}

/// Upstream: `kv_pool_parts_test.zig:122  test "a copied part: held from the
/// pool at keep, restored and fenced at a resume, back at eviction"`.
#[test]
fn a_copied_part_held_from_the_pool_at_keep_restored_and_fenced_at_a_resume_back_at_eviction() {
    let mut w = World::init(&COPIED_STATE, 16);
    let mut l = w.lease(2);
    w.family.0.borrow_mut().live[0] = 77;
    let mut path = [0u32; 2];
    let q = Query::of(&PROMPT);
    let kept = w.store().keep_parts(
        &q,
        8,
        std::ptr::null_mut(),
        &l.ids,
        &[Retained { base: 0, ids: &[] }],
        &mut path,
    );
    assert!(kept.held);
    assert_eq!(5, held_pages(w.store()));
    w.kv.borrow_mut().finish(&mut l);
    let mut adopt = Vec::new();
    let plan = w
        .store()
        .begin(&q, 14, &[], std::ptr::null_mut(), &mut adopt)
        .unwrap();
    assert_eq!(8, plan.from);
    assert_eq!(Some(77), w.family.0.borrow().restored[0]);
    assert!(w.family.0.borrow().fences >= 2);
    for id in adopt {
        w.kv.borrow_mut().release(id);
    }
    let before = w.kv.borrow().available();
    w.store().limit(Limits { pages: 16, snaps: 0 });
    assert_eq!(before + 5, w.kv.borrow().available());
    w.deinit();
}

/// Upstream: `kv_pool_parts_test.zig:146  test "a retained window with other
/// rows a page: whole pages shared, the partial one copied, mapped at their
/// logical index"`.
#[test]
fn a_retained_window_with_other_rows_a_page_whole_pages_shared_the_partial_one_copied_mapped_at_their_logical_index() {
    let mut w = World::init(&WINDOW3, 32);
    let mut l = w.lease(2);
    let mut win = w.lease(3);
    for (i, id) in win.ids.iter().enumerate() {
        w.family.0.borrow_mut().mem[*id as usize] = 100 + i as u32;
    }
    let mut path = [0u32; 2];
    let r = [Retained { base: 1, ids: &win.ids[1..3] }];
    let q = Query::of(&PROMPT);
    assert!(w.store().keep_parts(&q, 8, std::ptr::null_mut(), &l.ids, &r, &mut path).held);
    assert_eq!(2, w.family.0.borrow().rows_copied);
    assert_eq!(2, w.kv.borrow().holders(win.ids[1]));
    assert_eq!(1, w.kv.borrow().holders(win.ids[2]));
    let last_page = win.ids[2];
    w.family.0.borrow_mut().mem[last_page as usize] = 999;
    w.kv.borrow_mut().finish(&mut l);
    w.kv.borrow_mut().finish(&mut win);
    let mut adopt = Vec::new();
    let plan = w
        .store()
        .begin(&q, 14, &[], std::ptr::null_mut(), &mut adopt)
        .unwrap();
    assert_eq!(1, plan.parts.len());
    assert_eq!(1, plan.parts[0].base);
    assert_eq!(1, plan.parts[0].ids.len());
    assert_eq!(1, plan.copies.len());
    assert_eq!(2, plan.copies[0].index);
    assert_eq!(2, plan.copies[0].rows);
    assert_eq!(102, w.family.0.borrow().mem[plan.copies[0].src as usize]);
    for id in &adopt {
        w.kv.borrow_mut().release(*id);
    }
    for id in &plan.parts[0].ids {
        w.kv.borrow_mut().release(*id);
    }
    let fences = w.family.0.borrow().fences;
    w.store().finish(std::ptr::null_mut(), &plan.copies);
    assert_eq!(fences + 1, w.family.0.borrow().fences);
    w.deinit();
}

/// Upstream: `kv_pool_parts_test.zig:181  test "a part copy that fails
/// publishes nothing: the path stays, the part pages go back after a fence"`.
#[test]
fn a_part_copy_that_fails_publishes_nothing_the_path_stays_the_part_pages_go_back_after_a_fence() {
    let mut w = World::init(&BOTH, 32);
    let l = w.lease(2);
    let win = w.lease(3);
    let r = [Retained { base: 0, ids: &win.ids }, Retained { base: 0, ids: &[] }];
    let mut path = [0u32; 2];
    let q = Query::of(&PROMPT);
    for rows_fail in [true, false] {
        {
            let mut f = w.family.0.borrow_mut();
            f.fail_rows = rows_fail;
            f.fail_copy = !rows_fail;
        }
        let fences = w.family.0.borrow().fences;
        let kept = w.store().keep_parts(&q, 8, std::ptr::null_mut(), &l.ids, &r, &mut path);
        assert!(!kept.held);
        assert_eq!(2, kept.shared);
        assert_eq!(2, held_pages(w.store()));
        assert_eq!(fences + 1, w.family.0.borrow().fences);
        assert!(w.family.0.borrow().held_at_fence);
        assert_eq!(0, snaps(w.store()));
        for id in &win.ids {
            assert_eq!(1, w.kv.borrow().holders(*id));
        }
    }
    assert_eq!(2, w.store().tree.as_ref().unwrap().counts().failed);
    let mut l = l;
    let mut win = win;
    w.kv.borrow_mut().finish(&mut l);
    w.kv.borrow_mut().finish(&mut win);
    w.deinit();
}

/// Upstream: `kv_pool_parts_test.zig:207  test "two entries whose windows
/// overlap hold each shared window page once"`.
#[test]
fn two_entries_whose_windows_overlap_hold_each_shared_window_page_once() {
    let mut w = World::init(&WINDOW3, 32);
    let l = w.lease(3);
    let win = w.lease(4);
    let mut path = [0u32; 3];
    let q = Query::of(&PROMPT);
    assert!(w
        .store()
        .keep_parts(
            &q,
            4,
            std::ptr::null_mut(),
            &l.ids[0..1],
            &[Retained { base: 0, ids: &win.ids[0..2] }],
            &mut path[0..1],
        )
        .held);
    assert!(w
        .store()
        .keep_parts(
            &q,
            12,
            std::ptr::null_mut(),
            &l.ids[0..3],
            &[Retained { base: 0, ids: &win.ids[0..4] }],
            &mut path[0..3],
        )
        .held);
    assert_eq!(2, w.kv.borrow().holders(win.ids[0]));
    let mut l = l;
    let mut win = win;
    w.kv.borrow_mut().finish(&mut l);
    w.kv.borrow_mut().finish(&mut win);
    w.deinit();
}

/// Upstream: `kv_pool_parts_test.zig:221  test "reclaim frees a copied part
/// while its path and retained part are a stream's; the stream keeps its pages"`.
#[test]
fn reclaim_frees_a_copied_part_while_its_path_and_retained_part_are_a_streams_the_stream_keeps_its_pages() {
    let mut w = World::init(&BOTH, 32);
    let l = w.lease(2);
    let win = w.lease(3);
    let mut path = [0u32; 2];
    let r = [Retained { base: 0, ids: &win.ids }, Retained { base: 0, ids: &[] }];
    let q = Query::of(&PROMPT);
    assert!(w.store().keep_parts(&q, 8, std::ptr::null_mut(), &l.ids, &r, &mut path).held);
    let before = w.kv.borrow().available();
    assert!(w.store().reclaim(before + 3));
    assert!(w.kv.borrow().available() >= before + 3);
    assert_eq!(0, snaps(w.store()));
    for id in &l.ids {
        assert!(w.kv.borrow().holders(*id) >= 1);
    }
    for id in &win.ids {
        assert_eq!(1, w.kv.borrow().holders(*id));
    }
    let mut l = l;
    let mut win = win;
    w.kv.borrow_mut().finish(&mut l);
    w.kv.borrow_mut().finish(&mut win);
    w.deinit();
}

/// Upstream: `kv_pool_parts_test.zig:240  test "a restore that takes pool
/// pages runs reclaim, which never evicts the entry being restored"`.
#[test]
fn a_restore_that_takes_pool_pages_runs_reclaim_which_never_evicts_the_entry_being_restored() {
    let mut w = World::init(&COPIED_STATE, 8);
    let mut l = w.lease(2);
    w.family.0.borrow_mut().live[0] = 5;
    let mut path = [0u32; 2];
    let q = Query::of(&PROMPT);
    assert!(w
        .store()
        .keep_parts(
            &q,
            8,
            std::ptr::null_mut(),
            &l.ids,
            &[Retained { base: 0, ids: &[] }],
            &mut path,
        )
        .held);
    w.kv.borrow_mut().finish(&mut l);
    let hold = w.kv.borrow().available() + 1;
    w.family.0.borrow_mut().hold_on_restore = hold;
    let mut adopt = Vec::new();
    let plan = w
        .store()
        .begin(&q, 14, &[], std::ptr::null_mut(), &mut adopt)
        .unwrap();
    assert_eq!(0, plan.from);
    assert_eq!(None, w.family.0.borrow().restored[0]);
    assert_eq!(0, adopt.len());
    w.deinit();
}

/// Upstream: `kv_pool_parts_test.zig:259  test "parts need hooks, a pool that
/// holds pages, and rows for a retained group"`.
#[test]
fn parts_need_hooks_a_pool_that_holds_pages_and_rows_for_a_retained_group() {
    let kv = Rc::new(RefCell::new(Pool::init(4, PAGE_BYTES)));
    let family = FamilyHandle::new(kv);
    let r = rules();
    let parts = Groups { prefix_rows: &[], parts: &COPIED_STATE, legacy: false, tails: false };
    assert_eq!(
        RadixTree::groups(Box::new(family.clone()), None, PAGE as usize, 0, &parts, r, true).err().unwrap(),
        GroupsError::PartsNeedHooks
    );
    let err = RadixTree::groups(
        Box::new(family.clone()),
        Some(Box::new(family.clone())),
        PAGE as usize,
        0,
        &parts,
        r,
        false,
    )
    .err()
    .unwrap();
    assert_eq!(err, GroupsError::PartsNeedHold);
    let zero = [PartSpec { kind: Kind::Window, make: Make::Retained, rows: 0 }];
    let groups = Groups { prefix_rows: &[], parts: &zero, legacy: false, tails: false };
    let err = RadixTree::groups(
        Box::new(family.clone()),
        Some(Box::new(family)),
        PAGE as usize,
        0,
        &groups,
        r,
        true,
    )
    .err()
    .unwrap();
    assert_eq!(err, GroupsError::RetainedRows);
}

/// Upstream: `kv_pool_parts_test.zig:310  test "a retained group without its
/// pages through the mark is refused, not counted"`.
#[test]
fn a_retained_group_without_its_pages_through_the_mark_is_refused_not_counted() {
    let mut w = World::init(&WINDOW3, 16);
    let l = w.lease(2);
    let mut path = [0u32; 2];
    let q = Query::of(&PROMPT);
    assert!(!w
        .store()
        .keep_parts(
            &q,
            8,
            std::ptr::null_mut(),
            &l.ids,
            &[Retained { base: 3, ids: &[] }],
            &mut path,
        )
        .held);
    assert_eq!(0, held_pages(w.store()));
    let mut l = l;
    w.kv.borrow_mut().finish(&mut l);
    w.deinit();
}

/// Upstream: `kv_pool_parts_test.zig:321  test "a keep whose parts need more
/// than the free pages reclaims, but never the path it is building"`.
#[test]
fn a_keep_whose_parts_need_more_than_the_free_pages_reclaims_but_never_the_path_it_is_building() {
    let mut w = World::init(&COPIED_STATE, 6);
    let mut l = w.lease(2);
    let mut path = [0u32; 2];
    let q = Query::of(&PROMPT);
    w.family.0.borrow_mut().fail_copy = true;
    assert!(!w
        .store()
        .keep_parts(
            &q,
            8,
            std::ptr::null_mut(),
            &l.ids,
            &[Retained { base: 0, ids: &[] }],
            &mut path,
        )
        .held);
    w.kv.borrow_mut().finish(&mut l);
    let mut other = w.lease(2);
    w.family.0.borrow_mut().fail_copy = false;
    let asked = w.reclaims.get();
    let kept = w.store().keep_parts(
        &q,
        8,
        std::ptr::null_mut(),
        &other.ids,
        &[Retained { base: 0, ids: &[] }],
        &mut path,
    );
    assert!(w.reclaims.get() > asked);
    assert!(!kept.held);
    assert_eq!(2, held_pages(w.store()));
    assert_eq!(2, kept.shared);
    w.kv.borrow_mut().finish(&mut other);
    w.deinit();
}

/// Upstream: `kv_pool_parts_test.zig:341  test "a plan's retained ids are its
/// own: an eviction between begin and adoption leaves them valid"`.
#[test]
fn a_plans_retained_ids_are_its_own_an_eviction_between_begin_and_adoption_leaves_them_valid() {
    let mut w = World::init(&BOTH, 32);
    let l = w.lease(2);
    let win = w.lease(3);
    let mut path = [0u32; 2];
    let r = [Retained { base: 0, ids: &win.ids }, Retained { base: 0, ids: &[] }];
    let q = Query::of(&PROMPT);
    assert!(w.store().keep_parts(&q, 8, std::ptr::null_mut(), &l.ids, &r, &mut path).held);
    let whole = vec![win.ids[0], win.ids[1]];
    let mut l = l;
    let mut win = win;
    w.kv.borrow_mut().finish(&mut l);
    w.kv.borrow_mut().finish(&mut win);
    let mut adopt = Vec::new();
    let plan = w
        .store()
        .begin(&q, 14, &[], std::ptr::null_mut(), &mut adopt)
        .unwrap();
    w.store().limit(Limits { pages: 32, snaps: 0 });
    assert_eq!(whole, plan.parts[0].ids);
    for id in &plan.parts[0].ids {
        assert_eq!(1, w.kv.borrow().holders(*id));
    }
    for id in &plan.parts[0].ids {
        w.kv.borrow_mut().release(*id);
    }
    w.store().finish(std::ptr::null_mut(), &plan.copies);
    for id in &adopt {
        w.kv.borrow_mut().release(*id);
    }
    w.deinit();
}

/// Upstream: `kv_pool_parts_test.zig:395  test "a mark whose path and parts
/// pass the page limit is refused when planned, so it never evicts a checkpoint first"`.
#[test]
fn a_mark_whose_path_and_parts_pass_the_page_limit_is_refused_when_planned_so_it_never_evicts_a_checkpoint_first() {
    let mut w = World::init(&COPIED_STATE, 16);
    w.store().limit(Limits { pages: 5, snaps: 8 });
    let l = w.lease(1);
    let mut path = [0u32; 1];
    let q = Query::of(&PROMPT);
    assert!(w
        .store()
        .keep_parts(
            &q,
            4,
            std::ptr::null_mut(),
            &l.ids,
            &[Retained { base: 0, ids: &[] }],
            &mut path,
        )
        .held);
    let mut l = l;
    w.kv.borrow_mut().finish(&mut l);
    let other: [u32; 14] = [9, 9, 9, 9, 8, 8, 8, 8, 7, 7, 7, 7, 6, 6];
    let mut adopt = Vec::new();
    let plan = w
        .store()
        .begin(&Query::of(&other), 14, &[], std::ptr::null_mut(), &mut adopt)
        .unwrap();
    assert_eq!(0, plan.marks.len());
    assert_eq!(1, snaps(w.store()));
    w.deinit();
}
