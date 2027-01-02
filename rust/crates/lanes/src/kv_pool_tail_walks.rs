//! The store's writable tails (C4, #2444) over a real pool: host walks
//! mirrored from `zig/src/core/kv_pool_tail_test.zig` (163 lines, 3 walks).
//!
//! The private copy comes from the stream's promise, reclaiming first.
//!
//! Labelled adaptations: the pool is shared between the family hooks and the
//! store through the port's safe `SharedPool` (`Rc<RefCell<kv_pool::Pool>>`)
//! instead of upstream's raw `*Pool`; the store's reclaim hook borrows the
//! same `Rc<RefCell<Store>>`; owned `Vec`s replace the Zig allocators.

use crate::prompt_cache::{Rules as CacheRules, Saved, Snapshots, StoreError};
use crate::prompt_radix_parts::{Groups, Part, PartHooks};
use crate::prompt_radix_tree::RadixTree;
use std::cell::RefCell;
use std::rc::Rc;
use tensorfold_core::kv_pool::{Lease, Pool as KvPool};
use tensorfold_core::prompt_radix::{Copy, Query, SharedPool};
use tensorfold_core::session_pool::{Family as PoolFamily, Layout, Pool};
use tensorfold_core::session_store::{Limits, Policy, Store};

const PAGE_BYTES: u64 = 8;
const FAMS: [PoolFamily<'static>; 0] = [];

/// A family whose device memory is one word a page: `copy_rows` copies the
/// word and logs the page it wrote (upstream `Family`).
struct Family {
    mem: [u32; 32],
    wrote: Vec<u32>,
}

impl Family {
    fn new() -> Family {
        Family {
            mem: [0; 32],
            wrote: Vec::new(),
        }
    }
    fn written(&self, id: u32) -> usize {
        self.wrote.iter().filter(|w| **w == id).count()
    }
}

struct FamilyHooks(Rc<RefCell<Family>>);

impl PartHooks for FamilyHooks {
    fn bytes(&self, _group: u32, _at: u32) -> u64 {
        0
    }
    fn copy(
        &mut self,
        _owner: *mut core::ffi::c_void,
        _group: u32,
        _at: u32,
        _dst: Part,
    ) -> Result<(), crate::Error> {
        Ok(())
    }
    fn restore(
        &mut self,
        _owner: *mut core::ffi::c_void,
        _group: u32,
        _src: Part,
    ) -> Result<(), crate::Error> {
        Ok(())
    }
    fn copy_rows(
        &mut self,
        _owner: *mut core::ffi::c_void,
        _group: u32,
        src: u32,
        dst: u32,
        _rows: u32,
    ) -> Result<(), crate::Error> {
        let mut f = self.0.borrow_mut();
        f.mem[dst as usize] = f.mem[src as usize];
        f.wrote.push(dst);
        Ok(())
    }
    fn fence(&mut self, _owner: *mut core::ffi::c_void) {}
}

struct FamilySnapshots;

impl Snapshots for FamilySnapshots {
    fn bytes(&self, _at: u32) -> u64 {
        0
    }
    fn save(&mut self, _owner: *mut core::ffi::c_void, _at: u32) -> Result<Saved, StoreError> {
        Err(StoreError::Unsupported)
    }
    fn restore(
        &mut self,
        _owner: *mut core::ffi::c_void,
        _saved: &Saved,
    ) -> Result<(), StoreError> {
        Ok(())
    }
    fn drop_saved(&mut self, _saved: Saved) {}
    fn saved_ptr(_saved: &Saved) -> *mut core::ffi::c_void
    where
        Self: Sized,
    {
        std::ptr::null_mut()
    }
}

fn book(rules: CacheRules) -> Pool<'static> {
    let page = rules.page;
    Pool::init(
        Layout {
            families: &FAMS,
            page,
        },
        64 * u64::from(page),
        1,
        0,
    )
    .unwrap()
}

struct World {
    pool: Rc<RefCell<KvPool>>,
    f: Rc<RefCell<Family>>,
    store: Rc<RefCell<Store<'static>>>,
}

impl World {
    fn init(pages: usize) -> World {
        let pool = Rc::new(RefCell::new(KvPool::init(pages, PAGE_BYTES)));
        let f = Rc::new(RefCell::new(Family::new()));
        let rules = CacheRules {
            page: 4,
            lookahead: 0,
            min_gap: 1,
            min_prompt: 0,
            ..CacheRules::default()
        };
        let groups = Groups {
            prefix_rows: &[],
            parts: &[],
            legacy: false,
            tails: true,
        };
        let tree = RadixTree::groups(
            Box::new(FamilySnapshots),
            Some(Box::new(FamilyHooks(f.clone()))),
            rules.page as usize,
            rules.lookahead as usize,
            &groups,
            rules,
            true,
        )
        .unwrap();
        let mut store = Store::new(book(rules), Policy::default())
            .with_radix(Box::new(tree))
            .with_radix_pages(Box::new(SharedPool::new(pool.clone())));
        store.rules = rules;
        store.tails = true;
        store.page_only = groups.none();
        store.limit(Limits { pages, snaps: 4 });
        let store = Rc::new(RefCell::new(store));
        World { pool, f, store }
    }

    /// The pool asks its joined store for pages before a promise it cannot
    /// cover. The port's `SharedPool` borrows the pool through a `RefCell`, so
    /// the store's reclaim cannot run inside the pool's own mutable borrow:
    /// ask the store first with the same `want`, then promise.
    fn promise(&self, l: &mut Lease, n: usize) -> Result<(), tensorfold_core::kv_pool::LaneMemory> {
        if self.pool.borrow().available() < n {
            let _ = self.store.borrow_mut().reclaim(n);
        }
        self.pool.borrow_mut().promise(l, n)
    }

    fn deinit(&self) {
        self.store.borrow_mut().deinit();
        let p = self.pool.borrow();
        assert!(
            p.idle() && p.available() == p.total(),
            "pages left after close"
        );
    }

    /// A stream keeps a tail 2 rows into its second page; the store's copy is
    /// returned.
    fn keep_tail(&self, words: &[u32]) -> u32 {
        let mut l = Lease::default();
        self.promise(&mut l, 2).unwrap();
        self.pool.borrow_mut().cover(&mut l, 2, None).unwrap();
        let ids = l.ids.clone();
        self.f.borrow_mut().mem[ids[1] as usize] = 42; // the partial page's rows
        let mut path = [0u32; 1];
        let kept = self.store.borrow_mut().keep(
            &Query::of(words),
            6,
            std::ptr::null_mut(),
            &ids,
            &mut path,
        );
        assert!(kept.held);
        let tail_id = {
            let s = self.store.borrow();
            let tree = s
                .tree
                .as_ref()
                .unwrap()
                .as_any()
                .downcast_ref::<RadixTree>()
                .unwrap();
            let edge = tree.tree.nodes[tree.tree.root as usize].kids[0];
            let e = &tree.tree.nodes[edge as usize].tails[0];
            e.tail.as_ref().unwrap().ids[0]
        };
        self.pool.borrow_mut().finish(&mut l);
        tail_id
    }
}

const PROMPT: [u32; 10] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];

/// Upstream `kv_pool_tail_test.zig:95`.
#[test]
fn a_resume_at_a_tail_takes_its_private_page_from_its_promise_and_the_stores_copy_is_never_written()
{
    let w = World::init(16);
    let tail_id = w.keep_tail(&PROMPT);
    assert_eq!(w.f.borrow().mem[tail_id as usize], 42);

    let mut adopt = Vec::new();
    let plan = w
        .store
        .borrow_mut()
        .begin(
            &Query::of(&PROMPT),
            10,
            &[],
            std::ptr::null_mut(),
            &mut adopt,
        )
        .unwrap();
    assert_eq!(plan.from, 6);
    let mut l = Lease::default();
    w.promise(&mut l, 3 - adopt.len()).unwrap(); // the request's three pages less the one it adopted
    w.pool.borrow_mut().adopt(&mut l, &adopt);
    let promised = w.pool.borrow().census().promised;
    let c: Copy = plan.copies[0];
    let own = w.pool.borrow_mut().take(&mut l).unwrap(); // the private copy: a page of its promise
    assert_eq!(w.pool.borrow().census().promised, promised - 1);
    FamilyHooks(w.f.clone())
        .copy_rows(std::ptr::null_mut(), c.group, c.src, own, c.rows)
        .unwrap();
    assert_eq!(c.index as usize, l.ids.len() - 1); // mapped at the tail's logical page
    w.store
        .borrow_mut()
        .finish(std::ptr::null_mut(), &plan.copies);
    assert_eq!(w.f.borrow().mem[own as usize], 42);
    assert_eq!(w.pool.borrow().holders(tail_id), 1); // the store's again alone
    assert_eq!(w.f.borrow().written(tail_id), 1); // the keep that made it, and nothing since
    w.pool.borrow_mut().finish(&mut l);
    w.deinit();
}

/// Upstream `kv_pool_tail_test.zig:123`.
#[test]
fn a_resume_that_fails_after_its_take_trims_the_page_back_to_its_promise_and_still_ends_its_copies()
{
    let w = World::init(16);
    let tail_id = w.keep_tail(&PROMPT);
    let mut adopt = Vec::new();
    let plan = w
        .store
        .borrow_mut()
        .begin(
            &Query::of(&PROMPT),
            10,
            &[],
            std::ptr::null_mut(),
            &mut adopt,
        )
        .unwrap();
    let mut l = Lease::default();
    w.promise(&mut l, 2).unwrap();
    w.pool.borrow_mut().adopt(&mut l, &adopt);
    let before = w.pool.borrow().census();
    let _ = w.pool.borrow_mut().take(&mut l).unwrap();
    w.pool.borrow_mut().trim(&mut l, adopt.len()); // the copy failed: the page goes back to the promise
    assert_eq!(w.pool.borrow().census(), before);
    w.store
        .borrow_mut()
        .finish(std::ptr::null_mut(), &plan.copies);
    assert_eq!(w.pool.borrow().holders(tail_id), 1);
    w.pool.borrow_mut().finish(&mut l);
    w.deinit();
}

/// Upstream `kv_pool_tail_test.zig:144`.
#[test]
fn a_promise_that_needs_pages_reclaims_an_idle_tail_and_the_path_a_stream_maps_stays_mapped() {
    let w = World::init(4);
    let _ = w.keep_tail(&PROMPT); // the path page and the tail's copy: 2 of 4
    let mut adopt = Vec::new();
    let mut other = PROMPT;
    other[5] = 99; // the page edge only: the path is mapped, the tail is idle
    let plan = w
        .store
        .borrow_mut()
        .begin(
            &Query::of(&other),
            10,
            &[],
            std::ptr::null_mut(),
            &mut adopt,
        )
        .unwrap();
    assert_eq!(plan.from, 4);
    let mut l = Lease::default();
    w.pool.borrow_mut().adopt(&mut l, &adopt);
    w.promise(&mut l, 3).unwrap(); // 2 free: the tail goes first
    assert_eq!(w.store.borrow().tree.as_ref().unwrap().snaps(), 0);
    assert_eq!(w.store.borrow().tree.as_ref().unwrap().held_pages(), 0); // its path held no other state: pruned
    assert_eq!(w.pool.borrow().holders(adopt[0]), 1); // still the stream's
    w.pool.borrow_mut().finish(&mut l);
    w.deinit();
}
