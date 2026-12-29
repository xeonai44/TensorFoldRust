//! The pool under the paged prompt store: random admits, keeps, resumes and
//! ends leave every page free or the store's.
//!
//! Port of `zig/src/core/kv_pool_store_test.zig` (288 lines, 2 walks). Both
//! walks are mirrored, using the core `session_store::Store` + lanes
//! `RadixTree` over a `SharedPool` wrapping the core KV `Pool`, and the core
//! `zig_random::Random` restatement of `std.Random.DefaultPrng` (same seed
//! draws). The store's reclaim chain is a recording refusal because safe Rust
//! cannot re-enter the store from inside the pool's reclaim callback (the store
//! owns the `SharedPool` reference); the explicit `Store::reclaim` transition in
//! the random walk and the direct reclaim/eviction paths still run.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use tensorfold_core::contract::zig_random::Random;
use tensorfold_core::kv_pool::{Layout as KvLayout, Lease, Pool};
use tensorfold_core::kv_reclaim::Reclaim;
use tensorfold_core::prompt_radix::{Query, SharedPool};
use tensorfold_core::prompt_rules::Rules;
use tensorfold_core::session_pool::{Family as PoolFamily, Layout, Pool as BookPool};
use tensorfold_core::session_store::{Limits, Policy, Store};
use tensorfold_lanes::prompt_cache::{Saved, Snapshots, StoreError};
use tensorfold_lanes::prompt_radix_make::Decl;
use tensorfold_lanes::prompt_radix_tree::RadixTree;

const PAGE: u32 = 4;
const FAMS: [PoolFamily<'static>; 0] = [];

fn layout() -> KvLayout {
    KvLayout {
        fixed_bytes: 0,
        token_bytes: 25,
        page_tokens: PAGE,
        snap_bytes: 100,
        run_bytes: 0,
        full_layers: 0,
        window: None,
    }
}

#[derive(Default)]
struct FamilyState {
    live: usize,
    fail_save: bool,
    fail_restore: bool,
}

struct SavedState {
    _at: u32,
}

#[derive(Clone, Default)]
struct Family(Rc<RefCell<FamilyState>>);

impl Snapshots for Family {
    fn bytes(&self, _at: u32) -> u64 {
        100
    }
    fn save(&mut self, _owner: *mut core::ffi::c_void, at: u32) -> Result<Saved, StoreError> {
        let mut f = self.0.borrow_mut();
        if f.fail_save {
            return Err(StoreError::CopyFailed);
        }
        f.live += 1;
        Ok(Box::new(SavedState { _at: at }))
    }
    fn restore(&mut self, _owner: *mut core::ffi::c_void, _saved: &Saved) -> Result<(), StoreError> {
        if self.0.borrow().fail_restore {
            return Err(StoreError::CopyFailed);
        }
        Ok(())
    }
    fn drop_saved(&mut self, _saved: Saved) {
        self.0.borrow_mut().live -= 1;
    }
    fn saved_ptr(_saved: &Saved) -> *mut core::ffi::c_void {
        std::ptr::null_mut()
    }
}

/// Upstream: `kv_pool_store_test.zig:51  const Table`.
struct Table {
    fail: bool,
}

impl tensorfold_core::kv_pool::Table for Table {
    fn write(&mut self, _ids: &[u32], _from: usize) -> Result<(), Box<dyn std::error::Error>> {
        if self.fail {
            return Err("UploadFailed".into());
        }
        Ok(())
    }
}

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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AdmitError {
    LaneMemory,
    UploadFailed,
}

/// Upstream: `kv_pool_store_test.zig:63  const World`.
struct World {
    kv: Rc<RefCell<Pool>>,
    family: Family,
    store: Option<Store<'static>>,
    streams: Vec<Lease>,
    table: Table,
    refused: usize,
    failed: usize,
}

impl World {
    fn store(&mut self) -> &mut Store<'static> {
        self.store.as_mut().unwrap()
    }

    fn new(kv: Rc<RefCell<Pool>>, family: Family, rules: Rules, pages: usize) -> World {
        let book_pool =
            BookPool::init(Layout { families: &FAMS, page: PAGE }, pages as u64 * PAGE as u64, 1, 0)
                .unwrap();
        let mut store = Store::new(book_pool, Policy::default());
        store.rules = rules;
        let tree = RadixTree::new(
            Box::new(family.clone()),
            Decl::default(),
            PAGE as usize,
            rules.lookahead as usize,
            1,
            true,
        );
        let mut store = store
            .with_radix(Box::new(tree))
            .with_radix_pages(Box::new(SharedPool::new(Rc::clone(&kv))));
        store.limit(Limits { pages: pages / 2, snaps: 4 });
        let reclaims = Rc::new(Cell::new(0));
        kv.borrow_mut()
            .join_reclaim(Box::new(RecordingReclaim { calls: Rc::clone(&reclaims) }))
            .unwrap();
        World {
            kv,
            family,
            store: Some(store),
            streams: Vec::new(),
            table: Table { fail: false },
            refused: 0,
            failed: 0,
        }
    }

    /// Upstream: `kv_pool_store_test.zig:79  fn admit`.
    fn admit(&mut self, prompt: &[u32], history: u32, max_new: u32) -> Result<(), AdmitError> {
        let mut adopt = Vec::new();
        let q = Query::of(prompt);
        let plan = {
            let s = self.store();
            s.begin(&q, history, &[], std::ptr::null_mut(), &mut adopt).unwrap()
        };
        let mut l = Lease::default();
        self.kv.borrow_mut().adopt(&mut l, &adopt);
        let need = layout().need(prompt.len() as u64, max_new as u64, 1);
        let rest = need - adopt.len();
        if self.kv.borrow_mut().promise(&mut l, rest).is_err() {
            self.kv.borrow_mut().finish(&mut l);
            return Err(AdmitError::LaneMemory);
        }
        {
            let mut table = Table { fail: self.table.fail };
            let res = self.kv.borrow_mut().cover(&mut l, need, Some(&mut table));
            if let Err(e) = res {
                self.kv.borrow_mut().finish(&mut l);
                return Err(match e {
                    tensorfold_core::kv_pool::CoverError::Table(b) if b.to_string() == "UploadFailed" => {
                        AdmitError::UploadFailed
                    }
                    tensorfold_core::kv_pool::CoverError::Table(b) => panic!("unexpected table error {b}"),
                    tensorfold_core::kv_pool::CoverError::PastReservation => {
                        panic!("past reservation in admit")
                    }
                });
            }
        }
        for &m in &plan.marks {
            let mut path = [0u32; 64];
            let n = (m / PAGE) as usize;
            let kept = {
                let s = self.store();
                s.keep(&Query::of(prompt), m, std::ptr::null_mut(), &l.ids[..n], &mut path[..n])
            };
            for (i, &id) in path.iter().take(kept.shared).enumerate() {
                self.kv.borrow_mut().share(&mut l, i, id);
            }
        }
        self.streams.push(l);
        Ok(())
    }

    /// Upstream: `kv_pool_store_test.zig:98  fn end`.
    fn end(&mut self, i: usize) {
        let mut l = self.streams.swap_remove(i);
        self.kv.borrow_mut().finish(&mut l);
    }

    /// Upstream: `kv_pool_store_test.zig:104  fn check`.
    fn check(&mut self) {
        let n = self.kv.borrow().total();
        let mut refs = [0u32; 64];
        let mut leased = [0u32; 64];
        let mut promised = 0usize;
        for l in &self.streams {
            promised += l.promised;
            for &id in &l.ids {
                refs[id as usize] += 1;
                leased[id as usize] += 1;
            }
        }
        {
            let t = self
                .store()
                .tree
                .as_ref()
                .unwrap()
                .as_any()
                .downcast_ref::<RadixTree>()
                .unwrap();
            held(t, t.tree.root, &mut refs);
        }
        let kv = self.kv.borrow();
        assert_eq!(&refs[..n], &kv.refs[..n]);
        assert_eq!(&leased[..n], &kv.leased[..n]);
        assert_eq!(promised, kv.promised);
        let mut seen = [false; 64];
        for &id in &kv.free[..kv.nfree] {
            assert!(!seen[id as usize] && refs[id as usize] == 0);
            seen[id as usize] = true;
        }
        let (mut zero, mut kept, mut mapped, mut reclaimable) = (0usize, 0usize, 0usize, 0usize);
        for (r, l) in refs[..n].iter().zip(&leased[..n]) {
            zero += usize::from(*r == 0);
            kept += usize::from(r > l);
            mapped += usize::from(*l > 0);
            reclaimable += usize::from(*r == 1 && *l == 0);
        }
        assert_eq!(zero, kv.nfree);
        assert_eq!(
            tensorfold_core::kv_pool::Census {
                total: n,
                free: zero,
                promised,
                kept,
                leased: mapped,
                pending: 0,
            },
            kv.census()
        );
        assert_eq!(reclaimable, kv.reclaimable());
        for need in 0..n + 1 {
            assert_eq!(zero - promised + reclaimable >= need, kv.fits(need));
        }
    }
}

/// Upstream: `kv_pool_store_test.zig:141  fn held`.
fn held(t: &RadixTree, node: u32, refs: &mut [u32; 64]) {
    let n = &t.tree.nodes[node as usize];
    for &id in &n.pages {
        refs[id as usize] += 1;
    }
    for &k in &n.kids {
        held(t, k, refs);
    }
}

/// Upstream: `kv_pool_store_test.zig:148  fn run`.
fn run(seed: u64, pages: usize) -> World {
    let kv = Rc::new(RefCell::new(Pool::init(pages, layout().page_bytes())));
    let family = Family::default();
    let rules = Rules { page: PAGE, min_gap: 8, min_prompt: 0, tail: true, ..Rules::default() };
    let mut w = World::new(Rc::clone(&kv), family, rules, pages);
    let mut rnd = Random::new(seed);
    let mut convs = [[0u32; 64]; 4];
    for (k, c) in convs.iter_mut().enumerate() {
        for (i, t) in c.iter_mut().enumerate() {
            *t = if i < 8 { (i + 1) as u32 } else { 1000 * (k as u32 + 1) + i as u32 };
        }
    }
    let mut lens = [0u32; 4];
    for _ in 0..80 {
        match rnd.uint_less_than_u8(10) {
            0..=4 => {
                let k = rnd.uint_less_than_usize(4);
                let history = lens[k];
                lens[k] = 56.min(history + 3 + rnd.uint_less_than_u32(9));
                if rnd.uint_less_than_u8(8) == 0 {
                    let mut idx = rnd.uint_less_than_usize(48) + 8;
                    if idx >= 64 {
                        idx = 63;
                    }
                    convs[k][idx] = convs[k][idx].wrapping_add(1);
                }
                w.table.fail = rnd.uint_less_than_u8(10) == 0;
                {
                    let mut f = w.family.0.borrow_mut();
                    f.fail_save = rnd.uint_less_than_u8(10) == 0;
                    f.fail_restore = rnd.uint_less_than_u8(12) == 0;
                }
                let prompt: Vec<u32> = convs[k][..lens[k] as usize].to_vec();
                let max_new = rnd.uint_less_than_u32(9);
                match w.admit(&prompt, history, max_new) {
                    Ok(()) => {}
                    Err(AdmitError::LaneMemory) => w.refused += 1,
                    Err(AdmitError::UploadFailed) => w.failed += 1,
                }
            }
            5..=7 => {
                if !w.streams.is_empty() {
                    let i = rnd.uint_less_than_usize(w.streams.len());
                    w.end(i);
                }
            }
            8 => {
                let l = Limits {
                    pages: rnd.uint_less_than_usize(pages),
                    snaps: rnd.uint_less_than_usize(6),
                };
                w.store().limit(l);
            }
            _ => {
                let ask = rnd.uint_less_than_usize(pages);
                w.store().reclaim(ask);
            }
        }
        w.check();
    }
    w
}

/// Upstream: `kv_pool_store_test.zig:190  test "page accounting: random admits,
/// keeps, resumes, finishes, cancels and failures agree with store ownership"`.
#[test]
fn page_accounting_random_admits_keeps_resumes_finishes_cancels_and_failures_agree_with_store_ownership() {
    let mut refused = 0usize;
    let mut failed = 0usize;
    let mut adopted = 0usize;
    for seed in 0..300u64 {
        let pages = 24 + (seed % 17) as usize;
        let mut w = run(seed, pages);
        refused += w.refused;
        failed += w.failed;
        adopted += w
            .store()
            .tree
            .as_ref()
            .unwrap()
            .counts()
            .hits as usize;
        while !w.streams.is_empty() {
            w.end(0);
        }
        w.check();
        assert!(w.kv.borrow().idle());
        w.store().limit(Limits { pages: 0, snaps: 0 });
        w.check();
        for r in &w.kv.borrow().refs {
            assert_eq!(0, *r);
        }
        assert_eq!(w.kv.borrow().total(), w.kv.borrow().nfree);
        assert_eq!(0, w.family.0.borrow().live);
        if let Some(mut s) = w.store.take() {
            s.deinit();
        }
        w.kv.borrow_mut().leave_reclaim(0);
    }
    assert!(refused > 0 && failed > 0 && adopted > 0);
}

/// Upstream: `kv_pool_store_test.zig:217  const HoldingFamily`.
#[derive(Default)]
struct HoldingState {
    pool: Rc<RefCell<Pool>>,
    fail: bool,
    live: usize,
}

struct HoldingSaved {
    ids: [u32; 8],
    n: usize,
}

#[derive(Clone)]
struct HoldingFamily(Rc<RefCell<HoldingState>>);

impl Snapshots for HoldingFamily {
    fn bytes(&self, _at: u32) -> u64 {
        1
    }
    fn save(&mut self, _owner: *mut core::ffi::c_void, _at: u32) -> Result<Saved, StoreError> {
        let (fail, pool) = {
            let s = self.0.borrow();
            (s.fail, Rc::clone(&s.pool))
        };
        if fail {
            return Err(StoreError::CopyFailed);
        }
        let n = pool.borrow().available() + 1;
        let mut ids = [0u32; 8];
        if !pool.borrow_mut().hold(&mut ids[..n]) {
            return Err(StoreError::CopyFailed);
        }
        self.0.borrow_mut().live += 1;
        Ok(Box::new(HoldingSaved { ids, n }))
    }
    fn restore(&mut self, _owner: *mut core::ffi::c_void, _saved: &Saved) -> Result<(), StoreError> {
        Ok(())
    }
    fn drop_saved(&mut self, saved: Saved) {
        let st = saved.downcast::<HoldingSaved>().unwrap();
        let pool = Rc::clone(&self.0.borrow().pool);
        for id in &st.ids[..st.n] {
            pool.borrow_mut().release(*id);
        }
        self.0.borrow_mut().live -= 1;
    }
    fn saved_ptr(_saved: &Saved) -> *mut core::ffi::c_void {
        std::ptr::null_mut()
    }
}

/// Upstream: `kv_pool_store_test.zig:260  test "a legacy save that reclaims
/// pool pages while keeping onto a leaf with no entry never prunes that leaf"`.
#[test]
fn a_legacy_save_that_reclaims_pool_pages_while_keeping_onto_a_leaf_with_no_entry_never_prunes_that_leaf() {
    let pool = Rc::new(RefCell::new(Pool::init(6, 1)));
    let state = Rc::new(RefCell::new(HoldingState {
        pool: Rc::clone(&pool),
        fail: false,
        live: 0,
    }));
    let fam = HoldingFamily(Rc::clone(&state));
    let rules = Rules { page: PAGE, min_gap: 1, min_prompt: 0, ..Rules::default() };
    let book_pool =
        BookPool::init(Layout { families: &FAMS, page: PAGE }, 6 * PAGE as u64, 1, 0).unwrap();
    let mut store = Store::new(book_pool, Policy::default());
    store.rules = rules;
    let tree = RadixTree::new(Box::new(fam.clone()), Decl::default(), PAGE as usize, 0, 1, true);
    let mut store = store
        .with_radix(Box::new(tree))
        .with_radix_pages(Box::new(SharedPool::new(Rc::clone(&pool))));
    store.limit(Limits { pages: 6, snaps: 4 });
    let calls = Rc::new(Cell::new(0));
    pool.borrow_mut()
        .join_reclaim(Box::new(RecordingReclaim { calls }))
        .unwrap();
    let prompt = [1u32, 2, 3, 4, 5, 6, 7, 8, 9];
    let mut path = [0u32; 2];
    let mut first = Lease::default();
    pool.borrow_mut().promise(&mut first, 2).unwrap();
    pool.borrow_mut().cover(&mut first, 2, None).unwrap();
    state.borrow_mut().fail = true;
    assert!(!store
        .keep(&Query::of(&prompt), 8, std::ptr::null_mut(), &first.ids, &mut path)
        .held);
    pool.borrow_mut().finish(&mut first);
    assert_eq!(2, store.tree.as_ref().unwrap().held_pages());
    let mut second = Lease::default();
    pool.borrow_mut().promise(&mut second, 2).unwrap();
    pool.borrow_mut().cover(&mut second, 2, None).unwrap();
    state.borrow_mut().fail = false;
    let kept = store.keep(&Query::of(&prompt), 8, std::ptr::null_mut(), &second.ids, &mut path);
    assert!(!kept.held);
    assert_eq!(2, store.tree.as_ref().unwrap().held_pages());
    assert_eq!(0, state.borrow().live);
    pool.borrow_mut().finish(&mut second);
    pool.borrow_mut().leave_reclaim(0);
    store.deinit();
    assert!(pool.borrow().idle());
    assert_eq!(pool.borrow().available(), pool.borrow().total());
}
