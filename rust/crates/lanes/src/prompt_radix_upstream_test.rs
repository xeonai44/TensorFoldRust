//! Remaining host walks from the upstream radix suites:
//! `zig/src/core/prompt_radix_test.zig` (16 tests) and
//! `zig/src/core/prompt_radix_tail_test.zig` (12 tests).
//!
//! The store, tree and tails are already ported; these walks drive the same
//! `Store` / `RadixTree` / `PartHooks` / `Pages` contracts over host memory.
//! Labelled adaptations: owned `Vec`/`Box` replace the Zig allocators and
//! arenas; the `FailingAllocator` sweep of `prompt_radix_tail_test.zig:406`
//! has no safe-Rust analogue and is skipped (the hold/copy failure loops are
//! mirrored); the tree fields are reached through `RadixTree`'s `as_any`.

use crate::prompt_cache::{Rules, Saved, Snapshots, StoreError};
use crate::prompt_radix_parts::{Groups, Kind, Make, PartSpec};
use crate::prompt_radix_tree::RadixTree;
use crate::why::Reason;
use std::cell::RefCell;
use std::rc::Rc;
use tensorfold_core::prompt_radix::{Copy, Pages, Query, Retained};
use tensorfold_core::session_pool::{Family, Layout, Pool};
use tensorfold_core::session_store::{Limits, Policy, Store};

const FAMS: [Family<'static>; 0] = [];

struct State {
    at: u32,
}

struct Inner {
    refs: [u32; 64],
    live: u32,
    restored: Option<u32>,
    fail_save: bool,
    fail_restore: bool,
    /// Each copy_rows: group, src, dst, rows.
    rows: Vec<[u32; 4]>,
    fences: u32,
    fail_hold: bool,
    fail_rows: bool,
    queued: Option<u32>,
    held_at_fence: bool,
}

impl Default for Inner {
    fn default() -> Self {
        Inner {
            refs: [0; 64],
            live: 0,
            restored: None,
            fail_save: false,
            fail_restore: false,
            rows: Vec::new(),
            fences: 0,
            fail_hold: false,
            fail_rows: false,
            queued: None,
            held_at_fence: false,
        }
    }
}

impl Inner {
    fn new_tail() -> Self {
        Inner { held_at_fence: true, ..Inner::default() }
    }
}

/// A shared fake family, page table and copy hook set.
#[derive(Clone)]
struct Fake(Rc<RefCell<Inner>>);

impl Fake {
    fn new() -> Self {
        Fake(Rc::new(RefCell::new(Inner::new_tail())))
    }

    fn retain(&self, id: usize) {
        self.0.borrow_mut().refs[id] += 1;
    }
    fn release(&self, id: usize) {
        self.0.borrow_mut().refs[id] -= 1;
    }
    fn refs(&self, id: usize) -> u32 {
        self.0.borrow().refs[id]
    }
    fn add_ref(&self, id: usize, n: u32) {
        self.0.borrow_mut().refs[id] += n;
    }
    fn sub_ref(&self, id: usize, n: u32) {
        let mut s = self.0.borrow_mut();
        s.refs[id] = s.refs[id].wrapping_sub(n);
    }
    fn refs_total(&self) -> usize {
        self.0.borrow().refs.iter().map(|r| *r as usize).sum()
    }
    fn available(&self) -> usize {
        self.0.borrow().refs.iter().filter(|r| **r == 0).count()
    }
    fn live(&self) -> u32 {
        self.0.borrow().live
    }
    fn restored(&self) -> Option<u32> {
        self.0.borrow().restored
    }
    fn nrows(&self) -> usize {
        self.0.borrow().rows.len()
    }
    fn row(&self, i: usize) -> [u32; 4] {
        self.0.borrow().rows[i]
    }
    fn writes(&self, id: u32) -> usize {
        self.0.borrow().rows.iter().filter(|r| r[2] == id).count()
    }
    fn set_fail_save(&self, v: bool) {
        self.0.borrow_mut().fail_save = v;
    }
    fn set_fail_restore(&self, v: bool) {
        self.0.borrow_mut().fail_restore = v;
    }
    fn set_fail_hold(&self, v: bool) {
        self.0.borrow_mut().fail_hold = v;
    }
    fn set_fail_rows(&self, v: bool) {
        self.0.borrow_mut().fail_rows = v;
    }
    fn held_at_fence(&self) -> bool {
        self.0.borrow().held_at_fence
    }

    /// `out.len` free pages taken by a stream.
    fn lane(&self, n: usize) -> Vec<u32> {
        let mut s = self.0.borrow_mut();
        let mut out = Vec::with_capacity(n);
        let mut i = 0usize;
        while out.len() < n {
            assert!(i < s.refs.len(), "no free pages");
            if s.refs[i] == 0 {
                out.push(i as u32);
                s.refs[i] = 1;
            }
            i += 1;
        }
        out
    }

    /// A stream's own pages: one holder more each.
    fn take(&self, ids: &[u32]) {
        let mut s = self.0.borrow_mut();
        for id in ids {
            s.refs[*id as usize] += 1;
        }
    }

    fn leave(&self, ids: &[u32]) {
        let mut s = self.0.borrow_mut();
        for id in ids {
            s.refs[*id as usize] -= 1;
        }
    }
}

struct FakeFamily(Fake);

impl Snapshots for FakeFamily {
    fn bytes(&self, _at: u32) -> u64 {
        100
    }
    fn save(&mut self, _owner: *mut core::ffi::c_void, at: u32) -> Result<Saved, StoreError> {
        let mut s = self.0.0.borrow_mut();
        if s.fail_save {
            return Err(StoreError::CopyFailed);
        }
        s.live += 1;
        Ok(Box::new(State { at }))
    }
    fn restore(&mut self, _owner: *mut core::ffi::c_void, saved: &Saved) -> Result<(), StoreError> {
        let mut s = self.0.0.borrow_mut();
        if s.fail_restore {
            return Err(StoreError::CopyFailed);
        }
        s.restored = saved.downcast_ref::<State>().map(|st| st.at);
        Ok(())
    }
    fn drop_saved(&mut self, _saved: Saved) {
        let mut s = self.0.0.borrow_mut();
        s.live -= 1;
    }
    fn saved_ptr(saved: &Saved) -> *mut core::ffi::c_void
    where
        Self: Sized,
    {
        saved.downcast_ref::<State>().unwrap() as *const State as *mut State
            as *mut core::ffi::c_void
    }
}

struct FakePages(Fake);

impl Pages for FakePages {
    fn bytes(&self) -> u64 {
        10
    }
    fn retain(&mut self, id: u32) {
        self.0.retain(id as usize);
    }
    fn release(&mut self, id: u32) {
        self.0.release(id as usize);
    }
    fn holders(&self, id: u32) -> u32 {
        self.0.refs(id as usize)
    }
    fn available(&self) -> usize {
        self.0.available()
    }
    fn hold(&mut self, out: &mut [u32]) -> bool {
        let mut s = self.0.0.borrow_mut();
        if s.fail_hold {
            return false;
        }
        let mut n = 0usize;
        for (id, r) in s.refs.iter().enumerate().skip(32) {
            if n < out.len() && *r == 0 {
                out[n] = id as u32;
                n += 1;
            }
        }
        if n < out.len() {
            return false;
        }
        for id in out.iter() {
            s.refs[*id as usize] = 1;
        }
        true
    }
}

struct FakeHooks(Fake);

impl crate::prompt_radix_parts::PartHooks for FakeHooks {
    fn bytes(&self, _group: u32, _at: u32) -> u64 {
        0
    }
    fn copy(
        &mut self,
        _owner: *mut core::ffi::c_void,
        _group: u32,
        _at: u32,
        _dst: crate::prompt_radix_parts::Part,
    ) -> Result<(), crate::Error> {
        Ok(())
    }
    fn restore(
        &mut self,
        _owner: *mut core::ffi::c_void,
        _group: u32,
        _src: crate::prompt_radix_parts::Part,
    ) -> Result<(), crate::Error> {
        Ok(())
    }
    fn copy_rows(
        &mut self,
        _owner: *mut core::ffi::c_void,
        group: u32,
        src: u32,
        dst: u32,
        rows: u32,
    ) -> Result<(), crate::Error> {
        let mut s = self.0.0.borrow_mut();
        s.rows.push([group, src, dst, rows]);
        s.queued = Some(dst);
        if s.fail_rows {
            drop(s);
            return Err(crate::Error::Backend("CopyFailed".into()));
        }
        Ok(())
    }
    fn fence(&mut self, _owner: *mut core::ffi::c_void) {
        let mut s = self.0.0.borrow_mut();
        s.fences += 1;
        if let Some(id) = s.queued {
            let held = s.refs[id as usize] > 0;
            s.held_at_fence = s.held_at_fence && held;
        }
        s.queued = None;
    }
}

fn seq(n: usize, from: u32) -> Vec<u32> {
    (0..n as u32).map(|i| from + i).collect()
}

fn pool(rules: Rules) -> Pool<'static> {
    let page = rules.page;
    Pool::init(Layout { families: &FAMS, page }, 64 * u64::from(page), 1, 0).unwrap()
}

/// A store opened over the fake's pages and groups, as upstream's
/// `Store.initGroups` (rules, flags and hooks).
fn open_with(f: &Fake, rules: Rules, groups: &Groups<'_>, hooks: bool) -> Store<'static> {
    let hooks: Option<Box<dyn crate::prompt_radix_parts::PartHooks>> = if hooks {
        Some(Box::new(FakeHooks(f.clone())))
    } else {
        None
    };
    let tree = RadixTree::groups(
        Box::new(FakeFamily(f.clone())),
        hooks,
        rules.page as usize,
        rules.lookahead as usize,
        groups,
        rules,
        true,
    )
    .unwrap();
    let mut s = Store::new(pool(rules), Policy::default())
        .with_radix(Box::new(tree))
        .with_radix_pages(Box::new(FakePages(f.clone())));
    s.rules = rules;
    s.tails = groups.tails;
    s.page_only = groups.none();
    s
}

/// Upstream `newStore` (`prompt_radix_test.zig:100`).
fn new_store(f: &Fake, rules: Rules) -> Store<'static> {
    open_with(f, rules, &Groups::default(), false)
}

/// Upstream `open` (`prompt_radix_tail_test.zig:139`).
fn open(f: &Fake, rules: Rules, groups: Groups<'_>) -> Store<'static> {
    let mut s = open_with(f, rules, &groups, true);
    s.limit(Limits { pages: 16, snaps: 4 });
    s
}

const TAILS: Groups<'static> = Groups { prefix_rows: &[], parts: &[], legacy: true, tails: true };

const EMPTY_GROUPS: Groups<'static> = Groups { prefix_rows: &[], parts: &[], legacy: true, tails: false };

fn unplanned() -> Rules {
    Rules { page: 4, lookahead: 0, min_gap: 1, min_prompt: 0, ..Rules::default() }
}

fn planned() -> Rules {
    Rules { page: 4, lookahead: 0, min_gap: 1, min_prompt: 0, planned: true, grid: 8, ..Rules::default() }
}

/// Upstream `passQuery` (`prompt_radix_test.zig:88`): begin, then keep at
/// every mark, the stream swapping its pages for the tree's.
fn pass_query(
    f: &Fake,
    s: &mut Store<'_>,
    q: Query<'_>,
    history: u32,
    shared: &[u32],
    mine: &mut Vec<u32>,
) -> tensorfold_core::prompt_radix::Plan {
    mine.clear();
    let plan = s
        .begin(&q, history, shared, std::ptr::null_mut(), mine)
        .unwrap();
    let more = q.key.len().div_ceil(4) - mine.len();
    let fresh = f.lane(more);
    mine.extend_from_slice(&fresh);
    for &m in &plan.marks {
        let n = m as usize / 4;
        let mut path = vec![0u32; n];
        let kept = s.keep(&q, m, std::ptr::null_mut(), &mine[..n], &mut path[..n]);
        for (i, id) in path[..kept.shared].iter().enumerate() {
            if mine[i] != *id {
                f.add_ref(*id as usize, 1);
                f.sub_ref(mine[i] as usize, 1);
                mine[i] = *id;
            }
        }
    }
    plan
}

fn pass(
    f: &Fake,
    s: &mut Store<'_>,
    prompt: &[u32],
    history: u32,
    shared: &[u32],
    mine: &mut Vec<u32>,
) -> tensorfold_core::prompt_radix::Plan {
    pass_query(f, s, Query::of(prompt), history, shared, mine)
}

fn snaps(s: &Store<'_>) -> usize {
    s.tree.as_ref().unwrap().snaps()
}

fn held_pages(s: &Store<'_>) -> usize {
    s.tree.as_ref().unwrap().held_pages()
}

fn counts(s: &Store<'_>) -> tensorfold_core::prompt_radix::RadixCounts {
    s.tree.as_ref().unwrap().counts()
}

fn held_bytes(s: &Store<'_>, f: &Fake) -> u64 {
    let pages = FakePages(f.clone());
    s.tree.as_ref().unwrap().held_bytes(&pages)
}

fn concrete<'a>(s: &'a Store<'_>) -> &'a RadixTree {
    s.tree
        .as_ref()
        .unwrap()
        .as_any()
        .downcast_ref::<RadixTree>()
        .unwrap()
}

// ---------------------------------------------------------------------------
// prompt_radix_test.zig walks
// ---------------------------------------------------------------------------

/// Upstream `prompt_radix_test.zig:113`.
#[test]
fn one_salt_isolates_identical_paged_cache_keys() {
    let f = Fake::new();
    let rules = Rules { page: 4, min_gap: 8, min_prompt: 0, ..Rules::default() };
    let mut s = new_store(&f, rules);
    s.limit(Limits { pages: 40, snaps: 8 });
    let mut mine = Vec::new();
    let tokens = seq(24, 0);
    let mut q = Query::salted(&tokens, Some(1));
    let mut plan = pass_query(&f, &mut s, q, 20, &[], &mut mine);
    assert_eq!(plan.from, 0);
    f.leave(&mine);
    q = Query::salted(&tokens, Some(2));
    plan = pass_query(&f, &mut s, q, 20, &[], &mut mine);
    assert_eq!(plan.from, 0);
    f.leave(&mine);
    q = Query::salted(&tokens, Some(1));
    plan = pass_query(&f, &mut s, q, 20, &[], &mut mine);
    assert_eq!(plan.from, 20);
    f.leave(&mine);
}

/// Upstream `prompt_radix_test.zig:134`.
#[test]
fn a_conversation_resumes_where_its_history_ended_and_the_pages_below_the_resume_point_are_shared() {
    let f = Fake::new();
    let rules = Rules { page: 4, min_gap: 8, min_prompt: 0, ..Rules::default() };
    let mut s = new_store(&f, rules);
    s.limit(Limits { pages: 40, snaps: 8 });
    let mut mine = Vec::new();
    let t1 = seq(24, 0);
    let mut plan = pass(&f, &mut s, &t1, 20, &[], &mut mine);
    assert_eq!(plan.from, 0);
    assert_eq!(plan.marks, [20]);
    let first = mine.clone();
    f.leave(&mine);
    let t2 = seq(40, 0);
    plan = pass(&f, &mut s, &t2, 36, &[], &mut mine);
    assert_eq!(plan.from, 20);
    assert_eq!(&first[..5], &mine[..5]);
    assert_eq!(plan.marks, [36]);
    f.leave(&mine);
    let mut edited = seq(40, 0);
    edited[9] = 999;
    plan = pass(&f, &mut s, &edited, 36, &[], &mut mine);
    assert_eq!(plan.from, 0);
    f.leave(&mine);
    let c = counts(&s);
    assert_eq!(c.hits, 1);
    assert_eq!(c.misses, 2);
    assert_eq!(snaps(&s) as u32, f.live());
}

/// Upstream `prompt_radix_test.zig:165`.
#[test]
fn marks_the_history_the_stable_prefix_shared_blocks_and_the_last_page() {
    let f = Fake::new();
    let s = new_store(&f, Rules { page: 4, min_gap: 8, min_prompt: 0, tail: true, ..Rules::default() });
    let prompt = seq(48, 0);
    let mut prev = seq(30, 0);
    prev[28] = 77;
    assert_eq!(s.marks(&Query::of(&prompt), 0, 41, &[12], &prev), [12, 28, 40]);
    assert_eq!(s.marks(&Query::of(&prompt), 28, 41, &[12], &prev), [40]);
    assert_eq!(s.marks(&Query::of(&prompt), 0, 0, &[], &[]), [44]);
    assert_eq!(s.marks(&Query::of(&prompt), 0, 41, &[36], &[]), [40]);
}

/// Upstream `prompt_radix_test.zig:182`.
#[test]
fn a_shared_cut_outlives_the_conversation_that_made_it_and_a_state_its_conversation_moved_past_goes_first() {
    let f = Fake::new();
    let mut s = new_store(&f, Rules { page: 4, min_gap: 16, min_prompt: 0, ..Rules::default() });
    s.limit(Limits { pages: 40, snaps: 3 });
    let mut mine = Vec::new();
    let p1 = seq(48, 0);
    pass(&f, &mut s, &p1, 36, &[16], &mut mine);
    f.leave(&mine);
    let p2 = seq(72, 0);
    pass(&f, &mut s, &p2, 64, &[16], &mut mine);
    f.leave(&mine);
    assert_eq!(snaps(&s), 3);
    let mut p3 = seq(48, 500);
    p3[..16].copy_from_slice(&p1[..16]);
    let plan = pass(&f, &mut s, &p3, 36, &[16], &mut mine);
    f.leave(&mine);
    assert_eq!(plan.from, 16);
    assert_eq!(snaps(&s), 3);
    assert_eq!(s.find_prompt(&Query::of(&p1)).unwrap().at, 16);
    assert_eq!(s.find_prompt(&Query::of(&p2)).unwrap().at, 64);
    assert_eq!(counts(&s).evicted, 1);
    assert_eq!(snaps(&s) as u32, f.live());
}

/// Upstream `prompt_radix_test.zig:212`.
#[test]
fn an_entry_that_was_resumed_outlives_one_that_was_not_though_it_is_older() {
    let f = Fake::new();
    let rules = Rules { page: 4, min_gap: 8, min_prompt: 0, ..Rules::default() };
    let mut s = new_store(&f, rules);
    s.limit(Limits { pages: 40, snaps: 2 });
    let mut mine = Vec::new();
    let first = seq(24, 0);
    pass(&f, &mut s, &first, 20, &[], &mut mine);
    f.leave(&mine);
    let again = seq(26, 0);
    assert_eq!(pass(&f, &mut s, &again, 0, &[], &mut mine).from, 20);
    f.leave(&mine);
    let second = seq(24, 100);
    pass(&f, &mut s, &second, 20, &[], &mut mine);
    f.leave(&mine);
    let third = seq(24, 200);
    pass(&f, &mut s, &third, 20, &[], &mut mine);
    f.leave(&mine);
    assert!(s.find_prompt(&Query::of(&again)).is_some());
    assert!(s.find_prompt(&Query::of(&seq(26, 100))).is_none());
    assert!(s.find_prompt(&Query::of(&seq(26, 200))).is_some());
    assert_eq!(snaps(&s) as u32, f.live());
}

/// Upstream `prompt_radix_test.zig:239`.
#[test]
fn a_state_past_the_limits_is_refused_and_a_failed_copy_keeps_no_state() {
    let f = Fake::new();
    let rules = Rules { page: 4, min_gap: 8, min_prompt: 0, ..Rules::default() };
    let mut s = new_store(&f, rules);
    let mut mine = Vec::new();
    let t = seq(24, 0);
    s.limit(Limits { pages: 2, snaps: 2 });
    assert!(pass(&f, &mut s, &t, 20, &[], &mut mine).marks.is_empty());
    f.leave(&mine);
    assert_eq!(counts(&s).refused, 1);
    s.limit(Limits { pages: 40, snaps: 2 });
    f.set_fail_save(true);
    pass(&f, &mut s, &t, 20, &[], &mut mine);
    f.leave(&mine);
    assert_eq!(snaps(&s), 0);
    assert_eq!(counts(&s).failed, 1);
    f.set_fail_save(false);
    pass(&f, &mut s, &t, 20, &[], &mut mine);
    f.leave(&mine);
    assert_eq!(snaps(&s), 1);
    let mut path = vec![0u32; 5];
    let kept_ids = [0u32, 1, 2, 3, 4];
    let _ = s.keep(&Query::of(&t), 20, std::ptr::null_mut(), &kept_ids, &mut path);
    assert_eq!(f.live(), 1);
    f.set_fail_restore(true);
    let longer = seq(30, 0);
    let plan = pass(&f, &mut s, &longer, 24, &[], &mut mine);
    f.leave(&mine);
    assert_eq!(plan.from, 0);
    assert_eq!(counts(&s).failed, 2);
    assert_eq!(snaps(&s) as u32, f.live());
}

/// Upstream `prompt_radix_test.zig:277`.
#[test]
fn reclaim_frees_the_pages_of_the_least_valuable_leaf_nobody_holds_and_spares_the_pages_a_stream_holds() {
    let f = Fake::new();
    let rules = Rules { page: 4, min_gap: 8, min_prompt: 0, ..Rules::default() };
    let mut s = new_store(&f, rules);
    s.limit(Limits { pages: 40, snaps: 4 });
    let mut mine = Vec::new();
    let x = seq(24, 0);
    pass(&f, &mut s, &x, 20, &[], &mut mine);
    f.leave(&mine);
    let y = seq(24, 100);
    pass(&f, &mut s, &y, 20, &[], &mut mine);
    let y_pages = mine[..5].to_vec();
    f.leave(&mine);
    let rest = f.lane(54);
    assert_eq!(f.available(), 0);
    assert!(s.reclaim(3));
    assert_eq!(snaps(&s), 1);
    assert!(s.find_prompt(&Query::of(&seq(26, 0))).is_none());
    f.take(&y_pages);
    assert!(!s.reclaim(100));
    assert_eq!(snaps(&s), 1);
    f.leave(&y_pages);
    f.leave(&rest);
    s.limit(Limits { pages: 40, snaps: 0 });
    assert_eq!(held_pages(&s), 0);
    assert_eq!(f.live(), 0);
}

/// Upstream `prompt_radix_test.zig:308`.
#[test]
fn a_history_every_turn_resumes_again_after_one_kept_a_longer_state_is_a_branch_point() {
    let f = Fake::new();
    let rules = Rules { page: 4, min_gap: 8, min_prompt: 0, ..Rules::default() };
    let mut s = new_store(&f, rules);
    s.limit(Limits { pages: 40, snaps: 3 });
    let mut mine = Vec::new();
    let history = seq(24, 0);
    pass(&f, &mut s, &history, 20, &[], &mut mine);
    f.leave(&mine);
    let mut turn = seq(32, 0);
    for k in 1..3u32 {
        for (i, t) in turn[20..].iter_mut().enumerate() {
            *t = 100 * k + i as u32;
        }
        assert_eq!(pass(&f, &mut s, &turn, 28, &[], &mut mine).from, 20);
        f.leave(&mine);
    }
    assert_eq!(snaps(&s), 3);
    let other = seq(24, 500);
    pass(&f, &mut s, &other, 20, &[], &mut mine);
    f.leave(&mine);
    assert_eq!(counts(&s).evicted, 1);
    for (i, t) in turn[20..].iter_mut().enumerate() {
        *t = 300 + i as u32;
    }
    assert_eq!(pass(&f, &mut s, &turn, 28, &[], &mut mine).from, 20);
    f.leave(&mine);
    assert_eq!(snaps(&s) as u32, f.live());
}

/// A golden pass row (`prompt_radix_test.zig:377`).
#[derive(Debug, PartialEq, Eq)]
struct Row {
    from: u32,
    marks: Vec<u32>,
    snaps: usize,
    pages: usize,
    bytes: u64,
    hits: u64,
    misses: u64,
    kept: u64,
    evicted: u64,
    refused: u64,
}

/// Two conversations over a shared system block, a growing and an edited turn,
/// a third prompt that evicts, a refusal.
fn golden_run(f: &Fake, s: &mut Store<'_>) -> Vec<Row> {
    let mut mine = Vec::new();
    let mut edited = seq(42, 0);
    edited[25] = 999;
    let mut other = vec![0u32; 32];
    other[..13].copy_from_slice(&seq(13, 0));
    other[13..].copy_from_slice(&seq(19, 200));
    let p1 = seq(30, 0);
    let p2 = seq(42, 0);
    let p3 = seq(56, 0);
    let p4 = seq(30, 300);
    let p5 = seq(92, 400);
    let passes: [(&[u32], u32, &[u32]); 7] = [
        (&p1, 0, &[12]),
        (&p2, 30, &[12]),
        (&other, 0, &[12]),
        (&edited, 30, &[12]),
        (&p3, 42, &[12]),
        (&p4, 20, &[]),
        (&p5, 88, &[]),
    ];
    let mut out = Vec::new();
    for (prompt, history, shared) in passes {
        let plan = pass(f, s, prompt, history, shared, &mut mine);
        let c = counts(s);
        out.push(Row {
            from: plan.from,
            marks: plan.marks.clone(),
            snaps: snaps(s),
            pages: held_pages(s),
            bytes: held_bytes(s, f),
            hits: c.hits,
            misses: c.misses,
            kept: c.kept,
            evicted: c.evicted,
            refused: c.refused,
        });
        f.leave(&mine);
    }
    out
}

/// Upstream `prompt_radix_test.zig:366`.
#[test]
fn golden_lookahead_0_and_no_grid_as_hips_families_and_qwens_cuda_path_keep_resume_and_evict_the_same() {
    let f = Fake::new();
    let mut s = new_store(&f, Rules { page: 4, min_gap: 16, min_prompt: 0, tail: true, ..Rules::default() });
    s.limit(Limits { pages: 20, snaps: 4 });
    let rows = golden_run(&f, &mut s);
    let row = |from, marks: &[u32], snaps, pages, bytes, hits, misses, kept, evicted, refused| Row {
        from,
        marks: marks.to_vec(),
        snaps,
        pages,
        bytes,
        hits,
        misses,
        kept,
        evicted,
        refused,
    };
    let want = [
        row(0, &[28], 1, 7, 170, 0, 1, 1, 0, 0),
        row(28, &[], 1, 7, 170, 1, 1, 1, 0, 0),
        row(0, &[28], 2, 11, 310, 1, 2, 2, 0, 0),
        row(0, &[28], 3, 12, 420, 1, 3, 3, 0, 0),
        row(28, &[40], 4, 15, 550, 2, 3, 4, 0, 0),
        row(0, &[20], 4, 20, 600, 2, 4, 5, 1, 0),
        row(0, &[], 4, 20, 600, 2, 5, 5, 1, 1),
    ];
    assert_eq!(rows.len(), want.len());
    for (w, r) in want.iter().zip(rows.iter()) {
        assert_eq!(w.marks, r.marks);
        assert_eq!(w, r);
    }
    assert_eq!(snaps(&s) as u32, f.live());
}

/// Upstream `prompt_radix_test.zig:396`.
#[test]
fn lookahead_1_a_state_resumes_when_the_token_past_it_repeats_and_not_when_it_differs() {
    let f = Fake::new();
    let mut s = new_store(&f, Rules { page: 4, min_gap: 8, min_prompt: 0, lookahead: 1, ..Rules::default() });
    s.limit(Limits { pages: 40, snaps: 8 });
    let mut mine = Vec::new();
    let t1 = seq(24, 0);
    let mut plan = pass(&f, &mut s, &t1, 20, &[], &mut mine);
    assert_eq!(plan.marks, [20]);
    f.leave(&mine);
    let t2 = seq(32, 0);
    plan = pass(&f, &mut s, &t2, 28, &[], &mut mine);
    assert_eq!(plan.from, 20);
    f.leave(&mine);
    let mut t3 = seq(32, 0);
    t3[20] = 999;
    plan = pass(&f, &mut s, &t3, 28, &[], &mut mine);
    assert_eq!(plan.from, 0);
    f.leave(&mine);
    assert_eq!(s.find_prompt(&Query::of(&seq(21, 0))).unwrap().at, 20);
    assert!(s.find_prompt(&Query::of(&seq(20, 0))).is_none());
    assert_eq!(snaps(&s) as u32, f.live());
}

/// Pages a second conversation takes from a first's state at 20 when it keeps
/// at 20 too, parting from it at `branch` (`prompt_radix_test.zig:409`).
fn shared_after(branch: usize, lookahead: u32) -> usize {
    let f = Fake::new();
    let mut s = new_store(&f, Rules { page: 4, min_gap: 8, min_prompt: 0, lookahead, ..Rules::default() });
    s.limit(Limits { pages: 40, snaps: 8 });
    let mut mine = Vec::new();
    pass(&f, &mut s, &seq(24, 0), 20, &[], &mut mine);
    f.leave(&mine);
    let mut second = seq(24, 0);
    second[branch] = 999;
    let own = f.lane(5);
    let mut path = vec![0u32; 5];
    let kept = s.keep(&Query::of(&second), 20, std::ptr::null_mut(), &own, &mut path);
    f.leave(&own);
    assert!(kept.held);
    assert_eq!(snaps(&s) as u32, f.live());
    own.iter().zip(path.iter()).filter(|(o, p)| o != p).count()
}

/// Upstream `prompt_radix_test.zig:449`.
#[test]
fn lookahead_1_a_conversation_shares_only_the_pages_whose_next_token_it_still_repeats() {
    assert_eq!(shared_after(20, 0), 5);
    assert_eq!(shared_after(20, 1), 4);
    assert_eq!(shared_after(16, 0), 4);
    assert_eq!(shared_after(16, 1), 3);
    assert_eq!(shared_after(17, 1), 4);
}

/// Upstream `prompt_radix_test.zig:459`.
#[test]
fn planned_marks_and_resumes_sit_on_the_grid_never_on_a_page_between() {
    let f = Fake::new();
    let mut s = new_store(
        &f,
        Rules { page: 4, min_gap: 8, min_prompt: 0, tail: true, planned: true, grid: 8, ..Rules::default() },
    );
    s.limit(Limits { pages: 40, snaps: 8 });
    assert_eq!(s.marks(&Query::of(&seq(48, 0)), 0, 41, &[12], &[]), [8, 40]);
    let mut mine = Vec::new();
    let mut plan = pass(&f, &mut s, &seq(24, 0), 20, &[], &mut mine);
    assert_eq!(plan.marks, [16]);
    f.leave(&mine);
    plan = pass(&f, &mut s, &seq(40, 0), 36, &[], &mut mine);
    assert_eq!(plan.from, 16);
    f.leave(&mine);
    assert_eq!(snaps(&s) as u32, f.live());
}

/// Upstream `prompt_radix_test.zig:479`.
#[test]
fn planned_a_keep_off_the_grid_is_refused_one_on_it_kept() {
    let f = Fake::new();
    let mut s = new_store(&f, Rules { page: 4, min_gap: 8, min_prompt: 0, planned: true, grid: 8, ..Rules::default() });
    s.limit(Limits { pages: 40, snaps: 8 });
    let own = f.lane(4);
    let mut path = vec![0u32; 4];
    let prompt = seq(24, 0);
    assert!(!s.keep(&Query::of(&prompt), 12, std::ptr::null_mut(), &own[..3], &mut path[..3]).held);
    assert_eq!(snaps(&s), 0);
    assert!(s.keep(&Query::of(&prompt), 16, std::ptr::null_mut(), &own, &mut path).held);
    assert_eq!(snaps(&s), 1);
    f.leave(&own);
}

/// Upstream `prompt_radix_test.zig:503`.
#[test]
fn the_trees_deepest_state_is_the_deepest_at_a_multiple_of_the_step_it_is_asked_for() {
    let f = Fake::new();
    let rules = Rules { page: 4, min_gap: 8, min_prompt: 0, ..Rules::default() };
    let mut s = new_store(&f, rules);
    s.limit(Limits { pages: 40, snaps: 8 });
    let mut mine = Vec::new();
    let prompt = seq(24, 0);
    pass(&f, &mut s, &prompt, 12, &[], &mut mine);
    f.leave(&mine);
    let t = s.tree.as_ref().unwrap();
    let key = Query::of(&prompt);
    let deep4 = t.deepest(key.key_of(prompt.len()), 20, &|at| at % 4 == 0);
    assert_eq!(t.node_end(deep4.unwrap()), 12);
    assert!(t.deepest(key.key_of(prompt.len()), 20, &|at| at % 8 == 0).is_none());
}

/// Upstream `prompt_radix_test.zig:519`.
#[test]
fn glms_shape_a_grid_of_four_pages_and_lookahead_1_a_chat_resumes_at_its_histories_grid_point_sharing_its_pages() {
    let f = Fake::new();
    let mut s = new_store(
        &f,
        Rules { page: 4, min_gap: 16, min_prompt: 0, lookahead: 1, planned: true, grid: 16, ..Rules::default() },
    );
    s.limit(Limits { pages: 40, snaps: 8 });
    let mut mine = Vec::new();
    let mut plan = pass(&f, &mut s, &seq(40, 0), 36, &[], &mut mine);
    assert_eq!(plan.marks, [32]);
    let first = mine[..8].to_vec();
    f.leave(&mine);
    plan = pass(&f, &mut s, &seq(56, 0), 52, &[], &mut mine);
    assert_eq!(plan.from, 32);
    assert_eq!(&first[..], &mine[..8]);
    assert_eq!(plan.marks, [48]);
    f.leave(&mine);
    assert_eq!(snaps(&s), 2);
    assert_eq!(held_pages(&s), 12);
    assert_eq!(snaps(&s) as u32, f.live());
}

/// Upstream `prompt_radix_test.zig:542`.
#[test]
fn a_store_refuses_rules_it_cannot_keep_no_page_or_a_planned_grid_that_is_no_multiple_of_the_page() {
    let f = Fake::new();
    let bad = |rules: Rules| {
        RadixTree::groups(
            Box::new(FakeFamily(f.clone())),
            None,
            4,
            0,
            &Groups::default(),
            rules,
            true,
        )
        .is_err()
    };
    assert!(bad(Rules { page: 0, ..Rules::default() }));
    assert!(bad(Rules { page: 4, planned: true, ..Rules::default() }));
    assert!(bad(Rules { page: 4, planned: true, grid: 6, ..Rules::default() }));
    let mut s = new_store(&f, Rules { page: 4, planned: true, grid: 8, ..Rules::default() });
    s.deinit();
}

// ---------------------------------------------------------------------------
// prompt_radix_tail_test.zig walks
// ---------------------------------------------------------------------------

/// Upstream `Resume` (`prompt_radix_tail_test.zig:151`).
struct Resume {
    plan: tensorfold_core::prompt_radix::Plan,
    adopt: Vec<u32>,
}

impl Resume {
    fn of(s: &mut Store<'_>, q: Query<'_>) -> Resume {
        let mut adopt = Vec::new();
        let plan = s
            .begin(&q, q.prompt_len, &[], std::ptr::null_mut(), &mut adopt)
            .unwrap();
        Resume { plan, adopt }
    }
    fn end(self, s: &mut Store<'_>, f: &Fake) {
        f.leave(&self.adopt);
        s.finish(std::ptr::null_mut(), &self.plan.copies);
    }
}

/// Upstream `prompt_radix_tail_test.zig:115` (the first walk also reads
/// `lanes.paged_why`, ported as `Store::diagnose`).
#[test]
fn paged_miss_why_tails_use_their_own_image_identity_and_prefer_the_matching_namespace() {
    let f = Fake::new();
    let mut s = open(&f, unplanned(), TAILS);
    let prompt = seq(10, 1);
    let mut q = Query { namespace: 1, ..Query::of(&prompt) };
    let images = [tensorfold_core::prompt_radix::Identity {
        at: 4,
        tokens: 1,
        gh: 1,
        gw: 1,
        hash: 7,
    }];
    q.images = &images;
    let mine = [0u32, 1];
    f.take(&mine);
    let mut path = vec![0u32; 1];
    assert!(s.keep(&q, 6, std::ptr::null_mut(), &mine, &mut path).held);
    q.namespace = 2;
    assert!(s.keep(&q, 6, std::ptr::null_mut(), &mine, &mut path).held);
    q.namespace = 1;
    assert_eq!(s.find_prompt(&q).unwrap().at, 6);
    assert_eq!(s.diagnose(&q, 0).reason, Reason::BetweenMarks);
    let other = [tensorfold_core::prompt_radix::Identity {
        at: 4,
        tokens: 1,
        gh: 1,
        gw: 1,
        hash: 8,
    }];
    q.images = &other;
    assert!(s.find_prompt(&q).is_none());
    assert_eq!(s.diagnose(&q, 0).reason, Reason::ImageChanged);
    f.leave(&mine);
}

/// Upstream `prompt_radix_tail_test.zig:169`.
#[test]
fn the_same_off_page_position_marks_a_tail_with_tails_and_its_page_edge_without() {
    let f = Fake::new();
    let with = open(&f, unplanned(), TAILS);
    let without = open_with(&f, unplanned(), &Groups { legacy: true, tails: false, ..EMPTY_GROUPS }, false);
    let mut without = without;
    without.limit(Limits { pages: 16, snaps: 4 });
    let prompt = seq(10, 1);
    let a = with.marks(&Query::of(&prompt), 0, 6, &[], &[]);
    let b = without.marks(&Query::of(&prompt), 0, 6, &[], &[]);
    assert_eq!(a, [6]);
    assert_eq!(b, [4]);
}

/// Upstream `prompt_radix_tail_test.zig:185`.
#[test]
fn a_tail_keeps_its_rows_as_a_held_copy_and_a_prompt_that_diverges_past_them_resumes_there_through_a_copy() {
    let f = Fake::new();
    let mut s = open(&f, unplanned(), TAILS);
    let prompt = seq(10, 1);
    let mine = [0u32, 1];
    f.take(&mine);
    let mut path = vec![0u32; 1];
    let kept = s.keep(&Query::of(&prompt), 6, std::ptr::null_mut(), &mine, &mut path);
    assert!(kept.held);
    assert_eq!(kept.shared, 1);
    assert_eq!(held_pages(&s), 2);
    assert_eq!(f.nrows(), 1);
    let tail_id = f.row(0)[2];
    assert_eq!(f.row(0), [0, 1, tail_id, 2]);
    assert_eq!(f.refs(1), 1);
    f.leave(&mine);
    let t = concrete(&s);
    let edge = t.tree.nodes[t.tree.root as usize].kids[0];
    {
        let node = &t.tree.nodes[edge as usize];
        assert!(node.entry.is_none());
        assert_eq!(node.tails.len(), 1);
    }
    let mut diverged = seq(10, 1);
    diverged[6] = 99;
    let r = Resume::of(&mut s, Query::of(&diverged));
    assert_eq!(r.plan.from, 6);
    assert_eq!(f.restored(), Some(6));
    assert_eq!(r.adopt, [0]);
    assert_eq!(r.plan.copies.len(), 1);
    assert_eq!(r.plan.copies[0], Copy { group: 0, index: 1, src: tail_id, rows: 2 });
    assert_eq!(f.refs(tail_id as usize), 2);
    r.end(&mut s, &f);
    assert_eq!(f.refs(tail_id as usize), 1);
    let mut other = seq(10, 1);
    other[5] = 99;
    let miss = Resume::of(&mut s, Query::of(&other));
    assert_eq!(miss.plan.from, 0);
    miss.end(&mut s, &f);
    assert_eq!(f.writes(tail_id), 1);
}

/// Upstream `prompt_radix_tail_test.zig:226`.
#[test]
fn a_tail_inside_the_first_page_hangs_on_the_root_kept_found_resumed_and_evicted() {
    let f = Fake::new();
    let mut s = open(&f, unplanned(), TAILS);
    let prompt = seq(10, 1);
    let mine = [0u32];
    f.take(&mine);
    let mut path: Vec<u32> = Vec::new();
    assert!(s.keep(&Query::of(&prompt), 3, std::ptr::null_mut(), &mine, &mut path).held);
    f.leave(&mine);
    let t = concrete(&s);
    let root = t.tree.root as usize;
    assert_eq!(t.tree.nodes[root].tails.len(), 1);
    let tail_id = t.tree.nodes[root].tails[0].tail.as_ref().unwrap().ids[0];
    let r = Resume::of(&mut s, Query::of(&prompt));
    assert_eq!(r.plan.from, 3);
    assert!(r.adopt.is_empty());
    assert_eq!(r.plan.copies[0], Copy { group: 0, index: 0, src: tail_id, rows: 3 });
    r.end(&mut s, &f);
    s.limit(Limits { pages: 16, snaps: 0 });
    assert_eq!(snaps(&s), 0);
    assert_eq!(f.refs(tail_id as usize), 0);
    assert!(!s.keep(&Query::of(&prompt), 3, std::ptr::null_mut(), &mine, &mut path).held);
    s.limit(Limits { pages: 16, snaps: 4 });
    f.take(&mine);
    assert!(s.keep(&Query::of(&prompt), 3, std::ptr::null_mut(), &mine, &mut path).held);
    f.leave(&mine);
    assert!(s.reclaim(64));
    assert_eq!(held_pages(&s), 0);
}

/// Upstream `prompt_radix_tail_test.zig:255`.
#[test]
fn the_deepest_usable_tail_on_one_edge_wins_three_tails_a_requests_starts_and_a_diverging_prompt() {
    let f = Fake::new();
    let mut s = open(&f, planned(), TAILS);
    let prompt = seq(12, 1);
    for at in [5u32, 6, 7] {
        let mine = [0u32, 1];
        f.take(&mine);
        let mut path = vec![0u32; 1];
        let q = Query { starts: &[at], ..Query::of(&prompt) };
        assert!(s.keep(&q, at, std::ptr::null_mut(), &mine, &mut path).held);
        f.leave(&mine);
    }
    let t = concrete(&s);
    let kid = t.tree.nodes[t.tree.root as usize].kids[0];
    assert_eq!(t.tree.nodes[kid as usize].tails.len(), 3);
    let both = Query { starts: &[5, 7], ..Query::of(&prompt) };
    assert_eq!(s.find_prompt(&both).unwrap().at, 7);
    let mut diverged = seq(12, 1);
    diverged[6] = 99;
    let q = Query { starts: &[5, 7], ..Query::of(&diverged) };
    assert_eq!(s.find_prompt(&q).unwrap().at, 5);
    let at6 = Query { starts: &[6], ..Query::of(&diverged) };
    assert_eq!(s.find_prompt(&at6).unwrap().at, 6);
}

/// Upstream `prompt_radix_tail_test.zig:278`.
#[test]
fn a_tail_at_a_grid_row_inside_a_requests_chunk_is_refused_and_so_is_one_off_the_grid_without_a_start() {
    let f = Fake::new();
    let mut s = open(&f, planned(), TAILS);
    let prompt = seq(12, 1);
    let mine = [0u32, 1, 2];
    f.take(&mine);
    let mut path = [0u32; 2];
    let q = Query { starts: &[5], ..Query::of(&prompt) };
    assert!(!s.keep(&q, 8, std::ptr::null_mut(), &mine[..2], &mut path[..2]).held);
    assert!(!s.keep(&Query::of(&prompt), 6, std::ptr::null_mut(), &mine[..2], &mut path[..1]).held);
    assert_eq!(snaps(&s), 0);
    f.leave(&mine);
}

/// Upstream `prompt_radix_tail_test.zig:292`.
#[test]
fn a_page_only_store_keeps_whole_pages_without_entries_and_tails_as_entries_only_with_state_slots() {
    let f = Fake::new();
    let mut s = open(&f, unplanned(), Groups { legacy: false, tails: true, ..EMPTY_GROUPS });
    s.limit(Limits { pages: 16, snaps: 0 });
    let prompt = seq(10, 1);
    let mine = [0u32, 1];
    let mut path = vec![0u32; 1];
    f.take(&mine);
    let pages_only = s.keep(&Query::of(&prompt), 6, std::ptr::null_mut(), &mine, &mut path);
    assert!(!pages_only.held);
    assert_eq!(pages_only.shared, 1);
    assert_eq!(held_pages(&s), 1);
    s.limit(Limits { pages: 16, snaps: 2 });
    assert!(s.keep(&Query::of(&prompt), 6, std::ptr::null_mut(), &mine, &mut path).held);
    f.leave(&mine);
    assert_eq!(snaps(&s), 1);
    let r = Resume::of(&mut s, Query::of(&prompt));
    assert_eq!(r.plan.from, 6);
    assert_eq!(r.plan.copies.len(), 1);
    r.end(&mut s, &f);
    let mut other = seq(10, 1);
    other[5] = 99;
    let edge = Resume::of(&mut s, Query::of(&other));
    assert_eq!(edge.plan.from, 4);
    assert_eq!(edge.plan.copies.len(), 0);
    edge.end(&mut s, &f);
}

/// Upstream `prompt_radix_tail_test.zig:320`.
#[test]
fn a_later_prompt_that_diverges_inside_a_tails_rows_does_not_supersede_it() {
    let f = Fake::new();
    let mut s = open(&f, unplanned(), TAILS);
    let a = seq(10, 1);
    let mine = [0u32, 1, 2];
    f.take(&mine);
    let mut path = [0u32; 2];
    assert!(s.keep(&Query::of(&a), 6, std::ptr::null_mut(), &mine[..2], &mut path[..1]).held);
    let r = Resume::of(&mut s, Query::of(&a));
    r.end(&mut s, &f);
    let mut b = seq(12, 1);
    b[4] = 99;
    assert!(s.keep(&Query::of(&b), 8, std::ptr::null_mut(), &mine[..2], &mut path[..2]).held);
    s.limit(Limits { pages: 16, snaps: 1 });
    assert_eq!(s.find_prompt(&Query::of(&a)).unwrap().at, 6);
    f.leave(&mine);
}

/// Upstream `prompt_radix_tail_test.zig:339`.
#[test]
fn a_later_tail_supersedes_one_only_under_its_ns_and_its_lookahead_words() {
    let f = Fake::new();
    let rules = Rules { page: 4, lookahead: 1, min_gap: 1, min_prompt: 0, ..Rules::default() };
    let mut s = open_with(&f, rules, &TAILS, true);
    s.limit(Limits { pages: 16, snaps: 4 });
    let mine = [0u32, 1];
    f.take(&mine);
    let mut path = vec![0u32; 1];
    let a = seq(10, 1);
    let qn1 = Query { namespace: 1, ..Query::of(&a) };
    assert!(s.keep(&qn1, 2, std::ptr::null_mut(), &mine[1..2], &mut path[..0]).held);
    assert!(s.keep(&Query::of(&a), 6, std::ptr::null_mut(), &mine, &mut path).held);
    for q in [qn1, Query::of(&a)] {
        let r = Resume::of(&mut s, q);
        r.end(&mut s, &f);
    }
    let b = seq(12, 1);
    let qn2 = Query { namespace: 2, ..Query::of(&b) };
    assert!(s.keep(&qn2, 3, std::ptr::null_mut(), &mine[1..2], &mut path[..0]).held);
    let mut c = seq(12, 1);
    c[6] = 99;
    assert!(s.keep(&Query::of(&c), 7, std::ptr::null_mut(), &mine, &mut path).held);
    s.limit(Limits { pages: 16, snaps: 2 });
    assert_eq!(s.find_prompt(&qn1).unwrap().at, 2);
    assert_eq!(s.find_prompt(&Query::of(&a)).unwrap().at, 6);
    f.leave(&mine);
}

/// Upstream `prompt_radix_tail_test.zig:365`.
#[test]
fn tails_need_copy_rows_and_a_pool_that_holds_pages_for_the_store() {
    let f = Fake::new();
    let hooks = |hooks: Option<Box<dyn crate::prompt_radix_parts::PartHooks>>, can_hold: bool| {
        RadixTree::groups(
            Box::new(FakeFamily(f.clone())),
            hooks,
            4,
            0,
            &Groups { legacy: true, tails: true, ..EMPTY_GROUPS },
            unplanned(),
            can_hold,
        )
        .err()
    };
    assert_eq!(hooks(None, true), Some(crate::prompt_radix_tree::GroupsError::TailsNeedHooks));
    assert_eq!(
        hooks(Some(Box::new(FakeHooks(f.clone()))), false),
        Some(crate::prompt_radix_tree::GroupsError::TailsNeedHold)
    );
}

/// Upstream `prompt_radix_tail_test.zig:373`.
#[test]
fn a_window_group_with_other_rows_a_page_copies_its_own_partial_rows_at_a_tail_and_at_a_page_edge() {
    let f = Fake::new();
    let window = [PartSpec { kind: Kind::Window, make: Make::Retained, rows: 3 }];
    let mut s = open(
        &f,
        unplanned(),
        Groups { parts: &window, legacy: true, tails: true, ..EMPTY_GROUPS },
    );
    let prompt = seq(12, 1);
    let mine = [0u32, 1, 2];
    let win = [10u32, 11, 12];
    f.take(&mine);
    f.take(&win);
    let mut path = [0u32; 2];
    let retained = [Retained { base: 0, ids: &win }];
    assert!(s.keep_parts(&Query::of(&prompt), 7, std::ptr::null_mut(), &mine[..2], &retained, &mut path[..1]).held);
    assert!(s.keep_parts(&Query::of(&prompt), 8, std::ptr::null_mut(), &mine[..2], &retained, &mut path[..2]).held);
    f.leave(&mine);
    f.leave(&win);
    let r = Resume::of(&mut s, Query::of(&prompt[..8]));
    assert_eq!(r.plan.from, 7);
    assert_eq!(r.plan.copies.len(), 2);
    assert_eq!((r.plan.copies[0].group, r.plan.copies[0].index, r.plan.copies[0].rows), (0, 2, 1));
    assert_eq!((r.plan.copies[1].group, r.plan.copies[1].index, r.plan.copies[1].rows), (1, 1, 3));
    r.end(&mut s, &f);
    let e = Resume::of(&mut s, Query::of(&prompt));
    assert_eq!(e.plan.from, 8);
    assert_eq!(e.plan.copies.len(), 1);
    assert_eq!(e.plan.copies[0].rows, 2);
    e.end(&mut s, &f);
}

/// Upstream `prompt_radix_tail_test.zig:406` (the failing-allocator index sweep
/// over the key/images/ids/entry is skipped: safe Rust has no allocator
/// failure injection; the hold/copy failure loops are mirrored).
#[test]
fn a_tail_that_fails_to_hold_or_to_copy_takes_nothing_and_leaves_no_state() {
    let f = Fake::new();
    let mut s = open_with(&f, unplanned(), &TAILS, true);
    s.limit(Limits { pages: 16, snaps: 4 });
    let prompt = seq(10, 1);
    let mine = [0u32, 1];
    f.take(&mine);
    let mut path = vec![0u32; 1];
    for fail_hold in [true, false] {
        f.set_fail_hold(fail_hold);
        f.set_fail_rows(!fail_hold);
        assert!(!s.keep(&Query::of(&prompt), 6, std::ptr::null_mut(), &mine, &mut path).held);
        assert_eq!(snaps(&s), 0);
        assert_eq!(mine.len() + held_pages(&s), f.refs_total());
        assert!(f.held_at_fence());
    }
    f.set_fail_rows(false);
    f.set_fail_hold(false);
    assert!(s.keep(&Query::of(&prompt), 6, std::ptr::null_mut(), &mine, &mut path).held);
    f.leave(&mine);
}
