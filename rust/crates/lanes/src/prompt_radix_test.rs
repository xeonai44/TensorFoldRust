//! The paged store's keep walks over host memory, mirroring
//! `zig/src/core/prompt_radix_test.zig`: a keep holds the pages it matched,
//! takes no second copy of the same state, refuses past the limits, and a
//! failed copy keeps nothing.

use crate::prompt_cache::{Rules, Saved, Snapshots, StoreError};
use crate::prompt_radix_make::Decl;
use crate::prompt_radix_tree::RadixTree;
use std::cell::Cell;
use std::rc::Rc;
use tensorfold_core::prompt_radix::Query;
use crate::why::Reason;
use tensorfold_core::session_pool::{Family, Layout, Pool};
use tensorfold_core::session_store::{Limits, Policy, Store};

const FAMS: [Family<'static>; 0] = [];

/// A family as the tests see it: a state is the position it was kept at.
#[derive(Clone, Default)]
struct Fake {
    live: Rc<Cell<u32>>,
    fail_save: Rc<Cell<bool>>,
    fail_restore: Rc<Cell<bool>>,
    /// The position the last restored state was kept at.
    restored: Rc<Cell<Option<u32>>>,
}

struct State {
    at: u32,
}

impl Snapshots for Fake {
    fn bytes(&self, _at: u32) -> u64 {
        100
    }
    fn save(
        &mut self,
        _owner: *mut core::ffi::c_void,
        at: u32,
    ) -> Result<Saved, StoreError> {
        if self.fail_save.get() {
            return Err(StoreError::CopyFailed);
        }
        self.live.set(self.live.get() + 1);
        Ok(Box::new(State { at }))
    }
    fn restore(
        &mut self,
        _owner: *mut core::ffi::c_void,
        saved: &Saved,
    ) -> Result<(), StoreError> {
        if self.fail_restore.get() {
            return Err(StoreError::CopyFailed);
        }
        self.restored.set(saved.downcast_ref::<State>().map(|s| s.at));
        Ok(())
    }
    fn drop_saved(&mut self, _saved: Saved) {
        self.live.set(self.live.get() - 1);
    }
    fn saved_ptr(saved: &Saved) -> *mut core::ffi::c_void
    where
        Self: Sized,
    {
        saved.downcast_ref::<State>().unwrap() as *const State as *mut State
            as *mut core::ffi::c_void
    }
}

fn seq(n: usize, from: u32) -> Vec<u32> {
    (0..n as u32).map(|i| from + i).collect()
}

/// A store with its radix tree over a host pool of `pages` pages.
fn store(page: u32, pages: u64, rules: Rules) -> (Fake, Store<'static>) {
    store_with(page, pages, 1, rules)
}

/// The same, a logical page `per` ids wide.
fn store_with(page: u32, pages: u64, per: usize, rules: Rules) -> (Fake, Store<'static>) {
    let pool = Pool::init(Layout { families: &FAMS, page }, pages * u64::from(page), 1, 0).unwrap();
    let fake = Fake::default();
    let mut s = Store::new(pool, Policy::default());
    s.rules = rules;
    let tree = RadixTree::new(
        Box::new(fake.clone()),
        Decl::default(),
        page as usize,
        rules.lookahead as usize,
        per,
        true,
    );
    s = s.with_radix(Box::new(tree));
    (fake, s)
}

fn counts(s: &Store<'_>) -> (usize, usize) {
    let t = s.tree.as_ref().unwrap();
    (t.snaps(), t.held_pages())
}

#[test]
fn a_keep_at_a_page_edge_holds_its_pages_and_the_same_mark_takes_no_second_copy() {
    let (f, mut s) = store(4, 64, Rules { page: 4, min_prompt: 0, min_gap: 8, ..Rules::default() });
    s.limit(Limits { pages: 40, snaps: 8 });
    let prompt = seq(24, 0);
    let q = Query::of(&prompt);
    let mine: Vec<u32> = (0..5).map(|i| s.pool.book.take_at(i).unwrap()).collect();
    let mut path = vec![0u32; 5];
    let kept = s.keep(&q, 20, std::ptr::null_mut(), &mine, &mut path);
    assert!(kept.held);
    assert_eq!(kept.shared, 5);
    assert_eq!(path, mine);
    assert_eq!(f.live.get(), 1);
    assert_eq!(counts(&s), (1, 5));
    // the same state again: no second copy
    let mut path2 = vec![0u32; 5];
    let again = s.keep(&q, 20, std::ptr::null_mut(), &mine, &mut path2);
    assert!(again.held);
    assert_eq!(f.live.get(), 1);
    assert_eq!(path2, mine);
    // the holds are the tree's: one reference each
    for id in &mine {
        assert_eq!(s.pool.book.holders(*id), 2);
    }
    s.deinit();
    assert_eq!(f.live.get(), 0);
    for id in &mine {
        assert_eq!(s.pool.book.holders(*id), 1); // the stream's alone
    }
}

#[test]
fn planned_a_keep_off_the_grid_is_refused_one_on_it_kept() {
    let (_f, mut s) = store(
        4,
        64,
        Rules { page: 4, min_prompt: 0, min_gap: 8, planned: true, grid: 8, ..Rules::default() },
    );
    s.limit(Limits { pages: 40, snaps: 8 });
    let prompt = seq(24, 0);
    let q = Query::of(&prompt);
    let own: Vec<u32> = (0..4).map(|i| s.pool.book.take_at(i).unwrap()).collect();
    let mut path = vec![0u32; 4];
    assert!(!s.keep(&q, 12, std::ptr::null_mut(), &own[..3], &mut path[..3]).held);
    assert_eq!(counts(&s).0, 0);
    assert!(s.keep(&q, 16, std::ptr::null_mut(), &own, &mut path).held);
    assert_eq!(counts(&s).0, 1);
}

#[test]
fn a_keep_past_the_limits_is_refused() {
    let (_f, mut s) = store(4, 64, Rules { page: 4, min_prompt: 0, min_gap: 8, ..Rules::default() });
    s.limit(Limits { pages: 2, snaps: 2 });
    let prompt = seq(24, 0);
    let q = Query::of(&prompt);
    let mine: Vec<u32> = (0..5).map(|i| s.pool.book.take_at(i).unwrap()).collect();
    let mut path = vec![0u32; 5];
    let kept = s.keep(&q, 20, std::ptr::null_mut(), &mine, &mut path);
    assert!(!kept.held);
    assert_eq!(counts(&s).0, 0);
}

#[test]
fn a_failed_save_keeps_no_state() {
    let (f, mut s) = store(4, 64, Rules { page: 4, min_prompt: 0, min_gap: 8, ..Rules::default() });
    s.limit(Limits { pages: 40, snaps: 2 });
    f.fail_save.set(true);
    let prompt = seq(24, 0);
    let q = Query::of(&prompt);
    let mine: Vec<u32> = (0..5).map(|i| s.pool.book.take_at(i).unwrap()).collect();
    let mut path = vec![0u32; 5];
    assert!(!s.keep(&q, 20, std::ptr::null_mut(), &mine, &mut path).held);
    assert_eq!(counts(&s).0, 0);
    assert_eq!(f.live.get(), 0);
    f.fail_save.set(false);
    assert!(s.keep(&q, 20, std::ptr::null_mut(), &mine, &mut path).held);
    assert_eq!(counts(&s).0, 1);
    s.deinit();
    assert_eq!(f.live.get(), 0);
}

#[test]
fn a_keep_with_snapshot_room_full_evicts_the_worst_state() {
    let (f, mut s) = store(4, 64, Rules { page: 4, min_prompt: 0, min_gap: 8, ..Rules::default() });
    s.limit(Limits { pages: 40, snaps: 1 });
    let first = seq(24, 0);
    let q1 = Query::of(&first);
    let mine1: Vec<u32> = (0..5).map(|i| s.pool.book.take_at(i).unwrap()).collect();
    let mut path1 = vec![0u32; 5];
    assert!(s.keep(&q1, 20, std::ptr::null_mut(), &mine1, &mut path1).held);
    assert_eq!(f.live.get(), 1);
    let second = seq(24, 100);
    let q2 = Query::of(&second);
    let mine2: Vec<u32> = (5..10).map(|i| s.pool.book.take_at(i).unwrap()).collect();
    let mut path2 = vec![0u32; 5];
    assert!(s.keep(&q2, 20, std::ptr::null_mut(), &mine2, &mut path2).held);
    // the first state went for the second
    assert_eq!(f.live.get(), 1);
    assert_eq!(counts(&s).0, 1);
}

#[test]
fn a_keep_with_a_short_page_list_or_path_is_refused() {
    let (_f, mut s) = store(4, 64, Rules { page: 4, min_prompt: 0, min_gap: 8, ..Rules::default() });
    s.limit(Limits { pages: 40, snaps: 8 });
    let prompt = seq(24, 0);
    let q = Query::of(&prompt);
    let mine: Vec<u32> = (0..5).map(|i| s.pool.book.take_at(i).unwrap()).collect();
    let mut path = vec![0u32; 5];
    // four pages for five needed
    assert!(!s.keep(&q, 20, std::ptr::null_mut(), &mine[..4], &mut path).held);
    // a path of four for five whole ids
    assert!(!s.keep(&q, 20, std::ptr::null_mut(), &mine, &mut path[..4]).held);
    assert_eq!(counts(&s).0, 0);
}

#[test]
fn a_lookup_is_diagnosed_from_the_shared_prefix_and_the_removal_history() {
    let (_f, mut s) = store(4, 64, Rules { page: 4, min_prompt: 0, min_gap: 8, ..Rules::default() });
    let prompt = seq(24, 0);
    // nothing can be kept: no lookup, the default reason
    assert_eq!(s.diagnose(&Query::of(&prompt), 0).reason, Reason::Bypass);
    s.limit(Limits { pages: 40, snaps: 1 });
    let q = Query::of(&prompt);
    let mine: Vec<u32> = (0..5).map(|i| s.pool.book.take_at(i).unwrap()).collect();
    let mut path = vec![0u32; 5];
    assert!(s.keep(&q, 20, std::ptr::null_mut(), &mine, &mut path).held);
    // a longer prompt shares the kept rows, then some of the entry's last
    let longer = seq(30, 0);
    let d = s.diagnose(&Query::of(&longer), 0);
    assert_eq!((d.reason, d.shared), (Reason::BetweenMarks, 24));
    // another conversation takes the one snapshot: the removal names the miss
    let other = seq(24, 100);
    let other_mine: Vec<u32> = (5..10).map(|i| s.pool.book.take_at(i).unwrap()).collect();
    let mut other_path = vec![0u32; 5];
    assert!(s.keep(&Query::of(&other), 20, std::ptr::null_mut(), &other_mine, &mut other_path).held);
    let d = s.diagnose(&Query::of(&longer), 0);
    assert_eq!((d.reason, d.shared), (Reason::Evicted, 20));
}

#[test]
fn a_stored_prompt_is_found_only_with_a_token_past_its_state() {
    let (_f, mut s) = store(4, 64, Rules { page: 4, min_prompt: 0, min_gap: 8, ..Rules::default() });
    s.limit(Limits { pages: 40, snaps: 8 });
    let prompt = seq(24, 0);
    let mine: Vec<u32> = (0..5).map(|i| s.pool.book.take_at(i).unwrap()).collect();
    let mut path = vec![0u32; 5];
    assert!(s.keep(&Query::of(&prompt), 20, std::ptr::null_mut(), &mine, &mut path).held);
    // its lookahead, the one token to prefill
    assert_eq!(s.find_prompt(&Query::of(&seq(21, 0))).unwrap().at, 20);
    // no token past the state: nothing to resume
    assert!(s.find_prompt(&Query::of(&seq(20, 0))).is_none());
    // a prompt parting below it matches no state
    let mut edited = seq(21, 0);
    edited[9] = 999;
    assert!(s.find_prompt(&Query::of(&edited)).is_none());
}

#[test]
fn marks_are_the_history_stable_prefix_blocks_and_last_page() {
    let (_f, s) = store(4, 64, Rules { page: 4, min_gap: 8, min_prompt: 0, tail: true, ..Rules::default() });
    let prompt = seq(48, 0);
    let mut prev = seq(30, 0);
    prev[28] = 77;
    // history 41 floors to 40, the prefix shared with the last prompt ends at 28, a block at 12, the last page at 44
    assert_eq!(s.marks(&Query::of(&prompt), 0, 41, &[12], &prev), [12, 28, 40]);
    assert_eq!(s.marks(&Query::of(&prompt), 28, 41, &[12], &prev), [40]);
    assert_eq!(s.marks(&Query::of(&prompt), 0, 0, &[], &[]), [44]); // no history: the last page
    assert_eq!(s.marks(&Query::of(&prompt), 0, 41, &[36], &[]), [40]); // a block next to the history
}

#[test]
fn a_begin_resumes_a_kept_state_and_hands_out_its_pages() {
    let (_f, mut s) = store(4, 64, Rules { page: 4, min_prompt: 0, min_gap: 8, ..Rules::default() });
    s.limit(Limits { pages: 40, snaps: 8 });
    let prompt = seq(24, 0);
    let mine: Vec<u32> = (0..5).map(|i| s.pool.book.take_at(i).unwrap()).collect();
    let mut path = vec![0u32; 5];
    assert!(s.keep(&Query::of(&prompt), 20, std::ptr::null_mut(), &mine, &mut path).held);
    // a longer prompt resumes the state and adopts its pages
    let longer = seq(32, 0);
    let mut adopt = Vec::new();
    let plan = s.begin(&Query::of(&longer), 28, &[], std::ptr::null_mut(), &mut adopt).unwrap();
    assert_eq!(plan.from, 20);
    assert_eq!(adopt, mine);
    assert_eq!(plan.marks, [28]);
    // a cold prompt resumes nothing
    let mut adopt = Vec::new();
    let plan = s.begin(&Query::of(&seq(32, 500)), 28, &[], std::ptr::null_mut(), &mut adopt).unwrap();
    assert_eq!(plan.from, 0);
    assert!(adopt.is_empty());
    // the store's counters name the hit and the miss
    assert_eq!(counts(&s).0, 1);
}

#[test]
fn a_failed_restore_drops_the_state_and_prefills_from_the_start() {
    let (f, mut s) = store(4, 64, Rules { page: 4, min_prompt: 0, min_gap: 8, ..Rules::default() });
    s.limit(Limits { pages: 40, snaps: 8 });
    let prompt = seq(24, 0);
    let mine: Vec<u32> = (0..5).map(|i| s.pool.book.take_at(i).unwrap()).collect();
    let mut path = vec![0u32; 5];
    assert!(s.keep(&Query::of(&prompt), 20, std::ptr::null_mut(), &mine, &mut path).held);
    f.fail_restore.set(true);
    let mut adopt = Vec::new();
    let plan = s.begin(&Query::of(&seq(30, 0)), 24, &[], std::ptr::null_mut(), &mut adopt).unwrap();
    assert_eq!(plan.from, 0);
    assert_eq!(counts(&s).0, 0); // the entry went
    assert_eq!(f.live.get(), 0);
}

#[test]
fn a_page_only_store_resumes_at_its_deepest_matched_page_edge() {
    let (_f, mut s) = store(4, 64, Rules { page: 4, min_prompt: 0, min_gap: 8, ..Rules::default() });
    s.page_only = true;
    s.limit(Limits { pages: 40, snaps: 8 });
    let prompt = seq(24, 0);
    let mine: Vec<u32> = (0..5).map(|i| s.pool.book.take_at(i).unwrap()).collect();
    let mut path = vec![0u32; 5];
    // a page-only store keeps no entry, only the path
    let kept = s.keep(&Query::of(&prompt), 20, std::ptr::null_mut(), &mine, &mut path);
    assert!(kept.held);
    assert_eq!(counts(&s).0, 0);
    let mut adopt = Vec::new();
    let plan = s.begin(&Query::of(&seq(32, 0)), 28, &[], std::ptr::null_mut(), &mut adopt).unwrap();
    assert_eq!(plan.from, 20);
    assert_eq!(adopt, mine);
}

#[test]
fn forgetting_a_kept_state_evicts_it_as_expired() {
    let (f, mut s) = store(4, 64, Rules { page: 4, min_prompt: 0, min_gap: 8, ..Rules::default() });
    s.limit(Limits { pages: 40, snaps: 8 });
    let prompt = seq(24, 0);
    let mine: Vec<u32> = (0..5).map(|i| s.pool.book.take_at(i).unwrap()).collect();
    let mut path = vec![0u32; 5];
    assert!(s.keep(&Query::of(&prompt), 20, std::ptr::null_mut(), &mine, &mut path).held);
    assert_eq!(f.live.get(), 1);
    // a state found at another position is not the one
    s.forget_prompt(&Query::of(&prompt), 16);
    assert_eq!(f.live.get(), 1);
    s.forget_prompt(&Query::of(&prompt), 20);
    assert_eq!(f.live.get(), 0);
    assert_eq!(counts(&s).0, 0);
}

#[test]
fn reclaiming_evicts_idle_leaves_until_pages_are_free() {
    let (f, mut s) = store(4, 64, Rules { page: 4, min_prompt: 0, min_gap: 8, ..Rules::default() });
    s.limit(Limits { pages: 40, snaps: 8 });
    let prompt = seq(24, 0);
    let mine: Vec<u32> = (0..5).map(|i| s.pool.book.take_at(i).unwrap()).collect();
    let mut path = vec![0u32; 5];
    assert!(s.keep(&Query::of(&prompt), 20, std::ptr::null_mut(), &mine, &mut path).held);
    // the stream lets go: the tree's holds are all
    s.pool.book.drop(&mine).unwrap();
    let available = s.pool.book.available() as usize;
    assert_eq!(available, 59);
    assert!(s.reclaim(available + 1));
    assert_eq!(s.pool.book.available() as usize, 64);
    assert_eq!(f.live.get(), 0);
    // nothing left to give
    assert!(!s.reclaim(65));
}

#[test]
fn a_flush_keeps_the_newest_states_and_a_clear_drops_all() {
    let (_f, mut s) = store(4, 64, Rules { page: 4, min_prompt: 0, min_gap: 8, ..Rules::default() });
    s.limit(Limits { pages: 40, snaps: 8 });
    for k in 0..3u32 {
        let prompt = seq(24, 100 * k);
        let mine: Vec<u32> = (0..5).map(|i| s.pool.book.take_at(k * 5 + i).unwrap()).collect();
        let mut path = vec![0u32; 5];
        assert!(s.keep(&Query::of(&prompt), 20, std::ptr::null_mut(), &mine, &mut path).held);
    }
    assert_eq!(counts(&s).0, 3);
    // one state kept: the newest, the two older ones dropped
    let cleared = s.flush(1).unwrap();
    assert_eq!(cleared.states, 2);
    assert_eq!(counts(&s).0, 1);
    assert!(s.find_prompt(&Query::of(&seq(24, 200))).is_some());
    assert!(s.find_prompt(&Query::of(&seq(24, 0))).is_none());
    // every state and page dropped
    let cleared = s.clear();
    assert_eq!(cleared.states, 1);
    assert_eq!(counts(&(s)), (0, 0));
}

#[test]
fn a_page_only_store_refuses_a_flush_that_retains_states() {
    let (_f, mut s) = store(4, 64, Rules { page: 4, min_prompt: 0, min_gap: 8, ..Rules::default() });
    s.page_only = true;
    assert!(!s.can_flush(1));
    assert!(s.can_flush(0));
    assert!(s.flush(1).is_err());
    assert!(s.flush(0).is_ok());
}

#[test]
fn the_store_counts_its_hits_misses_and_kept_states() {
    let (_f, mut s) = store(4, 64, Rules { page: 4, min_prompt: 0, min_gap: 8, ..Rules::default() });
    s.limit(Limits { pages: 40, snaps: 8 });
    let prompt = seq(24, 0);
    let mine: Vec<u32> = (0..5).map(|i| s.pool.book.take_at(i).unwrap()).collect();
    let mut path = vec![0u32; 5];
    assert!(s.keep(&Query::of(&prompt), 20, std::ptr::null_mut(), &mine, &mut path).held);
    let mut adopt = Vec::new();
    let _ = s.begin(&Query::of(&seq(32, 0)), 28, &[], std::ptr::null_mut(), &mut adopt).unwrap();
    let _ = s.begin(&Query::of(&seq(32, 500)), 28, &[], std::ptr::null_mut(), &mut adopt).unwrap();
    let c = s.tree.as_ref().unwrap().counts();
    assert_eq!((c.hits, c.misses, c.kept), (1, 1, 1));
    // a report reads them without changing anything; the test build stays quiet
    s.report(32, 20, 1);
    assert_eq!(s.tree.as_ref().unwrap().counts(), c);
}

#[test]
fn disk_room_evicts_a_snapshot_or_refuses() {
    let (_f, mut s) = store(4, 64, Rules { page: 4, min_prompt: 0, min_gap: 8, ..Rules::default() });
    s.limit(Limits { pages: 40, snaps: 1 });
    let prompt = seq(24, 0);
    let mine: Vec<u32> = (0..5).map(|i| s.pool.book.take_at(i).unwrap()).collect();
    let mut path = vec![0u32; 5];
    assert!(s.keep(&Query::of(&prompt), 20, std::ptr::null_mut(), &mine, &mut path).held);
    // one state over the limit of one: it goes for the next
    assert!(s.disk_room(&Query::of(&seq(24, 100))));
    assert_eq!(counts(&s).0, 0);
    // no room to make at all: the limit is zero and the tree is empty
    s.limit(Limits { pages: 40, snaps: 0 });
    assert!(!s.disk_room(&Query::of(&prompt)));
    // a page-only store keeps no entries, so it needs no slot
    s.page_only = true;
    assert!(s.disk_room(&Query::of(&prompt)));
}

#[test]
fn two_prefix_groups_a_keep_holds_each_logical_pages_two_ids_and_a_resume_adopts_them_page_major() {
    let (f, mut s) = store_with(4, 64, 2, Rules { page: 4, lookahead: 0, min_gap: 1, min_prompt: 0, ..Rules::default() });
    s.limit(Limits { pages: 16, snaps: 4 });
    let prompt = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    // page 0: ids 0 (group 0) and 1 (group 1); page 1: 2 and 3
    let mine: Vec<u32> = (0..4).map(|i| s.pool.book.take_at(i).unwrap()).collect();
    let mut path = vec![0u32; 4];
    let kept = s.keep(&Query::of(&prompt), 8, std::ptr::null_mut(), &mine, &mut path);
    assert!(kept.held);
    assert_eq!(kept.shared, 4); // ids, not logical pages
    assert_eq!(path, mine);
    assert_eq!(s.tree.as_ref().unwrap().held_pages(), 4);
    for id in &mine {
        assert_eq!(s.pool.book.holders(*id), 2); // the stream and the store
    }
    for id in &mine {
        s.pool.book.drop(&[*id]).unwrap(); // the stream ends
    }
    let mut adopt = Vec::new();
    let plan = s.begin(&Query::of(&prompt), 10, &[], std::ptr::null_mut(), &mut adopt).unwrap();
    assert_eq!(plan.from, 8);
    assert_eq!(f.restored.get(), Some(8));
    assert_eq!(adopt, mine);
}

#[test]
fn two_prefix_groups_a_longer_prompt_shares_the_first_pages_ids_and_adds_its_own() {
    let (_f, mut s) = store_with(4, 64, 2, Rules { page: 4, lookahead: 0, min_gap: 1, min_prompt: 0, ..Rules::default() });
    s.limit(Limits { pages: 16, snaps: 4 });
    let a = [1u32, 2, 3, 4, 5, 6, 7, 8, 0];
    let b = [1u32, 2, 3, 4, 9, 9, 9, 9, 0];
    let mine_a: Vec<u32> = (0..4).map(|i| s.pool.book.take_at(i).unwrap()).collect();
    let mine_b: Vec<u32> = (4..8).map(|i| s.pool.book.take_at(i).unwrap()).collect();
    let mut path = vec![0u32; 4];
    assert!(s.keep(&Query::of(&a), 8, std::ptr::null_mut(), &mine_a, &mut path).held);
    let kept = s.keep(&Query::of(&b), 8, std::ptr::null_mut(), &mine_b, &mut path);
    assert!(kept.held);
    // the shared first page is a's ids; b's second is its own
    assert_eq!(path, [0, 1, 6, 7]);
    assert_eq!(s.tree.as_ref().unwrap().held_pages(), 6);
}

#[test]
fn two_prefix_groups_the_page_limit_counts_ids() {
    let (_f, mut s) = store_with(4, 64, 2, Rules { page: 4, lookahead: 0, min_gap: 1, min_prompt: 0, ..Rules::default() });
    s.limit(Limits { pages: 4, snaps: 4 }); // two logical pages of two groups
    let long = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0];
    let mine: Vec<u32> = (0..6).map(|i| s.pool.book.take_at(i).unwrap()).collect();
    let mut path = vec![0u32; 6];
    assert!(!s.keep(&Query::of(&long), 12, std::ptr::null_mut(), &mine, &mut path).held); // 6 ids pass the limit of 4
    assert_eq!(s.tree.as_ref().unwrap().held_pages(), 0);
    assert!(s.keep(&Query::of(&long), 8, std::ptr::null_mut(), &mine[..4], &mut path[..4]).held); // 4 ids fit
}

#[test]
fn a_store_with_no_checkpoint_keeps_pages_with_no_snapshot_slot_and_resumes_at_any_matched_page_edge() {
    let (f, mut s) = store(4, 64, Rules { page: 4, lookahead: 0, min_gap: 1, min_prompt: 0, ..Rules::default() });
    s.page_only = true;
    s.limit(Limits { pages: 16, snaps: 0 }); // no checkpoint: no snapshot slots needed
    assert!(s.on());
    let kept_prompt = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13];
    let mine: Vec<u32> = (0..3).map(|i| s.pool.book.take_at(i).unwrap()).collect();
    let mut path = vec![0u32; 3];
    assert!(s.keep(&Query::of(&kept_prompt), 12, std::ptr::null_mut(), &mine, &mut path).held);
    assert_eq!(s.tree.as_ref().unwrap().snaps(), 0);
    for id in &mine {
        s.pool.book.drop(&[*id]).unwrap();
    }
    // a prompt that diverges inside the kept node's third page resumes after its second, adopting two pages
    let other = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 99, 99, 99, 99, 99];
    let mut adopt = Vec::new();
    let plan = s.begin(&Query::of(&other), 14, &[], std::ptr::null_mut(), &mut adopt).unwrap();
    assert_eq!(plan.from, 8);
    assert_eq!(adopt, [0, 1]);
    assert_eq!(f.restored.get(), None); // nothing to restore
    adopt.clear();
    // a prompt that ends inside it resumes at the last whole page that leaves a token to prefill
    let short = [1u32, 2, 3, 4, 5, 6, 7];
    let plan = s.begin(&Query::of(&short), 7, &[], std::ptr::null_mut(), &mut adopt).unwrap();
    assert_eq!(plan.from, 4);
    assert_eq!(adopt, [0]);
}

#[test]
fn a_store_with_no_checkpoint_frees_an_idle_leaf_to_keep_another_prompts_pages() {
    let (_f, mut s) = store(4, 8, Rules { page: 4, lookahead: 0, min_gap: 1, min_prompt: 0, ..Rules::default() });
    s.page_only = true;
    s.limit(Limits { pages: 3, snaps: 0 });
    let a = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0];
    let mine: Vec<u32> = (0..3).map(|i| s.pool.book.take_at(i).unwrap()).collect();
    let mut path = vec![0u32; 3];
    assert!(s.keep(&Query::of(&a), 12, std::ptr::null_mut(), &mine, &mut path).held);
    for id in &mine {
        s.pool.book.drop(&[*id]).unwrap();
    }
    let b = [7u32, 7, 7, 7, 7, 7, 7, 7, 0];
    let theirs: Vec<u32> = (3..5).map(|i| s.pool.book.take_at(i).unwrap()).collect();
    let mut path = vec![0u32; 2];
    // room: the idle leaf of `a` went
    assert!(s.keep(&Query::of(&b), 8, std::ptr::null_mut(), &theirs, &mut path).held);
    assert!(s.tree.as_ref().unwrap().held_pages() <= 3);
}

#[test]
fn the_stores_tree_can_drive_a_familys_kv_pool() {
    use std::cell::RefCell;
    use std::rc::Rc;
    use tensorfold_core::kv_pool::{Lease, Pool as KvPool};
    use tensorfold_core::prompt_radix::SharedPool;
    let kv = Rc::new(RefCell::new(KvPool::init(16, 4)));
    let (fake, mut s) = store(4, 64, Rules { page: 4, min_prompt: 0, min_gap: 8, ..Rules::default() });
    s = s.with_radix_pages(Box::new(SharedPool::new(kv.clone())));
    s.limit(Limits { pages: 40, snaps: 8 });
    // the family's stream takes two pages from its pool
    let mut l = Lease::default();
    kv.borrow_mut().promise(&mut l, 2).unwrap();
    kv.borrow_mut().cover(&mut l, 2, None).unwrap();
    let mine = l.ids.clone();
    let mut path = vec![0u32; 2];
    let kept = s.keep(&Query::of(&seq(12, 0)), 8, std::ptr::null_mut(), &mine, &mut path);
    assert!(kept.held);
    assert_eq!(path, mine);
    // the tree's holds are on the KV pool, not the session book
    for id in &mine {
        assert_eq!(kv.borrow().holders(*id), 2);
    }
    assert!(s.pool.book.refs.iter().all(|r| *r == 0));
    s.deinit();
    assert_eq!(fake.live.get(), 0);
    for id in &mine {
        assert_eq!(kv.borrow().holders(*id), 1); // the stream's alone
    }
}

#[test]
fn the_store_serves_the_family_prompts_contract_end_to_end() {
    use std::cell::RefCell;
    use std::rc::Rc;
    use tensorfold_core::kv_pool::{Lease, Pool as KvPool};
    use tensorfold_core::kv_prompts::{plan, Prompts, StorePrompts};
    use tensorfold_core::prompt_radix::SharedPool;

    let kv = Rc::new(RefCell::new(KvPool::init(8, 4)));
    let (fake, mut s) = store(4, 64, Rules { page: 4, min_prompt: 0, min_gap: 8, ..Rules::default() });
    s = s.with_radix_pages(Box::new(SharedPool::new(kv.clone())));
    s.limit(Limits { pages: 8, snaps: 4 });
    let mut prompts = StorePrompts(s);

    let prompt = seq(10, 0);
    let mut l = Lease::default();
    kv.borrow_mut().promise(&mut l, 2).unwrap();
    kv.borrow_mut().cover(&mut l, 2, None).unwrap();
    let mine = l.ids.clone();
    let mut path = vec![0u32; 2];
    // the family keeps its stream's pages at the mark
    assert_eq!(prompts.keep(&Query::of(&prompt), 8, std::ptr::null_mut(), &mine, &mut path), 2);
    assert_eq!(path, mine);

    // the next pass resumes the kept state and adopts its pages
    let mut adopt = Vec::new();
    let got = plan(&mut prompts, &Query::of(&prompt), 10, &[], std::ptr::null_mut(), &mut adopt).unwrap();
    assert_eq!(got.from, 8);
    assert_eq!(adopt, mine);
    assert_eq!(fake.restored.get(), Some(8));
}
