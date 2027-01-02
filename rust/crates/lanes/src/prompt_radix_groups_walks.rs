//! The paged store over two prefix groups (C3, #2444): host walks mirrored
//! from `zig/src/core/prompt_radix_groups_test.zig` (213 lines, 7 walks).
//!
//! Labelled adaptations: owned `Vec`/`Box` replace the Zig allocators and
//! arenas; the `Store` is `tensorfold_core::session_store::Store` driven by
//! the ported `RadixTree`; the family's snapshot is an owned `Box<dyn Any>`
//! holding the kept position rather than a pointer into a test array; the
//! store's `tree` counters are read through the `Radix` contract.

use crate::prompt_cache::{Rules, Saved, Snapshots, StoreError};
use crate::prompt_radix_parts::Groups;
use crate::prompt_radix_tree::{GroupsError, RadixTree};
use std::cell::RefCell;
use std::rc::Rc;
use tensorfold_core::prompt_radix::{Pages, Query};
use tensorfold_core::session_pool::{Family, Layout, Pool};
use tensorfold_core::session_store::{Limits, Policy, Store};

const FAMS: [Family<'static>; 0] = [];

struct State {
    at: u32,
}

#[derive(Default)]
struct Inner {
    refs: [u32; 32],
    states: [u32; 8],
    nstates: usize,
    restored: Option<u32>,
}

/// Pages whose holders are counted, and states that are the position they
/// were kept at; a page is 4 tokens (upstream `Fake`).
#[derive(Clone, Default)]
struct Fake(Rc<RefCell<Inner>>);

impl Fake {
    fn new() -> Fake {
        Fake::default()
    }
    fn refs(&self, id: u32) -> u32 {
        self.0.borrow().refs[id as usize]
    }
    fn restore(&self, id: u32) {
        self.0.borrow_mut().refs[id as usize] -= 1;
    }
    fn restored(&self) -> Option<u32> {
        self.0.borrow().restored
    }
    /// A stream's own ids: taken pages, one holder each.
    fn take(&self, ids: &[u32]) {
        let mut s = self.0.borrow_mut();
        for &id in ids {
            s.refs[id as usize] = 1;
        }
    }
}

struct FakeFamily(Fake);

impl Snapshots for FakeFamily {
    fn bytes(&self, _at: u32) -> u64 {
        1
    }
    fn save(&mut self, _owner: *mut core::ffi::c_void, at: u32) -> Result<Saved, StoreError> {
        let mut s = self.0.0.borrow_mut();
        let i = s.nstates;
        s.states[i] = at;
        s.nstates += 1;
        Ok(Box::new(State { at }))
    }
    fn restore(&mut self, _owner: *mut core::ffi::c_void, saved: &Saved) -> Result<(), StoreError> {
        let at = saved.downcast_ref::<State>().map(|st| st.at);
        self.0.0.borrow_mut().restored = at;
        Ok(())
    }
    fn drop_saved(&mut self, _saved: Saved) {}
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
        1
    }
    fn retain(&mut self, id: u32) {
        self.0.0.borrow_mut().refs[id as usize] += 1;
    }
    fn release(&mut self, id: u32) {
        self.0.0.borrow_mut().refs[id as usize] -= 1;
    }
    fn holders(&self, id: u32) -> u32 {
        self.0.refs(id)
    }
    fn available(&self) -> usize {
        self.0.0.borrow().refs.iter().filter(|r| **r == 0).count()
    }
    fn hold(&mut self, _out: &mut [u32]) -> bool {
        false
    }
}

fn pool(rules: Rules) -> Pool<'static> {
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

fn rules() -> Rules {
    Rules {
        page: 4,
        lookahead: 0,
        min_gap: 1,
        min_prompt: 0,
        ..Rules::default()
    }
}

/// Opens a store over `groups` with `snaps` snapshot slots and `limit_ids`
/// page ids, as upstream's `open`/`openPages`.
fn open(f: &Fake, limit_ids: usize, snaps: usize, groups: &Groups<'static>) -> Store<'static> {
    let r = rules();
    let tree = RadixTree::groups(
        Box::new(FakeFamily(f.clone())),
        None,
        r.page as usize,
        r.lookahead as usize,
        groups,
        r,
        true,
    )
    .unwrap();
    let mut s = Store::new(pool(r), Policy::default())
        .with_radix(Box::new(tree))
        .with_radix_pages(Box::new(FakePages(f.clone())));
    s.rules = r;
    s.tails = groups.tails;
    s.page_only = groups.none();
    s.limit(Limits {
        pages: limit_ids,
        snaps,
    });
    s
}

const TWO: Groups<'static> = Groups {
    prefix_rows: &[4, 4],
    parts: &[],
    legacy: true,
    tails: false,
};

const PAGE_ONLY: Groups<'static> = Groups {
    prefix_rows: &[],
    parts: &[],
    legacy: false,
    tails: false,
};

/// Upstream `prompt_radix_groups_test.zig:65`.
#[test]
fn two_prefix_groups_a_keep_holds_each_logical_pages_two_ids_and_a_resume_adopts_them_page_major() {
    let f = Fake::new();
    let mut s = open(&f, 16, 4, &TWO);
    let prompt = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    let mine = [0u32, 1, 2, 3]; // page 0: ids 0 (group 0) and 1 (group 1); page 1: 2 and 3
    f.take(&mine);
    let mut path = [0u32; 4];
    let kept = s.keep(
        &Query::of(&prompt),
        8,
        std::ptr::null_mut(),
        &mine,
        &mut path,
    );
    assert!(kept.held);
    assert_eq!(kept.shared, 4); // ids, not logical pages
    assert_eq!(&path, &mine);
    assert_eq!(s.tree.as_ref().unwrap().held_pages(), 4);
    for &id in &mine {
        assert_eq!(f.refs(id), 2); // the stream and the store
    }
    for &id in &mine {
        f.restore(id); // the stream ends
    }
    let mut adopt = Vec::new();
    let plan = s
        .begin(
            &Query::of(&prompt),
            10,
            &[],
            std::ptr::null_mut(),
            &mut adopt,
        )
        .unwrap();
    assert_eq!(plan.from, 8);
    assert_eq!(f.restored(), Some(8));
    assert_eq!(adopt, mine);
    for &id in &adopt {
        f.restore(id);
    }
    s.deinit();
}

/// Upstream `prompt_radix_groups_test.zig:91`.
#[test]
fn two_prefix_groups_a_longer_prompt_shares_the_first_pages_ids_and_adds_its_own_split_page_major()
{
    let f = Fake::new();
    let mut s = open(&f, 16, 4, &TWO);
    let a = [1u32, 2, 3, 4, 5, 6, 7, 8, 0];
    let b = [1u32, 2, 3, 4, 9, 9, 9, 9, 0];
    let mine_a = [0u32, 1, 2, 3];
    let mine_b = [4u32, 5, 6, 7];
    f.take(&mine_a);
    f.take(&mine_b);
    let mut path = [0u32; 4];
    assert!(
        s.keep(&Query::of(&a), 8, std::ptr::null_mut(), &mine_a, &mut path)
            .held
    );
    let kept = s.keep(&Query::of(&b), 8, std::ptr::null_mut(), &mine_b, &mut path);
    assert!(kept.held);
    // the shared first page is a's ids; b's second is its own
    assert_eq!(&path, &[0, 1, 6, 7]);
    assert_eq!(s.tree.as_ref().unwrap().held_pages(), 6);
    s.deinit();
}

/// Upstream `prompt_radix_groups_test.zig:110`.
#[test]
fn two_prefix_groups_the_page_limit_counts_ids_so_a_keep_needing_more_ids_than_it_holds_evicts_or_refuses()
 {
    let f = Fake::new();
    let mut s = open(&f, 4, 4, &TWO); // two logical pages of two groups
    let long = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0];
    let mine = [0u32, 1, 2, 3, 4, 5];
    f.take(&mine);
    let mut path = [0u32; 6];
    assert!(
        !s.keep(
            &Query::of(&long),
            12,
            std::ptr::null_mut(),
            &mine,
            &mut path
        )
        .held
    ); // 6 ids pass the limit of 4
    assert_eq!(s.tree.as_ref().unwrap().held_pages(), 0);
    assert!(
        s.keep(
            &Query::of(&long),
            8,
            std::ptr::null_mut(),
            &mine[..4],
            &mut path[..4]
        )
        .held
    ); // 4 ids fit
    s.deinit();
}

/// Upstream `prompt_radix_groups_test.zig:123`.
#[test]
fn prefix_groups_with_other_rows_a_page_than_the_stores_are_refused_when_it_opens() {
    let f = Fake::new();
    let r = rules();
    let odd = Groups {
        prefix_rows: &[4, 8],
        parts: &[],
        legacy: true,
        tails: false,
    };
    let err = RadixTree::groups(
        Box::new(FakeFamily(f.clone())),
        None,
        r.page as usize,
        r.lookahead as usize,
        &odd,
        r,
        true,
    )
    .err()
    .unwrap();
    assert_eq!(err, GroupsError::UnequalPrefixRows);
}

/// Upstream `prompt_radix_groups_test.zig:136`.
#[test]
fn a_store_with_no_checkpoint_keeps_pages_with_no_snapshot_slot_and_resumes_at_any_matched_page_edge()
 {
    let f = Fake::new();
    let mut s = open(&f, 16, 0, &PAGE_ONLY);
    assert!(s.on());
    let kept_prompt = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13];
    let mine = [0u32, 1, 2];
    f.take(&mine);
    let mut path = [0u32; 3];
    assert!(
        s.keep(
            &Query::of(&kept_prompt),
            12,
            std::ptr::null_mut(),
            &mine,
            &mut path
        )
        .held
    );
    assert_eq!(s.tree.as_ref().unwrap().snaps(), 0);
    for &id in &mine {
        f.restore(id);
    }
    // a prompt that diverges inside the kept node's third page resumes after
    // its second, adopting two pages
    let other = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 99, 99, 99, 99, 99];
    let mut adopt = Vec::new();
    let plan = s
        .begin(
            &Query::of(&other),
            14,
            &[],
            std::ptr::null_mut(),
            &mut adopt,
        )
        .unwrap();
    assert_eq!(plan.from, 8);
    assert_eq!(adopt, [0, 1]);
    assert_eq!(f.restored(), None); // nothing to restore
    for &id in &adopt {
        f.restore(id);
    }
    adopt.clear();
    // a prompt that ends inside it resumes at the last whole page that leaves
    // a token to prefill
    let short = [1u32, 2, 3, 4, 5, 6, 7];
    let plan2 = s
        .begin(&Query::of(&short), 7, &[], std::ptr::null_mut(), &mut adopt)
        .unwrap();
    assert_eq!(plan2.from, 4);
    assert_eq!(adopt, [0]);
    for &id in &adopt {
        f.restore(id);
    }
    s.deinit();
}

/// Upstream `prompt_radix_groups_test.zig:168`.
#[test]
fn a_store_with_no_checkpoint_frees_an_idle_leaf_to_keep_another_prompts_pages() {
    let f = Fake::new();
    let mut s = open(&f, 3, 0, &PAGE_ONLY);
    let a = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0];
    let mine = [0u32, 1, 2];
    f.take(&mine);
    let mut path = [0u32; 3];
    assert!(
        s.keep(&Query::of(&a), 12, std::ptr::null_mut(), &mine, &mut path)
            .held
    );
    for &id in &mine {
        f.restore(id);
    }
    let b = [7u32, 7, 7, 7, 7, 7, 7, 7, 0];
    let theirs = [5u32, 6];
    f.take(&theirs);
    let mut path2 = [0u32; 2];
    assert!(
        s.keep(&Query::of(&b), 8, std::ptr::null_mut(), &theirs, &mut path2)
            .held
    ); // room: the idle leaf of `a` went
    assert!(s.tree.as_ref().unwrap().held_pages() <= 3);
    for &id in &theirs {
        f.restore(id);
    }
    s.deinit();
}

/// Upstream `prompt_radix_groups_test.zig:187`.
#[test]
fn a_store_with_no_checkpoint_making_room_for_a_passs_marks_never_frees_the_path_that_pass_resumes()
{
    let f = Fake::new();
    let mut s = open(&f, 5, 0, &PAGE_ONLY);
    let a = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0];
    let mine = [0u32, 1, 2];
    f.take(&mine);
    let mut path = [0u32; 3];
    assert!(
        s.keep(&Query::of(&a), 12, std::ptr::null_mut(), &mine, &mut path)
            .held
    );
    for &id in &mine {
        f.restore(id); // the tree's alone: idle, and the oldest leaf
    }
    let b = [7u32, 7, 7, 7, 7, 7, 7, 7, 0];
    let theirs = [5u32, 6];
    f.take(&theirs);
    let mut path2 = [0u32; 2];
    assert!(
        s.keep(&Query::of(&b), 8, std::ptr::null_mut(), &theirs, &mut path2)
            .held
    );
    for &id in &theirs {
        f.restore(id); // a newer idle leaf: 5 pages held of 5
    }
    let longer = [
        1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21,
    ];
    let mut adopt = Vec::new();
    // its mark at 20 wants 2 more pages
    let plan = s
        .begin(
            &Query::of(&longer),
            21,
            &[],
            std::ptr::null_mut(),
            &mut adopt,
        )
        .unwrap();
    assert_eq!(plan.from, 12);
    assert_eq!(adopt, mine);
    for &id in &adopt {
        f.restore(id);
    }
    assert_eq!(f.refs(5), 0); // the newer leaf went instead
    s.deinit();
}
