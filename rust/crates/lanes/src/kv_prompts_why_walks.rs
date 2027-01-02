//! Paged-cache miss diagnostics: host walks mirrored from
//! `zig/src/core/kv_prompts_why_test.zig` (171 lines, 5 walks).
//!
//! The store reports its actual misses without changing the lookup, page
//! ownership or reply policy.
//!
//! Labelled adaptations: the store is `tensorfold_core::session_store::Store`
//! driven by the ported `RadixTree`; upstream's direct `why.refused(&s, q, at)`
//! records through a keep refused by its mismatched path length (the store
//! records every refused keep at its mark before touching the tree); the
//! tree's `gone` and counters are read through `RadixTree`'s `as_any`.

use crate::prompt_cache::{Rules, Saved, Snapshots, StoreError};
use crate::prompt_radix_make::Decl;
use crate::prompt_radix_tree::RadixTree;
use crate::why::{Reason, Why};
use std::cell::RefCell;
use std::rc::Rc;
use tensorfold_core::prompt_radix::{Identity, Pages, Query};
use tensorfold_core::session_pool::{Family, Layout, Pool};
use tensorfold_core::session_store::{Limits, Policy, Store};

const FAMS: [Family<'static>; 0] = [];

struct State {
    at: u32,
}

struct Inner {
    refs: [u64; 64],
    states: [u32; 32],
    count: usize,
    restored: Option<u32>,
    fail_save: bool,
    fail_restore: bool,
}

impl Default for Inner {
    fn default() -> Inner {
        Inner {
            refs: [0; 64],
            states: [0; 32],
            count: 0,
            restored: None,
            fail_save: false,
            fail_restore: false,
        }
    }
}

#[derive(Clone, Default)]
struct Fake(Rc<RefCell<Inner>>);

impl Fake {
    fn new() -> Fake {
        Fake::default()
    }
    fn fail_save(&self) {
        self.0.borrow_mut().fail_save = true;
    }
    fn fail_restore(&self) {
        self.0.borrow_mut().fail_restore = true;
    }
    /// One holder fewer on `id`: the stream ends its hold (`refs -= 1`).
    fn release(&self, id: u32) {
        self.0.borrow_mut().refs[id as usize] -= 1;
    }
}

struct FakeFamily(Fake);

impl Snapshots for FakeFamily {
    fn bytes(&self, _at: u32) -> u64 {
        4
    }
    fn save(&mut self, _owner: *mut core::ffi::c_void, at: u32) -> Result<Saved, StoreError> {
        let mut s = self.0.0.borrow_mut();
        if s.fail_save {
            return Err(StoreError::CopyFailed);
        }
        let i = s.count;
        s.states[i] = at;
        s.count += 1;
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
        4
    }
    fn retain(&mut self, id: u32) {
        self.0.0.borrow_mut().refs[id as usize] += 1;
    }
    fn release(&mut self, id: u32) {
        self.0.0.borrow_mut().refs[id as usize] -= 1;
    }
    fn holders(&self, id: u32) -> u32 {
        self.0.0.borrow().refs[id as usize] as u32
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

/// Upstream `Fake.store`: page 4, min gap 4, 64 pages and 16 snapshots.
fn store(f: &Fake) -> Store<'static> {
    let r = Rules {
        page: 4,
        lookahead: 0,
        min_gap: 4,
        min_prompt: 0,
        ..Rules::default()
    };
    let decl = Decl {
        specs: Vec::new(),
        hooks: None,
    };
    let tree = RadixTree::new(
        Box::new(FakeFamily(f.clone())),
        decl,
        r.page as usize,
        0,
        1,
        true,
    );
    let mut s = Store::new(pool(r), Policy::default())
        .with_radix(Box::new(tree))
        .with_radix_pages(Box::new(FakePages(f.clone())));
    s.rules = r;
    s.limit(Limits {
        pages: 64,
        snaps: 16,
    });
    s
}

fn sequence(n: usize) -> Vec<u32> {
    (1..=n as u32).collect()
}

/// Upstream `keep`: ids `0..at/4` and a path of the same length.
fn keep(s: &mut Store<'_>, q: &Query<'_>, at: u32) -> bool {
    let ids: Vec<u32> = (0..64).collect();
    let mut path = [0u32; 64];
    let n = at as usize / 4;
    s.keep(q, at, std::ptr::null_mut(), &ids[..n], &mut path[..n])
        .held
}

/// Upstream `begin` returning the plan's why account: the handed-out pages
/// are given back before returning (they were never adopted here).
fn begin(s: &mut Store<'_>, f: &Fake, q: &Query<'_>) -> Why {
    let mut adopt = Vec::new();
    let plan = s
        .begin(q, 0, &[], std::ptr::null_mut(), &mut adopt)
        .unwrap();
    for id in adopt {
        f.release(id);
    }
    plan.why
}

/// Upstream `why.refused(&s, q, at)`: records the cut as refused without a
/// keep. A keep refused by its mismatched path length reaches the same
/// recording before touching the tree.
fn refused(s: &mut Store<'_>, q: &Query<'_>, at: u32) {
    let _ = s.keep(q, at, std::ptr::null_mut(), &[], &mut []);
}

fn gone(s: &Store<'_>) -> crate::prompt_radix_why::Gone {
    s.tree
        .as_ref()
        .unwrap()
        .as_any()
        .downcast_ref::<RadixTree>()
        .unwrap()
        .tree
        .gone
}

/// Upstream `prompt_radix_groups_test`-style query key of the whole prompt.
fn key_of<'b>(q: &'b Query<'_>) -> tensorfold_core::prompt_radix::Key<'b> {
    q.key_of(q.key.len())
}

/// Upstream `kv_prompts_why_test.zig:70`.
#[test]
fn paged_miss_why_cold_none_prompt_changed_ends_inside_between_marks_and_read_only_diagnosis() {
    let f = Fake::new();
    let mut s = store(&f);
    let prompt = sequence(96);
    let q = Query::of(&prompt);
    assert_eq!(begin(&mut s, &f, &q).reason, Reason::Cold);
    assert!(keep(&mut s, &q, 48));
    let mut changed = prompt.clone();
    changed[88] = 500;
    assert_eq!(
        begin(&mut s, &f, &Query::of(&changed)).reason,
        Reason::PromptChanged
    );
    assert_eq!(
        begin(&mut s, &f, &Query::of(&prompt[..24])).reason,
        Reason::EndsInside
    );
    let _ = begin(&mut s, &f, &q);
    let longer = sequence(128);
    assert_eq!(
        begin(&mut s, &f, &Query::of(&longer)).reason,
        Reason::BetweenMarks
    );
    assert_eq!(
        begin(&mut s, &f, &Query::of(&prompt[..49])).reason,
        Reason::None
    );
    let before = s.tree.as_ref().unwrap().counts();
    let found = s.find_prompt(&q);
    let _ = s.diagnose(&q, found.as_ref().map_or(0, |hit| hit.at));
    assert_eq!(s.tree.as_ref().unwrap().counts(), before);
    assert_eq!(found.unwrap().at, s.find_prompt(&q).unwrap().at);
    s.deinit();
}

/// Upstream `kv_prompts_why_test.zig:92`.
#[test]
fn paged_miss_why_evicted_expired_not_kept_and_restore_failed_retain_their_real_causes() {
    let prompt = sequence(96);
    let q = Query::of(&prompt);
    let f = Fake::new();
    let mut s = store(&f);
    assert!(keep(&mut s, &q, 48));
    assert!(s.reclaim(64));
    assert_eq!(begin(&mut s, &f, &q).reason, Reason::Evicted);
    assert!(keep(&mut s, &q, 48));
    s.forget_prompt(&q, 48);
    assert_eq!(begin(&mut s, &f, &q).reason, Reason::Expired);
    assert!(keep(&mut s, &q, 48));
    let refused_fake = Fake::new();
    refused_fake.fail_save();
    let mut empty = store(&refused_fake);
    assert!(!keep(&mut empty, &q, 80));
    assert_eq!(begin(&mut empty, &refused_fake, &q).reason, Reason::NotKept);
    f.fail_restore();
    assert_eq!(
        begin(&mut s, &f, &Query::of(&prompt[..49])).reason,
        Reason::RestoreFailed
    );
    empty.deinit();
    s.deinit();
}

/// Upstream `kv_prompts_why_test.zig:113`.
#[test]
fn paged_miss_why_bounded_removal_history_includes_namespace_salt_and_image_identity() {
    let prompt = sequence(96);
    let mut q = Query::of(&prompt);
    let f = Fake::new();
    let mut s = store(&f);
    refused(&mut s, &q, 48);
    let mut g = gone(&s);
    assert!(g.match_key(&key_of(&q), 0).is_some());
    q.salt = Some(0);
    assert!(g.match_key(&key_of(&q), 0).is_none());
    q.salt = None;
    q.namespace = 1;
    assert!(g.match_key(&key_of(&q), 0).is_none());
    q.namespace = 0;
    q.images = &[Identity {
        at: 0,
        tokens: 4,
        gh: 1,
        gw: 1,
        hash: 7,
    }];
    assert!(g.match_key(&key_of(&q), 0).is_none());
    for i in 0..128u32 {
        g.note(u64::from(i + 1), 4, 4, Reason::Evicted);
    }
    assert_eq!(g.recs.len(), 64);
    s.deinit();
}

/// Upstream `kv_prompts_why_test.zig:135`.
#[test]
fn paged_miss_why_a_shorter_refused_mark_cannot_hide_a_deeper_live_mismatch() {
    let f = Fake::new();
    let mut s = store(&f);
    let prompt = sequence(96);
    refused(&mut s, &Query::of(&prompt), 48);
    assert!(keep(&mut s, &Query::of(&prompt), 80));
    let mut changed = prompt.clone();
    changed[70] = 500;
    let got = begin(&mut s, &f, &Query::of(&changed));
    assert_eq!(got.reason, Reason::PromptChanged);
    assert_eq!(got.shared, 70);
    s.deinit();
}

/// Upstream `kv_prompts_why_test.zig:149`.
#[test]
fn paged_miss_why_frame_row_and_chunk_identities_explain_refusals_and_clear_remembers_its_cause() {
    let prompt = sequence(96);
    let f = Fake::new();
    let mut s = store(&f);
    s.rules.planned = true;
    s.rules.grid = 8;
    assert!(keep(&mut s, &Query::of(&prompt), 48));
    let mut q = Query::of(&prompt);
    q.frame = 1;
    assert_eq!(begin(&mut s, &f, &q).reason, Reason::FrameChanged);
    q.frame = 0;
    q.namespace = 1;
    assert_eq!(begin(&mut s, &f, &q).reason, Reason::RowsChanged);
    q.namespace = 0;
    q.starts = &[40, 56];
    assert_eq!(begin(&mut s, &f, &q).reason, Reason::OffGrid);
    q.starts = &[];
    q.images = &[Identity {
        at: 0,
        tokens: 4,
        gh: 1,
        gw: 1,
        hash: 7,
    }];
    assert_eq!(begin(&mut s, &f, &q).reason, Reason::ImageChanged);
    let _ = s.clear();
    assert_eq!(
        begin(&mut s, &f, &Query::of(&prompt)).reason,
        Reason::Cleared
    );
    s.deinit();
}
