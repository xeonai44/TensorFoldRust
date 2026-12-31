//! External proposal routing over the drafted wrapper: the routed plan rides
//! each hold, the router clears proposals first, pauses on an unmapped row
//! and resumes once sixteen covered commits pass, and absorb failures clear
//! both sides.
//!
//! Port of `zig/src/core/lanes/proposal_external_test.zig` (119 lines; 2
//! walks). Reuses `tests/harness` (`FakeDrafter`, `Shared`, `SharedBackend`).
//! Labelled adaptations: upstream's vtable-copy drafter (`hold_planned`,
//! `clear_proposals`) is a `Drafter` wrapper over the shared harness fake;
//! the service borrows a static test artifact (`Service<'static>`);
//! `target.backend().draftIn` is `Backend::draft_in`; upstream's direct lane
//! history `append` is `Fake::lane_push_for_test`. Production gaps this walk
//! exposed and closed: `Drafted` now carries the drafter's proposal service
//! (`Backend::proposal_head`/`has_proposal_draft`/`proposal_draft`/
//! `clear_proposals`), the engine routes drafts through `Backend::draft_in`,
//! `held_depth` follows `Stream.proposal_depth`, and `windows::plan` drops
//! held drafts when a routed request paused.

mod harness;

use std::cell::RefCell;
use std::rc::Rc;

use harness::{Fail, FakeDrafter, Shared, SharedBackend};
use tensorfold_engine::Sampling;
use tensorfold_lanes::Error;
use tensorfold_lanes::backend::{Backend, DraftRequest, Feed, FixedClock};
use tensorfold_lanes::config::{Config, Model};
use tensorfold_lanes::drafted::Drafted;
use tensorfold_lanes::drafter::{Absorb, Drafter, Facts, Hold};
use tensorfold_lanes::engine::Engine;
use tensorfold_lanes::fake::{self, Fake};
use tensorfold_lanes::proposal_head::{Artifact, Capabilities, Kind, Service};
use tensorfold_lanes::stream::{Spec, Stream};

const TAPS: [u32; 3] = [44, 47, 49];
const PROMPT16: [u32; 16] = [3; 16];

/// The test artifact: ids `[0, 3, 7]`, not legacy, fingerprint `1`, matching
/// the fake vocabulary (proposal_external_test.zig:9 ProposalFixture).
struct ProposalFixture;

static FIXTURE: ProposalFixture = ProposalFixture;

impl Artifact for ProposalFixture {
    fn ids(&self) -> &[u32] {
        &[0, 3, 7]
    }
    fn fingerprint(&self) -> [u8; 32] {
        [1; 32]
    }
    fn column(&self, id: u32) -> Option<usize> {
        self.ids().iter().position(|x| *x == id)
    }
    fn global(&self, at: usize) -> Option<u32> {
        self.ids().get(at).copied()
    }
    fn is_legacy(&self) -> bool {
        false
    }
    fn matches(&self, actual: &Self) -> bool {
        actual.vocab() == fake::VOCAB
    }
    fn vocab(&self) -> u32 {
        fake::VOCAB
    }
    fn hidden(&self) -> u32 {
        0
    }
    fn group(&self) -> u32 {
        0
    }
    fn format(&self) -> &str {
        "bf16"
    }
    fn scale_recipe(&self) -> &str {
        "none"
    }
}

/// The harness fake drafter with the upstream test's two vtable hooks: the
/// planned hold checks the routed plan is the compact subset plan, and clear
/// drops the stream's held drafts.
struct Proposed {
    head: Rc<RefCell<FakeDrafter>>,
    service: Service<'static>,
    planned_holds: Rc<std::cell::Cell<u32>>,
}

impl Drafter for Proposed {
    fn taps(&self) -> &[u32] {
        &TAPS
    }
    fn facts(&self) -> Facts<'_> {
        self.head.borrow().facts_static()
    }
    fn proposal_head(&self) -> Option<&Service<'static>> {
        Some(&self.service)
    }
    fn has_hold_planned(&self) -> bool {
        true
    }
    fn has_clear_proposals(&self) -> bool {
        true
    }
    fn open(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        self.head.borrow_mut().open(s)
    }
    fn absorb(&mut self, items: &[Absorb<'_, '_>]) -> Result<(), Error> {
        self.head.borrow_mut().absorb(items)
    }
    fn hold_legacy(&mut self, items: &[Hold<'_, '_>]) -> Result<(), Error> {
        self.head.borrow_mut().hold_legacy(items)
    }
    fn hold_planned(&mut self, items: &[Hold<'_, '_>]) -> Result<(), Error> {
        for it in items {
            let plan = it.plan.expect("a routed hold carries its plan");
            // SAFETY: the plan belongs to the service, read only.
            assert_eq!(unsafe { (*plan).kind }, Kind::Subset);
        }
        self.planned_holds
            .set(self.planned_holds.get() + items.len() as u32);
        self.head.borrow_mut().hold_legacy(items)
    }
    fn clear_proposals(&mut self, s: *mut Stream<'_>) {
        self.head.borrow_mut().clear_lane_held(s);
    }
    fn held(&mut self, streams: &[*mut Stream<'_>], out: &mut [&mut [u32]]) -> Result<(), Error> {
        self.head.borrow_mut().held(streams, out)
    }
    fn release(&mut self, s: *mut Stream<'_>) {
        self.head.borrow_mut().release(s);
    }
}

fn calibrated() -> Service<'static> {
    Service::calibrated(
        &FIXTURE,
        &FIXTURE,
        Capabilities {
            subset: true,
            full: false,
            ranks: 1,
        },
    )
    .unwrap()
}

fn proposed() -> (Rc<RefCell<FakeDrafter>>, Rc<std::cell::Cell<u32>>, Proposed) {
    let shared = Shared::new(FakeDrafter::default());
    let head = shared.inner();
    let planned = Rc::new(std::cell::Cell::new(0));
    let drafter = Proposed {
        head: head.clone(),
        service: calibrated(),
        planned_holds: planned.clone(),
    };
    (head, planned, drafter)
}

/// Upstream: `proposal_external_test.zig:39  test "proposal router: external
/// zero-depth fallback absorbs omitted target rows and resumes after sixteen
/// covered commits"`.
#[test]
fn external_zero_depth_fallback_absorbs_omitted_target_rows_and_resumes_after_sixteen_covered_commits()
 {
    let (head, planned, drafter) = proposed();
    let target = Rc::new(RefCell::new(Fake::new()));
    let mut wrapper =
        Drafted::init(Box::new(SharedBackend(target.clone())), Box::new(drafter)).unwrap();
    let mut s = Box::new(Stream::init(Spec {
        id: "external-proposal",
        eos: &[],
        ..Spec::new("external-proposal", &PROMPT16, 1000)
    }));
    // SAFETY: the boxed stream is live and unmoved until the release below.
    Backend::prefill(&mut wrapper, &mut *s).unwrap();
    let empty: [u32; 0] = [];
    let r = test_request(&mut *s, &empty, None, 16, 17);
    wrapper.draft_in(&[r]).unwrap();
    assert_eq!(head.borrow().holds, 1);
    assert_eq!(planned.get(), 1);
    assert!(target.borrow_mut().lane_push_for_test(&*s, 3));
    assert_eq!(s.commit(&[3], &[]).unwrap(), 1);
    assert_eq!(s.commit(&[9], &[]).unwrap(), 1);
    let row0 = [0u32];
    let followed9 = [9u32];
    let r = test_request(&mut *s, &followed9, Some(&row0), 16, 18);
    wrapper.draft_in(&[r]).unwrap();
    let paused_absorbs = head.borrow().absorbs;
    assert_eq!(head.borrow().holds, 1);
    assert_eq!(head.borrow().lane_held(&*s).unwrap().len(), 0);
    for j in 0..16usize {
        assert!(
            target
                .borrow_mut()
                .lane_push_for_test(&*s, if j == 0 { 9 } else { 3 })
        );
        assert_eq!(s.commit(&[3], &[]).unwrap(), 1);
        let followed3 = [3u32];
        let r = test_request(
            &mut *s,
            &followed3,
            Some(&row0),
            17 + j as u64,
            19 + j as u64,
        );
        wrapper.draft_in(&[r]).unwrap();
        assert_eq!(head.borrow().holds, if j == 15 { 2 } else { 1 });
    }
    assert_eq!(head.borrow().absorbs, paused_absorbs + 16);
    assert!(s.drafts);
    let target_history: Vec<u32> = target.borrow().lane_for_test(&*s).unwrap().history.to_vec();
    let inner_history = head.borrow().lane_history(&*s).unwrap();
    assert_eq!(target_history, inner_history);
    head.borrow_mut().fail = Fail::Absorb;
    let followed3 = [3u32];
    let r = DraftRequest {
        follow: &followed3,
        first: None,
        rows: Some(&row0),
        start: 32,
        position: 34,
        depth: 2,
        ..DraftRequest::new(&mut *s, &followed3, 32, 34, 2)
    };
    assert!(matches!(wrapper.draft_in(&[r]), Err(Error::Backend(_))));
    assert_eq!(head.borrow().lane_held(&*s).unwrap().len(), 0);
    // the 16-covered-commit resume made a planned hold
    assert_eq!(planned.get(), 2);
}

/// A depth-2 routed request; a rows-less request carries the first feed 3
/// (proposal_external_test.zig's `first = .{ .value = 3 }` literal).
fn test_request<'a, 's>(
    s: *mut Stream<'s>,
    follow: &'a [u32],
    rows: Option<&'a [u32]>,
    start: u64,
    position: u64,
) -> DraftRequest<'a, 's> {
    DraftRequest {
        follow,
        first: if rows.is_none() {
            Some(Feed::Value(3))
        } else {
            None
        },
        rows,
        start,
        position,
        depth: 2,
        ..DraftRequest::new(s, follow, start, position, 2)
    }
}

fn decoded_proposal(drafts: bool, sampling: Option<Sampling>) -> Vec<u32> {
    let (head, _planned, drafter) = proposed();
    let target = Rc::new(RefCell::new(Fake::new()));
    let mut wrapper =
        Drafted::init(Box::new(SharedBackend(target.clone())), Box::new(drafter)).unwrap();
    let cfg = {
        let m = wrapper.facts(Model {
            exact_width: 16,
            hidden_rows: true,
            ..Model::default()
        });
        Config::new(&m, 16, 15).unwrap()
    };
    let mut clock = FixedClock::default();
    let mut e = Engine::init(&cfg, &mut wrapper, &mut clock);
    let mut s = Box::new(Stream::init(Spec {
        id: "equality",
        eos: &[],
        drafts,
        sampling,
        ..Spec::new("equality", &PROMPT16, 40)
    }));
    // SAFETY: the boxed stream is live and unmoved until the engine releases it.
    unsafe { e.add_stream(&mut *s) }.unwrap();
    loop {
        e.step().unwrap();
        if s.finished {
            break;
        }
    }
    if drafts {
        assert!(head.borrow().live_rows > 0);
    }
    s.emitted().to_vec()
}

/// Upstream: `proposal_external_test.zig:98  test "proposal router:
/// absorb-only omitted target tokens equal plain greedy and keyed sampled
/// replies"`.
#[test]
fn absorb_only_omitted_target_tokens_equal_plain_greedy_and_keyed_sampled_replies() {
    for sampling in [
        None,
        Some(Sampling {
            seed: 1234,
            ..Sampling::default()
        }),
    ] {
        let plain = decoded_proposal(false, sampling);
        let routed = decoded_proposal(true, sampling);
        assert_eq!(plain, routed);
        assert_eq!(routed.len(), 40);
        assert!(routed.contains(&9) || routed.contains(&4) || routed[0] != 3);
    }
}
