//! Counted host scheduling checks for family facts, with history-dependent
//! draws through a long zero-row interval.
//!
//! Port of `zig/src/core/lanes/shared_draft_check.zig` (138 lines): the
//! `Counted` backend wrapper (intercepting `draft` and `draft_capacity`), its
//! fresh-oracle smoke check, `run`, and the exported `check` gate. Upstream
//! ships no tests of its own; family backends call `check`. A focused
//! port-added walk exercises `check` (success and failure/control behavior)
//! and the Counted oracle parity.
//!
//! Labelled adaptations: upstream copies the fake target's backend vtable and
//! patches `draft`/`draft_capacity`; Rust has traits, so `Counted` forwards all
//! `Backend` methods to a shared `Rc<RefCell<Fake>>` and overrides those two.
//! The `Strict` harness target is generic over `Box<dyn Backend>` (upstream's
//! `Strict.inner` is already a `Backend` value). The fake target's private
//! lanes are read through the test-only `Fake::lane_for_test` seam.

mod harness;

use std::cell::RefCell;
use std::rc::Rc;

use harness::{FakeDrafter, Shared, Strict};
use tensorfold_lanes::backend::{
    Backend, DecideError, DraftRequest, Features, Feed, FixedClock, Piece, PoolStats, SwapHandle,
    Verified, Window,
};
use tensorfold_lanes::config::{Config, Cost, Model};
use tensorfold_lanes::drafter::Facts;
use tensorfold_lanes::drafted::Drafted;
use tensorfold_lanes::engine::Engine;
use tensorfold_lanes::fake::Fake;
use tensorfold_lanes::stream::{Spec, Stream};
use tensorfold_lanes::Error;

#[derive(Default)]
struct CountState {
    first: Option<usize>,
    proposals: usize,
    skipped: usize,
}

#[derive(Clone)]
struct Counted {
    target: Rc<RefCell<Fake>>,
    state: Rc<RefCell<CountState>>,
}

impl Counted {
    fn new() -> Counted {
        Counted {
            target: Rc::new(RefCell::new(Fake::new())),
            state: Rc::new(RefCell::new(CountState::default())),
        }
    }
}

impl Backend for Counted {
    fn prefill(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        self.target.borrow_mut().prefill(s)
    }

    fn first_masked(
        &mut self,
        s: *mut Stream<'_>,
        position: u64,
        mask: &[u32],
    ) -> Result<u64, Error> {
        self.target.borrow_mut().first_masked(s, position, mask)
    }

    fn read(&mut self, handle: u64) -> Result<u32, Error> {
        self.target.borrow_mut().read(handle)
    }

    fn keep(&mut self, windows: &[Window<'_>], paths: &[&[u32]]) -> Result<(), Error> {
        self.target.borrow_mut().keep(windows, paths)
    }

    fn proposal_draft(&mut self, requests: &[DraftRequest<'_, '_>]) -> Result<(), Error> {
        self.target.borrow_mut().proposal_draft(requests)
    }

    fn clear_proposals(&mut self, s: *mut Stream<'_>) {
        self.target.borrow_mut().clear_proposals(s);
    }

    fn reports_fill(&self) -> bool {
        self.target.borrow().reports_fill()
    }

    fn first_before_draft(&self) -> bool {
        self.target.borrow().first_before_draft()
    }

    fn defer_lone_draft(&self) -> bool {
        self.target.borrow().defer_lone_draft()
    }

    fn keep_full_lone(&self) -> bool {
        self.target.borrow().keep_full_lone()
    }

    fn penalties(&self) -> bool {
        self.target.borrow().penalties()
    }

    fn warm_images(&self) -> bool {
        self.target.borrow().warm_images()
    }

    fn has_prepare_features(&self) -> bool {
        self.target.borrow().has_prepare_features()
    }

    fn has_features(&self) -> bool {
        self.target.borrow().has_features()
    }

    fn has_cancel_prefill(&self) -> bool {
        self.target.borrow().has_cancel_prefill()
    }

    fn has_prefill_many(&self) -> bool {
        self.target.borrow().has_prefill_many()
    }

    fn has_proposal_draft(&self) -> bool {
        self.target.borrow().has_proposal_draft()
    }

    fn has_unspeculate(&self) -> bool {
        self.target.borrow().has_unspeculate()
    }

    fn has_probabilities(&self) -> bool {
        self.target.borrow().has_probabilities()
    }

    fn has_tree(&self) -> bool {
        self.target.borrow().has_tree()
    }

    fn has_alternatives(&self) -> bool {
        self.target.borrow().has_alternatives()
    }

    fn has_first_row(&self) -> bool {
        self.target.borrow().has_first_row()
    }

    fn has_first_masked(&self) -> bool {
        self.target.borrow().has_first_masked()
    }

    fn has_held(&self) -> bool {
        self.target.borrow().has_held()
    }

    fn has_fill_step(&self) -> bool {
        self.target.borrow().has_fill_step()
    }

    fn chunk_invariant(&self) -> bool {
        self.target.borrow().chunk_invariant()
    }

    fn unspeculate(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        self.target.borrow_mut().unspeculate(s)
    }

    fn probabilities(&mut self, s: *mut Stream<'_>, out: &mut [f64]) -> Result<bool, Error> {
        self.target.borrow_mut().probabilities(s, out)
    }

    fn tree(&mut self, s: *mut Stream<'_>) -> Result<Option<tensorfold_lanes::Held>, Error> {
        self.target.borrow_mut().tree(s)
    }

    fn alternatives(
        &mut self,
        s: *mut Stream<'_>,
        out: &mut [tensorfold_lanes::backend::Alternative],
    ) -> Result<usize, Error> {
        self.target.borrow_mut().alternatives(s, out)
    }

    fn prepare_features(&mut self, taps: &[u32]) -> Result<(), Error> {
        self.target.borrow_mut().prepare_features(taps)
    }

    fn features(
        &mut self,
        s: *mut Stream<'_>,
        taps: &[u32],
        start: u64,
        count: u32,
    ) -> Result<Features, Error> {
        self.target.borrow_mut().features(s, taps, start, count)
    }

    fn first_row(&mut self, s: *mut Stream<'_>) -> Result<tensorfold_engine::LogprobRow, Error> {
        self.target.borrow_mut().first_row(s)
    }

    fn has_grow(&self) -> bool {
        self.target.borrow().has_grow()
    }

    fn has_pieces_run(&self) -> bool {
        self.target.borrow().has_pieces_run()
    }

    fn has_finals(&self) -> bool {
        self.target.borrow().has_finals()
    }

    fn has_pieces(&self) -> bool {
        self.target.borrow().has_pieces()
    }

    fn has_join(&self) -> bool {
        self.target.borrow().has_join()
    }

    fn begin(&mut self, s: *mut Stream<'_>) -> Result<tensorfold_lanes::backend::Begun, Error> {
        self.target.borrow_mut().begin(s)
    }

    fn piece(
        &mut self,
        s: *mut Stream<'_>,
        start: u64,
        end: u64,
        save: bool,
    ) -> Result<(), Error> {
        self.target.borrow_mut().piece(s, start, end, save)
    }

    fn finish(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        self.target.borrow_mut().finish(s)
    }

    fn join(&mut self, s: *mut Stream<'_>) -> Result<bool, Error> {
        self.target.borrow_mut().join(s)
    }

    fn pieces(&mut self, list: &[Piece<'_>]) -> Result<(), Error> {
        self.target.borrow_mut().pieces(list)
    }

    fn finals(&mut self, streams: &[*mut Stream<'_>]) -> Result<(), Error> {
        self.target.borrow_mut().finals(streams)
    }

    fn has_preemption(&self) -> bool {
        self.target.borrow().has_preemption()
    }

    fn pool_stats(&mut self) -> PoolStats {
        self.target.borrow_mut().pool_stats()
    }

    fn stream_pages(&mut self, s: *mut Stream<'_>) -> u32 {
        self.target.borrow_mut().stream_pages(s)
    }

    fn evict_lane(&mut self, s: *mut Stream<'_>) -> Result<SwapHandle, Error> {
        self.target.borrow_mut().evict_lane(s)
    }

    fn restore_lane(&mut self, s: *mut Stream<'_>, swap: SwapHandle) -> Result<(), Error> {
        self.target.borrow_mut().restore_lane(s, swap)
    }

    fn drop_swap(&mut self, swap: SwapHandle) {
        self.target.borrow_mut().drop_swap(swap);
    }

    fn release(&mut self, s: *mut Stream<'_>) {
        self.target.borrow_mut().release(s);
    }

    fn prefill_step(
        &mut self,
        s: *mut Stream<'_>,
        max_rows: u32,
    ) -> Result<Option<bool>, Error> {
        self.target.borrow_mut().prefill_step(s, max_rows)
    }

    fn cancel_prefill(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        self.target.borrow_mut().cancel_prefill(s)
    }

    fn prefill_many(&mut self, ss: &[*mut Stream<'_>]) -> Result<bool, Error> {
        self.target.borrow_mut().prefill_many(ss)
    }

    fn many_rows(&self) -> u32 {
        self.target.borrow().many_rows()
    }

    fn grow(&mut self, w: Window<'_>) -> bool {
        self.target.borrow_mut().grow(w)
    }

    fn held(&mut self, s: *mut Stream<'_>) -> Result<bool, Error> {
        self.target.borrow_mut().held(s)
    }

    fn held_drafts(
        &mut self,
        s: *mut Stream<'_>,
        out: &mut [&mut [u32]],
    ) -> Result<bool, Error> {
        self.target.borrow_mut().held_drafts(s, out)
    }

    fn prompt_held(&mut self, s: *mut Stream<'_>) -> Option<u64> {
        self.target.borrow_mut().prompt_held(s)
    }

    fn embedding(&mut self, s: *mut Stream<'_>, out: &mut [f32]) -> Result<(), Error> {
        self.target.borrow_mut().embedding(s, out)
    }

    fn has_embedding(&self) -> bool {
        self.target.borrow().has_embedding()
    }

    fn readout_finish(&mut self, s: *mut Stream<'_>, out: &mut [u16]) -> Result<(), Error> {
        self.target.borrow_mut().readout_finish(s, out)
    }

    fn has_readout_finish(&self) -> bool {
        self.target.borrow().has_readout_finish()
    }

    fn score(
        &mut self,
        prompt: &[u32],
        labels: &[u32],
        logits: &mut [f64],
        mass: bool,
    ) -> Result<f64, Error> {
        self.target.borrow_mut().score(prompt, labels, logits, mass)
    }

    fn decide(
        &mut self,
        trunk: &[u32],
        branches: &[&[u32]],
        counts: &[usize],
        labels: &[u32],
        logits: &mut [f64],
    ) -> Result<(), DecideError> {
        self.target.borrow_mut().decide(trunk, branches, counts, labels, logits)
    }

    fn has_score(&self) -> bool {
        self.target.borrow().has_score()
    }

    fn has_decide(&self) -> bool {
        self.target.borrow().has_decide()
    }

    fn first(&mut self, s: *mut Stream<'_>, position: u64) -> Result<u64, Error> {
        self.target.borrow_mut().first(s, position)
    }

    fn queue(&mut self, s: *mut Stream<'_>, feed: Feed, position: u64) -> Result<u64, Error> {
        self.target.borrow_mut().queue(s, feed, position)
    }

    fn verify(&mut self, windows: &[Window<'_>], out: &mut [Verified<'_>]) -> Result<(), Error> {
        self.target.borrow_mut().verify(windows, out)
    }

    fn draft(&mut self, requests: &[DraftRequest<'_, '_>]) -> Result<(), Error> {
        for r in requests {
            let mut q = *r;
            let first = self.state.borrow().first;
            if Some(r.stream as usize) != first {
                q.depth = 0;
            }
            if Some(q.stream as usize) == first {
                if q.depth > 0 {
                    self.state.borrow_mut().proposals += 1;
                } else {
                    self.state.borrow_mut().skipped += 1;
                }
            }
            self.target.borrow_mut().draft(std::slice::from_ref(&q))?;
            if Some(q.stream as usize) == first && q.depth > 0 {
                let history: Vec<u32> = {
                    let f = self.target.borrow();
                    let l = f
                        .lane_for_test(q.stream)
                        .ok_or_else(|| Error::Backend("UnknownStream".into()))?;
                    let mut history = Vec::new();
                    if let Some(path) = q.rows {
                        history.extend_from_slice(&l.history[..l.base]);
                        for &row in path {
                            history.push(l.rows[row as usize]);
                        }
                    } else {
                        history.extend_from_slice(l.history);
                    }
                    history
                };
                // Safety: the caller passes a live stream under crate invariants.
                let sampling = unsafe { (*q.stream).sampling };
                let mut oracle = Stream::init(Spec {
                    id: "fresh-head",
                    prompt: &history,
                    max_new: 32,
                    sampling,
                    ..Spec::new("fresh-head", &history, 32)
                });
                let mut fresh = Fake::new();
                fresh.prefill(&mut oracle)?;
                let first = if let Some(feed) = q.first {
                    Some(Feed::Value(match feed {
                        Feed::Value(v) => v,
                        Feed::Handle(h) => self.target.borrow_mut().read(h)?,
                    }))
                } else {
                    Some(Feed::Value(q.follow[q.follow.len() - 1]))
                };
                let request = DraftRequest {
                    stream: &mut oracle as *mut Stream<'_>,
                    follow: q.follow,
                    first,
                    rows: None,
                    start: q.start,
                    position: q.position,
                    depth: q.depth,
                    early: q.early,
                    lanes: q.lanes,
                    ranks: q.ranks,
                    plan: q.plan,
                };
                fresh.draft(std::slice::from_ref(&request))?;
                let fresh_held = fresh
                    .lane_for_test(&oracle)
                    .map(|l| l.held.to_vec())
                    .unwrap_or_default();
                let original_held = self
                    .target
                    .borrow()
                    .lane_for_test(q.stream)
                    .map(|l| l.held.to_vec())
                    .unwrap_or_default();
                assert_eq!(fresh_held, original_held);
            }
        }
        Ok(())
    }

    fn has_draft_capacity(&self) -> bool {
        true
    }

    fn draft_capacity(&mut self, s: *mut Stream<'_>) -> u32 {
        if self.state.borrow().first == Some(s as usize) {
            4
        } else {
            0
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Result_ {
    wasted: usize,
    skipped: usize,
    resumed: bool,
}

struct RunOut {
    result: Result_,
    tokens: Vec<u32>,
}

/// Upstream's `run`: one engine step with `policy`, `external` and `drafts`
/// knobs, then the long peer skip, returning the wasted/skipped/resumed
/// counters and the reference stream's tokens.
#[allow(
    clippy::while_immutable_condition,
    reason = "Engine::step mutates the boxed stream through its raw stream pointer"
)]
fn run(
    policy: bool,
    external: bool,
    seed: Option<u64>,
    peers: bool,
    drafts: bool,
) -> Result<RunOut, Error> {
    let counted = Counted::new();
    let state = Rc::clone(&counted.state);
    let strict = Strict::with_inner(Box::new(counted.clone()));
    let head_shared = Shared::new(FakeDrafter::with_facts(Facts {
        depth: 4,
        step_ms: 0.0,
        plain_guard: false,
        batched: true,
        ..Facts::default()
    }));
    let head = head_shared.inner();
    let wrapped = Drafted::init(Box::new(strict), Box::new(head_shared))?;
    let costs: [Cost; 32] = std::array::from_fn(|i| {
        let r = i as u32 + 1;
        Cost {
            width: r,
            ms: if r <= 16 { 1.0 } else { 1000.0 },
        }
    });
    let mut m = Model {
        exact_width: 16,
        mtp: drafts,
        speculate: drafts,
        speculate_early: false,
        drafts: 4,
        draft_streams: true,
        allocate_shared_drafts: policy,
        window_costs: &costs,
        hidden_rows: true,
        batch_rows: 32,
        max_streams: 16,
        lone_copies: false,
        ..Model::default()
    };
    let mut wrapped = wrapped;
    if external {
        m = wrapped.facts(m);
        m.allocate_shared_drafts = policy;
    }
    let mut cfg = Config::new(&m, 16, 15)?;
    cfg.timed = false;
    let mut clock = FixedClock::default();
    let mut native = counted.clone();
    let backend: &mut dyn Backend = if external {
        &mut wrapped
    } else {
        &mut native
    };
    let mut e = Engine::init(&cfg, backend, &mut clock);
    let mut streams: Vec<Box<Stream<'_>>> = Vec::new();
    let count: usize = if peers { 16 } else { 1 };
    const PROMPT: [u32; 3] = [7, 13, 29];
    for i in 0..count {
        let max_new = if i == 0 { 260 } else { 180 };
        let sampling = seed.map(|v| tensorfold_lanes::Sampling {
            seed: v,
            temperature: 1.0,
            top_p: 0.95,
            ..tensorfold_lanes::Sampling::default()
        });
        let mut s = Box::new(Stream::init(Spec {
            id: "skip",
            prompt: &PROMPT,
            max_new,
            drafts,
            sampling,
            ..Spec::new("skip", &PROMPT, max_new)
        }));
        let ptr: *mut Stream<'_> = &mut *s;
        if i == 0 {
            state.borrow_mut().first = Some(ptr as usize);
        }
        streams.push(s);
        // Safety: the boxed stream is live and unmoved for the run.
        unsafe { e.add_stream(ptr) }?;
    }
    let holds = || head.borrow().holds as usize;
    let score_count = || head.borrow().proposed_absorbs;
    let proposals = || state.borrow().proposals;
    let before = if external { holds() } else { proposals() };
    let before_scores = score_count();
    e.step()?;
    if external && peers && drafts && policy {
        assert_eq!(before_scores, score_count());
    }
    let after = if external { holds() } else { proposals() };
    let wasted = after - before;
    if peers && drafts {
        assert_eq!(Some(0), streams[0].granted);
    }
    let paused = if external { holds() } else { proposals() };
    let mut skipped: usize = 0;
    if peers {
        while !streams[1].finished {
            e.step()?;
            let now = if external { holds() } else { proposals() };
            if now == paused {
                skipped += 1;
            }
        }
    }
    while e.active_count() > 0 {
        e.step()?;
    }
    for s in streams.iter().skip(1) {
        let emitted = s.emitted();
        assert_eq!(emitted, &streams[0].emitted()[..emitted.len()]);
    }
    let resumed = (if external { holds() } else { proposals() }) > paused;
    Ok(RunOut {
        result: Result_ {
            wasted,
            skipped,
            resumed,
        },
        tokens: streams[0].emitted().to_vec(),
    })
}

/// Upstream's `check`: the real family's policy must opt in; the control uses
/// the previous scheduling and must count unused proposals.
///
/// # Panics
/// Any assertion, engine or allocation failure.
pub fn check(model: Model<'_>, external: bool) {
    let head = Shared::new(FakeDrafter::default());
    let wrapped = Drafted::init(Box::new(Fake::new()), Box::new(head)).unwrap();
    let facts = if external { wrapped.facts(model) } else { model };
    assert!(facts.allocate_shared_drafts);
    for seed in [None, Some(1234u64)] {
        let old = run(false, external, seed, true, true).unwrap();
        let shared = run(facts.allocate_shared_drafts, external, seed, true, true).unwrap();
        let solo = run(true, external, seed, false, true).unwrap();
        let plain = run(true, false, seed, false, false).unwrap();
        assert!(old.result.wasted > 0);
        assert_eq!(0, shared.result.wasted);
        assert!(shared.result.skipped >= 128 && shared.result.resumed);
        assert_eq!(plain.tokens, old.tokens);
        assert_eq!(plain.tokens, shared.tokens);
        assert_eq!(plain.tokens, solo.tokens);
    }
}

/// Port-added: the exported family gate succeeds on the opted-in facts for
/// both the external drafter and the plain native backend.
#[test]
fn shared_draft_check_gate_opts_in_for_external_and_native_backends() {
    let costs: [Cost; 32] = std::array::from_fn(|i| {
        let r = i as u32 + 1;
        Cost {
            width: r,
            ms: if r <= 16 { 1.0 } else { 1000.0 },
        }
    });
    let model = Model {
        exact_width: 16,
        hidden_rows: true,
        batch_rows: 32,
        max_streams: 16,
        limit_shared_drafts: true,
        allocate_shared_drafts: true,
        window_costs: &costs,
        plain_guard: true,
        ..Model::default()
    };
    check(model, true);
    check(model, false);
}

/// Port-added: a model whose policy is off is refused by the gate's opt-in
/// assertion, and `Counted`'s oracle comparison holds for a real draft (the
/// `depth_capacity` override also reports 4 for the first stream only).
#[test]
fn shared_draft_check_requires_opt_in_and_counted_matches_fresh_oracle() {
    let costs: [Cost; 32] = std::array::from_fn(|i| {
        let r = i as u32 + 1;
        Cost {
            width: r,
            ms: if r <= 16 { 1.0 } else { 1000.0 },
        }
    });
    let refused = Model {
        exact_width: 16,
        hidden_rows: true,
        batch_rows: 32,
        max_streams: 16,
        limit_shared_drafts: true,
        allocate_shared_drafts: false,
        window_costs: &costs,
        ..Model::default()
    };
    let result = std::panic::catch_unwind(|| check(refused, false));
    assert!(result.is_err());

    // A one-stream run with drafts exercises Counted::draft's fresh-oracle
    // parity assertion on every positive-depth proposal.
    let out = run(true, false, Some(9), false, true).unwrap();
    assert!(!out.tokens.is_empty());
    let out_ext = run(true, true, Some(9), false, true).unwrap();
    assert_eq!(out.tokens, out_ext.tokens);
}
