//! Engine-backed batch-invariance runner over the fake target.
//!
//! Port of the engine half of `zig/src/core/lanes/invariance_fake.zig` (315
//! lines): the recording backend (`Recorder`), `naturalEos`, the dynamic-cohort
//! `FakeRunner`, and the two upstream walks at `:278` (dynamic cohorts) and
//! `:289` (planted mismatches, evidence gates and cohort shrinking). The
//! synthetic stand-ins in `lanes::invariance` stay as unit-level controls; this
//! file runs `invariance::check`/`check_plan` against the real lanes Engine,
//! Drafted-over-Recorder(Fake), FakeDrafter, SuffixLookup and fake kept-state
//! restores.
//!
//! Labelled adaptations: upstream's vtable-copy `Recorder` around `Fake` and
//! its two `Backend` handles (one owned by `Drafted`, one used by `Engine`)
//! become two cloned `Recorder` handles sharing `Rc<RefCell<Fake>>` and a
//! shared trace cell; `Runner` is the trait rather than a `gate` wrapper;
//! upstream test assertion errors map to `invariance::Error::Runner` or
//! test panics; and the prompt is boxed/leaked per stream so the stream's
//! lifetime covers the engine walk.

mod harness;

use std::cell::RefCell;
use std::rc::Rc;

use tensorfold_lanes::backend::{
    Backend, DecideError, DraftRequest, Features, Feed, FixedClock, Piece, PoolStats, SwapHandle,
    Verified, Window,
};
use tensorfold_lanes::config::Config;
use tensorfold_lanes::drafted::Drafted;
use tensorfold_lanes::drafter::Facts;
use tensorfold_lanes::engine::Engine;
use tensorfold_lanes::fake::{self, Fake};
use tensorfold_lanes::invariance::{
    self, Observation, Phase, Plan, Reason, Runner, Stop, FINISH_JOIN, MAX_STREAMS, NO_ROUND,
};
use tensorfold_lanes::invariance::Error as InvError;
use tensorfold_lanes::Error;
use tensorfold_lanes::proposer::{Params, SuffixLookup};
use tensorfold_lanes::stream::{Reuse, Spec, Stream};
use tensorfold_lanes::Sampling;

const P1: [u32; 11] = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5];
const IDS: [&str; MAX_STREAMS] = [
    "reference", "peer1", "peer2", "peer3", "peer4", "peer5", "peer6", "peer7",
];

#[derive(Default)]
struct Trace {
    positions: Vec<u64>,
    reference: Option<usize>,
    overlap: bool,
}

/// Upstream `Recorder`: a fake target whose `first`, `queue` and `verify`
/// calls for the reference stream record every drawn/accepted position.
#[derive(Clone)]
struct Recorder {
    target: Rc<RefCell<Fake>>,
    trace: Rc<RefCell<Trace>>,
}

impl Recorder {
    fn new() -> Recorder {
        Recorder {
            target: Rc::new(RefCell::new(Fake::new())),
            trace: Rc::new(RefCell::new(Trace::default())),
        }
    }
}

impl Backend for Recorder {
    fn prefill(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        self.target.borrow_mut().prefill(s)
    }

    fn first(&mut self, s: *mut Stream<'_>, position: u64) -> Result<u64, Error> {
        {
            let mut t = self.trace.borrow_mut();
            if t.reference == Some(s as usize) {
                t.positions.push(position);
            }
        }
        self.target.borrow_mut().first(s, position)
    }

    fn queue(&mut self, s: *mut Stream<'_>, feed: Feed, position: u64) -> Result<u64, Error> {
        {
            let mut t = self.trace.borrow_mut();
            if t.reference == Some(s as usize) {
                t.positions.push(position);
            }
        }
        self.target.borrow_mut().queue(s, feed, position)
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

    fn verify(&mut self, windows: &[Window<'_>], out: &mut [Verified<'_>]) -> Result<(), Error> {
        {
            let mut t = self.trace.borrow_mut();
            let mut has_reference = false;
            for w in windows {
                if t.reference == Some(w.stream as usize) {
                    has_reference = true;
                    for &position in w.positions {
                        t.positions.push(position);
                    }
                }
            }
            if has_reference && windows.len() > 1 {
                t.overlap = true;
            }
        }
        self.target.borrow_mut().verify(windows, out)
    }

    fn keep(&mut self, windows: &[Window<'_>], paths: &[&[u32]]) -> Result<(), Error> {
        self.target.borrow_mut().keep(windows, paths)
    }

    fn draft(&mut self, requests: &[DraftRequest<'_, '_>]) -> Result<(), Error> {
        self.target.borrow_mut().draft(requests)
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

    fn has_draft_capacity(&self) -> bool {
        self.target.borrow().has_draft_capacity()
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

    fn draft_capacity(&mut self, s: *mut Stream<'_>) -> u32 {
        self.target.borrow_mut().draft_capacity(s)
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
}

fn sampling_for(plan: &Plan, index: usize) -> Option<Sampling> {
    if !plan.keyed {
        return None;
    }
    Some(Sampling {
        seed: plan.seed.wrapping_add(index as u64),
        temperature: 1.0,
        top_p: 0.95,
        ..Sampling::default()
    })
}

fn natural_eos(plan: &Plan) -> u32 {
    let mut history: Vec<u32> = P1.to_vec();
    let mut emitted: Vec<u32> = Vec::with_capacity(24);
    for _ in 0..24 {
        let length = history.len();
        let token = fake::next(&history, sampling_for(plan, 0), length as u64);
        emitted.push(token);
        history.push(token);
    }
    for i in 14..emitted.len() {
        let unique = emitted[..i].iter().all(|&earlier| earlier != emitted[i]);
        if unique {
            return emitted[i];
        }
    }
    emitted[emitted.len() - 1]
}

fn mark_leaves(streams: &[Box<Stream<'_>>], leaves: &mut [u64], round: u64) {
    for (s, leave) in streams.iter().zip(leaves.iter_mut()) {
        if s.finished && *leave == NO_ROUND {
            *leave = round;
        }
    }
}

fn add_due<'a>(
    round: u64,
    e: &mut Engine<'a>,
    plan: &Plan,
    streams: &mut [Box<Stream<'a>>],
    joins: &mut [u64],
) -> Result<(), InvError> {
    for i in 0..streams.len() {
        if joins[i] != NO_ROUND {
            continue;
        }
        let wanted = plan.joins[i];
        let due = if wanted == FINISH_JOIN {
            streams[0].finished
        } else {
            round >= u64::from(wanted)
        };
        if due {
            joins[i] = round;
            let ptr: *mut Stream<'a> = &mut *streams[i];
            // Safety: the boxed stream is live and unmoved for the run.
            unsafe { e.add_stream(ptr) }.map_err(|e| InvError::Runner(e.to_string()))?;
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fault {
    None,
    Token,
    Rng,
    Reason,
    NoDraft,
    NoRestore,
    NoOverlap,
    NoJoin,
    BadBeforeJoin,
    EarlyLeave,
    TokenNonmonotonic,
}

struct FakeRunner {
    fault: Fault,
    last_cohort: u8,
    seen_cohorts: u16,
}

impl FakeRunner {
    fn apply_fault(&self, plan: &Plan, o: &mut Observation<'_>) {
        if plan.cohort == 1 {
            return;
        }
        match self.fault {
            Fault::None => {}
            Fault::Token => {
                if o.token_count > 0 {
                    o.tokens[0] = o.tokens[0].wrapping_add(1);
                }
            }
            Fault::Rng => {
                if o.rng_count > 0 {
                    o.rng_positions[o.rng_count - 1] =
                        o.rng_positions[o.rng_count - 1].wrapping_add(1);
                }
            }
            Fault::Reason => {
                o.reason = if o.reason == Reason::Stop {
                    Reason::Length
                } else {
                    Reason::Stop
                };
            }
            Fault::NoDraft => o.accepted = 0,
            Fault::NoRestore => o.cached = 0,
            Fault::NoOverlap => o.overlap = false,
            Fault::NoJoin => o.join_rounds[1] = NO_ROUND,
            Fault::BadBeforeJoin => o.join_rounds[0] = 0,
            Fault::EarlyLeave => o.leave_rounds[1] = 0,
            Fault::TokenNonmonotonic => {
                if plan.cohort != 4 && o.token_count > 0 {
                    o.tokens[0] = o.tokens[0].wrapping_add(1);
                }
            }
        }
    }
}

impl Runner for FakeRunner {
    fn run(&mut self, plan: Plan, out: &mut Observation<'_>) -> Result<(), InvError> {
        out.reset();
        self.last_cohort = plan.cohort;
        self.seen_cohorts |= 1u16 << plan.cohort;
        let recorder = Recorder::new();
        let target = Rc::clone(&recorder.target);
        let trace = Rc::clone(&recorder.trace);
        let mut engine_backend = recorder.clone();
        let head = harness::Shared::new(harness::FakeDrafter::with_facts(Facts {
            depth: 6,
            step_ms: 0.5,
            batched: true,
            ..Facts::default()
        }));
        let wrapped = Drafted::init(Box::new(recorder.clone()), Box::new(head))
            .map_err(|e| InvError::Runner(e.to_string()))?;
        let mut model = harness::base();
        model.gpu_tokens = false;
        model.lone_copies = false;
        if plan.drafts {
            model = wrapped.facts(model);
        }
        let mut cfg = Config::new(&model, 16, 15).map_err(|e| InvError::Runner(e.to_string()))?;
        cfg.timed = false;
        let mut clock = FixedClock::default();
        let n = plan.cohort as usize;
        let eos_token = [natural_eos(&plan)];
        let mut prompts: Vec<Vec<u32>> = Vec::with_capacity(n);
        for i in 0..n {
            let mut prompt = P1.to_vec();
            if i > 0 {
                prompt[0] = prompt[0].wrapping_add((i * 3) as u32);
            }
            prompts.push(prompt);
        }
        let mut streams: Vec<Box<Stream<'_>>> = Vec::with_capacity(n);
        let mut saved: Vec<Option<*mut Vec<u32>>> = vec![None; n];
        for i in 0..n {
            if plan.restore_at > 0 {
                let mut early = Stream::init(Spec::new(
                    "early",
                    &prompts[i][..plan.restore_at as usize],
                    1,
                ));
                target
                    .borrow_mut()
                    .prefill(&mut early)
                    .map_err(|e| InvError::Runner(e.to_string()))?;
                // Safety: the early stream is live and owned here; the saved
                // state is freed at the end of the run.
                let ptr = unsafe {
                    target
                        .borrow_mut()
                        .save_for_test(&mut early, plan.restore_at)
                }
                .map_err(|e| InvError::Runner(e.to_string()))?;
                saved[i] = Some(ptr);
                Backend::release(&mut *target.borrow_mut(), &mut early);
            }
            let limit = if i == 0 {
                plan.reference_max_new
            } else {
                plan.peer_max_new[i]
            };
            let proposer = SuffixLookup::new(Params {
                min_match: 4,
                ..Params::default()
            })
            .map_err(|e| InvError::Runner(e.to_string()))?;
            let eos: &[u32] = if i == 0 && plan.stop == Stop::Natural {
                &eos_token
            } else {
                &[]
            };
            let stream = Stream::init(Spec {
                id: IDS[i],
                prompt: &prompts[i],
                max_new: limit,
                eos,
                sampling: sampling_for(&plan, i),
                drafts: plan.drafts,
                proposer: Some(Box::new(proposer)),
                reuse: Reuse {
                    saved: saved[i].map_or(std::ptr::null_mut(), |p| p as *mut core::ffi::c_void),
                    at: plan.restore_at,
                    ..Reuse::default()
                },
                ..Spec::new(IDS[i], &prompts[i], limit)
            });
            streams.push(Box::new(stream));
        }
        trace.borrow_mut().reference = Some(&*streams[0] as *const Stream<'_> as usize);
        let mut joins = [NO_ROUND; MAX_STREAMS];
        let mut leaves = [NO_ROUND; MAX_STREAMS];
        let mut engine = Engine::init(&cfg, &mut engine_backend, &mut clock);
        let outcome: Result<(), InvError> = (|| {
            let mut round: u64 = 0;
            add_due(round, &mut engine, &plan, &mut streams, &mut joins)?;
            mark_leaves(&streams, &mut leaves, round);
            let mut complete = false;
            while round < 128 && !complete {
                complete = true;
                for i in 0..n {
                    complete = complete && joins[i] != NO_ROUND && leaves[i] != NO_ROUND;
                }
                if complete {
                    break;
                }
                let emitted_before = streams[0].emitted().len();
                let trace_before = trace.borrow().positions.len();
                engine.step().map_err(|e| InvError::Runner(e.to_string()))?;
                let committed = streams[0].emitted().len() - emitted_before;
                let kept = trace_before + committed;
                if trace.borrow().positions.len() < kept {
                    return Err(InvError::Runner("MissingCommittedPositions".into()));
                }
                // One verify window records accepted target positions before
                // tentative rejects; keep committed rows only.
                trace.borrow_mut().positions.truncate(kept);
                add_due(round + 1, &mut engine, &plan, &mut streams, &mut joins)?;
                mark_leaves(&streams, &mut leaves, round + 1);
                round += 1;
            }
            if !complete {
                return Err(InvError::Runner("ScheduleStalled".into()));
            }
            let emitted = streams[0].emitted();
            let trace_now = trace.borrow();
            if out.tokens.len() < emitted.len()
                || out.rng_positions.len() < trace_now.positions.len()
            {
                return Err(InvError::Runner("ObservationTooSmall".into()));
            }
            out.tokens[..emitted.len()].copy_from_slice(emitted);
            out.rng_positions[..trace_now.positions.len()]
                .copy_from_slice(&trace_now.positions);
            out.token_count = emitted.len();
            out.rng_count = trace_now.positions.len();
            out.finished = streams[0].finished;
            out.reason = streams[0].reason;
            out.accepted = streams[0].accepted;
            out.cached = streams[0].cached;
            out.overlap = trace_now.overlap;
            drop(trace_now);
            out.join_rounds = joins;
            out.leave_rounds = leaves;
            self.apply_fault(&plan, out);
            Ok(())
        })();
        // Deferred cleanup in upstream's reverse order: discard streams that
        // joined but did not finish, drop the engine, then the streams, then
        // the kept states.
        for i in 0..n {
            if joins[i] != NO_ROUND && !streams[i].finished {
                let ptr: *mut Stream<'_> = &mut *streams[i];
                // Safety: the boxed stream is live until streams drops below.
                unsafe { engine.discard(ptr) };
            }
        }
        drop(engine);
        drop(wrapped);
        drop(streams);
        for state in saved.into_iter().flatten() {
            // Safety: every saved pointer came from save_for_test above.
            unsafe {
                target.borrow_mut().drop_saved(state);
            }
        }
        outcome
    }
}

fn observation<'a>(tokens: &'a mut [u32], positions: &'a mut [u64]) -> Observation<'a> {
    Observation::new(tokens, positions)
}

fn expect_control(fault: Fault, plan: Plan, expected: InvError) {
    let mut tokens_a = [0u32; 64];
    let mut tokens_b = [0u32; 64];
    let mut positions_a = [0u64; 128];
    let mut positions_b = [0u64; 128];
    let mut solo = observation(&mut tokens_a, &mut positions_a);
    let mut batch = observation(&mut tokens_b, &mut positions_b);
    let mut runner = FakeRunner {
        fault,
        last_cohort: 0,
        seen_cohorts: 0,
    };
    assert_eq!(
        Err(expected),
        invariance::check_plan(&mut runner, plan, &mut solo, &mut batch)
    );
}

/// Upstream: `invariance_fake.zig:278  test "lane invariance: fake target
/// dynamic cohorts"`.
#[test]
fn lane_invariance_fake_target_dynamic_cohorts() {
    let mut tokens_a = [0u32; 64];
    let mut tokens_b = [0u32; 64];
    let mut positions_a = [0u64; 128];
    let mut positions_b = [0u64; 128];
    let mut solo = observation(&mut tokens_a, &mut positions_a);
    let mut batch = observation(&mut tokens_b, &mut positions_b);
    let mut runner = FakeRunner {
        fault: Fault::None,
        last_cohort: 0,
        seen_cohorts: 0,
    };
    invariance::check(&mut runner, &mut solo, &mut batch).expect("all plans");
}

/// Upstream: `invariance_fake.zig:289  test "lane invariance: planted
/// mismatches evidence and cohort shrinking"`.
#[test]
fn lane_invariance_planted_mismatches_evidence_and_cohort_shrinking() {
    let plain = invariance::make_plan(2, Phase::Before, false, true, false, Stop::Length);
    expect_control(Fault::Token, plain, InvError::TokenMismatch);
    expect_control(Fault::Rng, plain, InvError::RngPositionMismatch);
    expect_control(
        Fault::Rng,
        invariance::make_plan(2, Phase::Mid, true, true, false, Stop::Length),
        InvError::RngPositionMismatch,
    );
    expect_control(
        Fault::Reason,
        invariance::make_plan(2, Phase::Before, false, true, false, Stop::Natural),
        InvError::StopReasonMismatch,
    );
    expect_control(
        Fault::NoDraft,
        invariance::make_plan(2, Phase::Before, true, true, false, Stop::Length),
        InvError::MissingDraftAcceptance,
    );
    expect_control(
        Fault::NoRestore,
        invariance::make_plan(2, Phase::Before, false, true, true, Stop::Length),
        InvError::MissingPrefixRestoration,
    );
    expect_control(Fault::NoOverlap, plain, InvError::MissingObservedOverlap);
    expect_control(Fault::NoJoin, plain, InvError::MissingJoinLeaveEvidence);
    expect_control(Fault::BadBeforeJoin, plain, InvError::BeforeJoinWasNotObserved);
    expect_control(
        Fault::EarlyLeave,
        invariance::make_plan(2, Phase::Mid, false, true, false, Stop::Length),
        InvError::LeavePhaseMismatch,
    );

    let mut tokens_a = [0u32; 64];
    let mut tokens_b = [0u32; 64];
    let mut positions_a = [0u64; 128];
    let mut positions_b = [0u64; 128];
    let mut solo = observation(&mut tokens_a, &mut positions_a);
    let mut batch = observation(&mut tokens_b, &mut positions_b);
    let mut runner = FakeRunner {
        fault: Fault::TokenNonmonotonic,
        last_cohort: 0,
        seen_cohorts: 0,
    };
    let large = invariance::make_plan(8, Phase::Before, false, true, false, Stop::Length);
    assert_eq!(
        Err(InvError::TokenMismatch),
        invariance::check_plan(&mut runner, large, &mut solo, &mut batch)
    );
    assert_eq!(2, runner.last_cohort);
    let wanted = (1u16 << 8) | (1u16 << 2);
    assert_eq!(wanted, runner.seen_cohorts & wanted);
    assert_eq!(0, runner.seen_cohorts & (1u16 << 4));
}
