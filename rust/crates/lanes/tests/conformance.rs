//! Host tests of the conformance ledger (docs/conformance-ledger.md): one output
//! and cache oracle, research rank 0.
//!
//! Port of `zig/src/core/lanes/conformance_test.zig` (181 lines, 5 walks at
//! `:85`, `:103`, `:117`, `:136`, `:157`). Labelled adaptations: Zig reaches the
//! fake target through `target.backend()` while the engine holds it; Rust's
//! `Engine` borrows `&mut dyn Backend`, so a `Peek` wrapper over
//! `Rc<RefCell<Fake>>` forwards every slot and lets the walk read the fake's lane
//! cache/digest between steps (same pattern as `tests/invariance_fake.rs`). The
//! digest uses the ported core Wyhash seed `0x2138` over the native-endian row
//! bytes, exactly `fake.zig:543`; the saved kept state is a boxed `Vec<u32>` (the
//! fake's `save_for_test` type) kept alive by the test, and `Stream` is boxed so
//! its address is stable for `add_stream`.

use std::cell::RefCell;
use std::ffi::c_void;
use std::rc::Rc;

use tensorfold_core::wyhash::Wyhash;
use tensorfold_lanes::accept;
use tensorfold_lanes::backend::{
    Alternative, Backend, Begun, DecideError, DraftRequest, Features, Feed, FixedClock, Piece,
    PoolStats, SwapHandle, Verified, Window,
};
use tensorfold_lanes::config::{Config, Cost, Model};
use tensorfold_lanes::engine::Engine;
use tensorfold_lanes::fake::{self, Fake};
use tensorfold_lanes::proposer::{Params, SuffixLookup};
use tensorfold_lanes::stream::{Reason, Reuse, Spec, Stream};
use tensorfold_lanes::windows::{self, Kind, Plan};
use tensorfold_lanes::Error;
use tensorfold_engine::LogprobRow;

const PROMPT: [u32; 20] = [
    3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3, 2, 3, 8, 4,
];
const KEYED: tensorfold_lanes::Sampling = tensorfold_lanes::Sampling {
    seed: 23,
    temperature: 1.0,
    top_k: 0,
    top_p: 0.9,
    min_p: 0.0,
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Shape {
    Plain,
    Chain,
    Tree,
}

#[derive(Clone, Copy)]
struct Opts {
    shape: Shape,
    repeat: bool,
    sampling: Option<tensorfold_lanes::Sampling>,
    resumed: bool,
    max_new: u32,
    eos: &'static [u32],
}

impl Default for Opts {
    fn default() -> Opts {
        Opts {
            shape: Shape::Plain,
            repeat: false,
            sampling: None,
            resumed: false,
            max_new: 48,
            eos: &[96],
        }
    }
}

/// The forwarding wrapper that keeps the fake readable between steps.
struct Peek {
    target: Rc<RefCell<Fake>>,
}

impl Backend for Peek {
    fn prefill(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        self.target.borrow_mut().prefill(s)
    }
    fn first(&mut self, s: *mut Stream<'_>, position: u64) -> Result<u64, Error> {
        self.target.borrow_mut().first(s, position)
    }
    fn first_masked(
        &mut self,
        s: *mut Stream<'_>,
        position: u64,
        mask: &[u32],
    ) -> Result<u64, Error> {
        self.target.borrow_mut().first_masked(s, position, mask)
    }
    fn queue(&mut self, s: *mut Stream<'_>, feed: Feed, position: u64) -> Result<u64, Error> {
        self.target.borrow_mut().queue(s, feed, position)
    }
    fn read(&mut self, handle: u64) -> Result<u32, Error> {
        self.target.borrow_mut().read(handle)
    }
    fn verify(&mut self, windows: &[Window<'_>], out: &mut [Verified<'_>]) -> Result<(), Error> {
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
        out: &mut [Alternative],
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
    fn first_row(&mut self, s: *mut Stream<'_>) -> Result<LogprobRow, Error> {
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
    fn begin(&mut self, s: *mut Stream<'_>) -> Result<Begun, Error> {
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
        self.target
            .borrow_mut()
            .decide(trunk, branches, counts, labels, logits)
    }
    fn has_score(&self) -> bool {
        self.target.borrow().has_score()
    }
    fn has_decide(&self) -> bool {
        self.target.borrow().has_decide()
    }
}

struct Run {
    tokens: Vec<u32>,
    reason: Reason,
    steps: usize,
    digests: Vec<u64>,
    drafted: u64,
    branch_rows: u64,
    cached: u32,
}

fn digest(rows: &[u32]) -> u64 {
    let mut bytes = Vec::with_capacity(rows.len() * 4);
    for row in rows {
        bytes.extend_from_slice(&row.to_ne_bytes());
    }
    Wyhash::hash(0x2138, &bytes)
}

/// One stream to its end, its cache after every step the fresh decode's (prompt,
/// committed, pending fed or not).
fn run(o: Opts) -> Result<Run, Error> {
    // A kept state after the prompt's first 5 tokens (fake.zig's seed).
    let mut saved: Box<Vec<u32>> = Box::new(PROMPT[..5].to_vec());
    let costs: Vec<Cost> = (1..17)
        .map(|w| Cost {
            width: w,
            ms: 5.0 + 0.8 * f64::from(w),
        })
        .collect();
    let head = o.shape != Shape::Plain;
    let mut cfg = Config::new(
        &Model {
            exact_width: 16,
            gpu_tokens: true,
            mtp: head,
            speculate: head,
            speculate_early: false,
            drafts: 4,
            window_costs: &costs,
            mtp_step_ms: 0.5,
            hidden_rows: true,
            batch_rows: 32,
            max_streams: 8,
            draft_streams: true,
            ..Model::default()
        },
        16,
        15,
    )?;
    if o.shape == Shape::Tree {
        cfg.fill_lanes = 9; // grafts beside the head's chain, as fill_test
    }
    let mut fake = Fake::new();
    fake.cycle_after = if o.repeat { Some(0) } else { None };
    fake.probe_prompt = PROMPT.len();
    fake.ranked = o.shape == Shape::Tree;
    let target = Rc::new(RefCell::new(fake));
    let mut peek = Peek {
        target: Rc::clone(&target),
    };
    let mut clock = FixedClock::default();
    let lookup = SuffixLookup::new(Params {
        min_match: 1000,
        ..Params::default()
    })?; // no copies: every draft is the head's or a graft
    let mut spec = Spec::new("c", &PROMPT, o.max_new);
    spec.eos = o.eos;
    spec.sampling = o.sampling;
    spec.drafts = head;
    spec.proposer = Some(Box::new(lookup));
    if o.resumed {
        spec.reuse = Reuse {
            saved: &mut *saved as *mut Vec<u32> as *mut c_void,
            at: 5,
            ..Reuse::default()
        };
    }
    let mut stream = Box::new(Stream::init(spec));
    let sp: *mut Stream<'_> = &mut *stream;
    let mut engine = Engine::init(&cfg, &mut peek, &mut clock);
    // Safety: the boxed stream is live until after the engine releases it.
    unsafe { engine.add_stream(sp)? };
    let mut digests: Vec<u64> = Vec::new();
    let mut steps: usize = 0;
    while engine.active_count() > 0 {
        engine.step()?;
        steps += 1;
        let rows: Option<Vec<u32>> = target
            .borrow()
            .lane_for_test(sp)
            .map(|lane| lane.history.to_vec());
        if let Some(rows) = rows {
            let fresh = &stream.context;
            assert!(rows.len() == fresh.len() || rows.len() + 1 == fresh.len());
            assert_eq!(digest(&fresh[..rows.len()]), digest(&rows));
            digests.push(digest(&rows));
        }
    }
    Ok(Run {
        tokens: stream.emitted().to_vec(),
        reason: stream.reason,
        steps,
        digests,
        drafted: stream.drafted,
        branch_rows: stream.branch_rows,
        cached: stream.cached,
    })
}

/// fake.next's one-token decode after the prompt: the reference every drafted
/// shape must equal.
fn decode(o: Opts) -> Vec<u32> {
    let mut h = PROMPT.to_vec();
    while h.len() - PROMPT.len() < o.max_new as usize {
        let t = fake::next(&h, o.sampling, h.len() as u64);
        h.push(t);
        if o.eos.contains(&t) {
            break;
        }
    }
    h[PROMPT.len()..].to_vec()
}

#[test]
fn fresh_and_resumed_serial_decode_emit_the_same_tokens_and_hold_the_same_cache_every_round() {
    for shape in [Shape::Plain, Shape::Chain] {
        for sampling in [None, Some(KEYED)] {
            let fresh = run(Opts {
                shape,
                sampling,
                ..Opts::default()
            })
            .unwrap();
            let resumed = run(Opts {
                shape,
                sampling,
                resumed: true,
                ..Opts::default()
            })
            .unwrap();
            assert_eq!(fresh.cached, 0);
            assert_eq!(resumed.cached, 5);
            assert_eq!(fresh.tokens, resumed.tokens);
            assert_eq!(fresh.reason, resumed.reason);
            // one-token rounds: the resumed cache is the fresh one at every step, not only at the end
            if shape == Shape::Plain {
                assert_eq!(fresh.digests, resumed.digests);
            }
            let want = decode(Opts {
                sampling,
                ..Opts::default()
            });
            assert_eq!(fresh.tokens, want);
        }
    }
}

#[test]
fn tree_windows_commit_the_plain_decodes_tokens_and_rejected_rows_never_stay_in_the_cache() {
    let plain = run(Opts {
        repeat: true,
        ..Opts::default()
    })
    .unwrap();
    for shape in [Shape::Chain, Shape::Tree] {
        for resumed in [false, true] {
            let got = run(Opts {
                shape,
                repeat: true,
                resumed,
                ..Opts::default()
            })
            .unwrap();
            assert_eq!(plain.tokens, got.tokens);
            assert_eq!(plain.reason, got.reason);
            assert!(got.drafted > 0);
            if shape == Shape::Tree {
                assert!(got.branch_rows > 0); // tree rows were verified, not chains alone
            }
        }
    }
}

#[test]
fn the_same_request_twice_greedy_and_keyed_emits_the_same_tokens_in_the_same_rounds() {
    for shape in [Shape::Plain, Shape::Chain, Shape::Tree] {
        for sampling in [None, Some(KEYED)] {
            let a = run(Opts {
                shape,
                repeat: shape == Shape::Tree,
                sampling,
                ..Opts::default()
            })
            .unwrap();
            let b = run(Opts {
                shape,
                repeat: shape == Shape::Tree,
                sampling,
                ..Opts::default()
            })
            .unwrap();
            assert_eq!(a.tokens, b.tokens);
            assert_eq!(a.steps, b.steps);
            assert_eq!(a.drafted, b.drafted);
            assert_eq!(a.digests, b.digests);
        }
    }
    // the key matters: a keyed reply is not the greedy one (else the keyed rows above pin nothing)
    let greedy = decode(Opts::default());
    let sampled = decode(Opts {
        sampling: Some(KEYED),
        ..Opts::default()
    });
    assert_ne!(greedy, sampled);
}

#[test]
fn eos_and_max_new_end_a_drafted_reply_where_the_plain_decode_ends_with_its_reason() {
    for sampling in [None, Some(KEYED)] {
        let long = decode(Opts {
            sampling,
            max_new: 48,
            eos: &[],
            ..Opts::default()
        });
        // an eos the plain decode reaches part way: the first token not seen before it
        let mut at: usize = 3;
        while long[..at].contains(&long[at]) {
            at += 1;
        }
        let eos = [long[at]];
        for shape in [Shape::Plain, Shape::Chain] {
            let stopped = run(Opts {
                shape,
                sampling,
                eos: Box::leak(Box::new(eos)) as &'static [u32],
                ..Opts::default()
            })
            .unwrap();
            assert_eq!(stopped.reason, Reason::Stop);
            assert_eq!(stopped.tokens, long[..=at].to_vec());
            let capped = run(Opts {
                shape,
                sampling,
                max_new: at as u32,
                eos: &[],
                ..Opts::default()
            })
            .unwrap();
            assert_eq!(capped.reason, Reason::Length);
            assert_eq!(capped.tokens, long[..at].to_vec());
        }
    }
}

#[test]
fn a_parent_at_or_after_its_child_is_refused_at_depths_and_windows_build_before_any_backend() {
    assert!(matches!(
        accept::depths(&[-1, 0, 2]),
        Err(Error::ParentAfterChild)
    )); // its own parent
    assert!(matches!(
        accept::depths(&[-1, 2, 0]),
        Err(Error::ParentAfterChild)
    )); // a later row's child
    let ds = accept::depths(&[-1, 0, 0, 1]).unwrap();
    assert_eq!(ds, vec![0, 1, 1, 2]);
    let cfg = Config::new(
        &Model {
            exact_width: 16,
            mtp: true,
            speculate: true,
            drafts: 4,
            ..Model::default()
        },
        16,
        15,
    )
    .unwrap();
    let mut target = Fake::new();
    let mut clock = FixedClock::default();
    let mut engine = Engine::init(&cfg, &mut target, &mut clock);
    let mut s = Box::new(Stream::init(Spec::new("p", &PROMPT, 8)));
    s.pending = Some(7);
    // drafts' parents (-1: the pending row): draft 0 under draft 1, a parent after its child
    let bad = Plan {
        stream: &mut *s as *mut Stream<'_>,
        position: PROMPT.len() as u64,
        kind: Kind::Head,
        held: 0,
        cost_probe_rows: None,
        probe_rows: None,
        tokens: &[11, 12],
        forced: &[],
        parents: Some(&[1, -1]),
        branch_from: 0,
        tried: false,
        recalled: false,
        lanes: None,
        masks: &[],
        context_copy: false,
        copy_trusted: false,
        deferred_copy: &[],
        grammar_from: 0,
        graft_recalled: &[],
    };
    assert!(matches!(
        windows::build(&mut engine, &bad, false),
        Err(Error::ParentAfterChild)
    ));
    let good = Plan {
        tokens: &[11, 12, 13],
        parents: Some(&[-1, -1, 0]),
        ..bad
    };
    let w = windows::build(&mut engine, &good, false).unwrap();
    assert_eq!(w.parents, Some(&[-1, 0, 0, 1][..]));
    assert_eq!(
        w.positions,
        &[
            PROMPT.len() as u64 + 1,
            PROMPT.len() as u64 + 2,
            PROMPT.len() as u64 + 2,
            PROMPT.len() as u64 + 3
        ][..]
    );
    drop(engine);
    assert_eq!(target.rounds(), 0); // nothing reached the backend
}
