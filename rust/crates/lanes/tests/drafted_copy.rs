//! A drafter whose hold costs a pass of its own: no hold for a stream whose
//! next round is a copy.
//!
//! Port of `zig/src/core/lanes/drafted_copy_test.zig` (177 lines; 3 walks).
//! Reuses `tests/harness` (`FakeDrafter`, `Shared`, `SharedBackend`, `base`).
//! Labelled adaptations: the global Zig `Watch` statics become an
//! `Rc<RefCell<WatchState>>`; the copied vtable's `hold`/`verify` hooks become
//! `Drafter::hold_legacy` and a `WatchBackend` forwarding wrapper around
//! `&mut dyn Backend`; `KeepAll` and `Copier` implement the Rust `Trim`/
//! `Proposer` traits; the walk's `arena.reset` is omitted (the keep-all policy
//! never allocates from the arena).

mod harness;

use std::cell::RefCell;
use std::rc::Rc;

use harness::{FakeDrafter, Shared, SharedBackend};
use tensorfold_engine::Sampling;
use tensorfold_lanes::backend::{
    Alternative, Backend as DrafterBackend, Begun, DecideError, DraftRequest, Features, Feed,
    Piece, PoolStats, SwapHandle, Verified, Window,
};
use tensorfold_lanes::backend::FixedClock;
use tensorfold_lanes::config::{Config, Model};
use tensorfold_lanes::drafted::Drafted;
use tensorfold_lanes::drafter::{Absorb, Drafter, Facts, Hold};
use tensorfold_lanes::engine::Engine;
use tensorfold_lanes::fake::{self, Fake};
use tensorfold_lanes::proposer::Proposer;
use tensorfold_lanes::stream::{Held as StreamHeld, Spec, Stream};
use tensorfold_lanes::trim::{Choice, Commit, Trim, Window as TrimWindow};
use tensorfold_lanes::windows::{self, Kind, Plan};
use tensorfold_lanes::Error;

const TAPS: [u32; 3] = [44, 47, 49];

#[derive(Clone)]
struct WatchState {
    at: [Option<u64>; 4],
    streams: [Option<usize>; 4],
    wasted: u32,
    copies: u32,
    wide: u32,
}

impl WatchState {
    fn new() -> WatchState {
        WatchState {
            at: [None; 4],
            streams: [None; 4],
            wasted: 0,
            copies: 0,
            wide: 0,
        }
    }

    fn slot(&mut self, key: usize) -> usize {
        for (i, x) in self.streams.iter_mut().enumerate() {
            if x.is_none() || *x == Some(key) {
                *x = Some(key);
                return i;
            }
        }
        unreachable!()
    }

    fn hold(&mut self, items: &[Hold<'_, '_>]) {
        // a joining stream's first hold comes before its first token is read:
        // no copy can be foreseen for it
        for it in items {
            let slot = self.slot(it.stream as usize);
            // SAFETY: the hold's stream is live under the crate invariants.
            let emitted = unsafe { &*it.stream }.emitted().len();
            self.at[slot] = if emitted > 0 { Some(it.position) } else { None };
        }
    }

    fn verify(&mut self, windows: &[Window<'_>]) {
        for w in windows {
            if w.held == 0 && !w.tokens.is_empty() {
                self.copies += 1;
                if windows.len() >= 3 {
                    self.wide += 1;
                }
                let slot = self.slot(w.stream as usize);
                if self.at[slot] == Some(w.positions[0]) {
                    self.wasted += 1;
                }
            }
        }
    }
}

/// The fake drafter with `Watch.hold` around its hold.
struct WatchDrafter {
    inner: Shared,
    watch: Rc<RefCell<WatchState>>,
}

impl Drafter for WatchDrafter {
    fn taps(&self) -> &[u32] {
        &TAPS
    }
    fn facts(&self) -> Facts<'_> {
        self.inner.facts()
    }
    fn open(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        self.inner.open(s)
    }
    fn absorb(&mut self, items: &[Absorb<'_, '_>]) -> Result<(), Error> {
        self.inner.absorb(items)
    }
    fn hold_legacy(&mut self, items: &[Hold<'_, '_>]) -> Result<(), Error> {
        self.watch.borrow_mut().hold(items);
        self.inner.hold_legacy(items)
    }
    fn held(
        &mut self,
        streams: &[*mut Stream<'_>],
        out: &mut [&mut [u32]],
    ) -> Result<(), Error> {
        self.inner.held(streams, out)
    }
    fn release(&mut self, s: *mut Stream<'_>) {
        self.inner.release(s);
    }
    fn has_chances(&self) -> bool {
        self.inner.has_chances()
    }
    fn chances(&mut self, s: *mut Stream<'_>, out: &mut [f64]) -> Result<bool, Error> {
        self.inner.chances(s, out)
    }
}

/// The round loop's backend with `Watch.verify` before the wrapped backend.
struct WatchBackend<'a> {
    inner: &'a mut dyn DrafterBackend,
    watch: Rc<RefCell<WatchState>>,
}

impl DrafterBackend for WatchBackend<'_> {
    fn prefill(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        (*self.inner).prefill(s)
    }
    fn first(&mut self, s: *mut Stream<'_>, position: u64) -> Result<u64, Error> {
        (*self.inner).first(s, position)
    }
    fn first_masked(
        &mut self,
        s: *mut Stream<'_>,
        position: u64,
        mask: &[u32],
    ) -> Result<u64, Error> {
        (*self.inner).first_masked(s, position, mask)
    }
    fn first_row(&mut self, s: *mut Stream<'_>) -> Result<tensorfold_engine::LogprobRow, Error> {
        (*self.inner).first_row(s)
    }
    fn queue(
        &mut self,
        s: *mut Stream<'_>,
        feed: Feed,
        position: u64,
    ) -> Result<u64, Error> {
        (*self.inner).queue(s, feed, position)
    }
    fn read(&mut self, handle: u64) -> Result<u32, Error> {
        (*self.inner).read(handle)
    }
    fn verify(&mut self, windows: &[Window<'_>], out: &mut [Verified<'_>]) -> Result<(), Error> {
        self.watch.borrow_mut().verify(windows);
        (*self.inner).verify(windows, out)
    }
    fn keep(&mut self, windows: &[Window<'_>], paths: &[&[u32]]) -> Result<(), Error> {
        (*self.inner).keep(windows, paths)
    }
    fn draft(&mut self, requests: &[DraftRequest<'_, '_>]) -> Result<(), Error> {
        (*self.inner).draft(requests)
    }
    fn proposal_draft(&mut self, requests: &[DraftRequest<'_, '_>]) -> Result<(), Error> {
        (*self.inner).proposal_draft(requests)
    }
    fn clear_proposals(&mut self, s: *mut Stream<'_>) {
        (*self.inner).clear_proposals(s);
    }
    fn unspeculate(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        (*self.inner).unspeculate(s)
    }
    fn probabilities(&mut self, s: *mut Stream<'_>, out: &mut [f64]) -> Result<bool, Error> {
        (*self.inner).probabilities(s, out)
    }
    fn tree(&mut self, s: *mut Stream<'_>) -> Result<Option<StreamHeld>, Error> {
        (*self.inner).tree(s)
    }
    fn alternatives(
        &mut self,
        s: *mut Stream<'_>,
        out: &mut [Alternative],
    ) -> Result<usize, Error> {
        (*self.inner).alternatives(s, out)
    }
    fn prepare_features(&mut self, taps: &[u32]) -> Result<(), Error> {
        (*self.inner).prepare_features(taps)
    }
    fn features(
        &mut self,
        s: *mut Stream<'_>,
        taps: &[u32],
        start: u64,
        count: u32,
    ) -> Result<Features, Error> {
        (*self.inner).features(s, taps, start, count)
    }
    fn release(&mut self, s: *mut Stream<'_>) {
        (*self.inner).release(s);
    }
    fn prefill_step(&mut self, s: *mut Stream<'_>, max_rows: u32) -> Result<Option<bool>, Error> {
        (*self.inner).prefill_step(s, max_rows)
    }
    fn cancel_prefill(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        (*self.inner).cancel_prefill(s)
    }
    fn prefill_many(&mut self, ss: &[*mut Stream<'_>]) -> Result<bool, Error> {
        (*self.inner).prefill_many(ss)
    }
    fn many_rows(&self) -> u32 {
        (*self.inner).many_rows()
    }
    fn grow(&mut self, w: Window<'_>) -> bool {
        (*self.inner).grow(w)
    }
    fn draft_capacity(&mut self, s: *mut Stream<'_>) -> u32 {
        (*self.inner).draft_capacity(s)
    }
    fn held(&mut self, s: *mut Stream<'_>) -> Result<bool, Error> {
        (*self.inner).held(s)
    }
    fn held_drafts(&mut self, s: *mut Stream<'_>, out: &mut [&mut [u32]]) -> Result<bool, Error> {
        (*self.inner).held_drafts(s, out)
    }
    fn prompt_held(&mut self, s: *mut Stream<'_>) -> Option<u64> {
        (*self.inner).prompt_held(s)
    }
    fn embedding(&mut self, s: *mut Stream<'_>, out: &mut [f32]) -> Result<(), Error> {
        (*self.inner).embedding(s, out)
    }
    fn readout_finish(&mut self, s: *mut Stream<'_>, out: &mut [u16]) -> Result<(), Error> {
        (*self.inner).readout_finish(s, out)
    }
    fn score(
        &mut self,
        prompt: &[u32],
        labels: &[u32],
        logits: &mut [f64],
        mass: bool,
    ) -> Result<f64, Error> {
        (*self.inner).score(prompt, labels, logits, mass)
    }
    fn decide(
        &mut self,
        trunk: &[u32],
        branches: &[&[u32]],
        counts: &[usize],
        labels: &[u32],
        logits: &mut [f64],
    ) -> Result<(), DecideError> {
        (*self.inner).decide(trunk, branches, counts, labels, logits)
    }
    fn begin(&mut self, s: *mut Stream<'_>) -> Result<Begun, Error> {
        (*self.inner).begin(s)
    }
    fn piece(
        &mut self,
        s: *mut Stream<'_>,
        start: u64,
        end: u64,
        save: bool,
    ) -> Result<(), Error> {
        (*self.inner).piece(s, start, end, save)
    }
    fn finish(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        (*self.inner).finish(s)
    }
    fn join(&mut self, s: *mut Stream<'_>) -> Result<bool, Error> {
        (*self.inner).join(s)
    }
    fn pieces(&mut self, list: &[Piece<'_>]) -> Result<(), Error> {
        (*self.inner).pieces(list)
    }
    fn finals(&mut self, streams: &[*mut Stream<'_>]) -> Result<(), Error> {
        (*self.inner).finals(streams)
    }
    fn pool_stats(&mut self) -> PoolStats {
        (*self.inner).pool_stats()
    }
    fn stream_pages(&mut self, s: *mut Stream<'_>) -> u32 {
        (*self.inner).stream_pages(s)
    }
    fn evict_lane(&mut self, s: *mut Stream<'_>) -> Result<SwapHandle, Error> {
        (*self.inner).evict_lane(s)
    }
    fn restore_lane(&mut self, s: *mut Stream<'_>, swap: SwapHandle) -> Result<(), Error> {
        (*self.inner).restore_lane(s, swap)
    }
    fn drop_swap(&mut self, swap: SwapHandle) {
        (*self.inner).drop_swap(swap);
    }
    fn first_before_draft(&self) -> bool {
        (*self.inner).first_before_draft()
    }
    fn defer_lone_draft(&self) -> bool {
        (*self.inner).defer_lone_draft()
    }
    fn keep_full_lone(&self) -> bool {
        (*self.inner).keep_full_lone()
    }
    fn penalties(&self) -> bool {
        (*self.inner).penalties()
    }
    fn warm_images(&self) -> bool {
        (*self.inner).warm_images()
    }
    fn has_prepare_features(&self) -> bool {
        (*self.inner).has_prepare_features()
    }
    fn has_features(&self) -> bool {
        (*self.inner).has_features()
    }
    fn has_cancel_prefill(&self) -> bool {
        (*self.inner).has_cancel_prefill()
    }
    fn has_prefill_many(&self) -> bool {
        (*self.inner).has_prefill_many()
    }
    fn has_draft_capacity(&self) -> bool {
        (*self.inner).has_draft_capacity()
    }
    fn has_proposal_draft(&self) -> bool {
        (*self.inner).has_proposal_draft()
    }
    fn has_unspeculate(&self) -> bool {
        (*self.inner).has_unspeculate()
    }
    fn has_probabilities(&self) -> bool {
        (*self.inner).has_probabilities()
    }
    fn has_tree(&self) -> bool {
        (*self.inner).has_tree()
    }
    fn has_alternatives(&self) -> bool {
        (*self.inner).has_alternatives()
    }
    fn has_first_row(&self) -> bool {
        (*self.inner).has_first_row()
    }
    fn has_first_masked(&self) -> bool {
        (*self.inner).has_first_masked()
    }
    fn has_held(&self) -> bool {
        (*self.inner).has_held()
    }
    fn has_fill_step(&self) -> bool {
        (*self.inner).has_fill_step()
    }
    fn chunk_invariant(&self) -> bool {
        (*self.inner).chunk_invariant()
    }
    fn reports_fill(&self) -> bool {
        (*self.inner).reports_fill()
    }
    fn has_grow(&self) -> bool {
        (*self.inner).has_grow()
    }
    fn has_pieces_run(&self) -> bool {
        (*self.inner).has_pieces_run()
    }
    fn has_finals(&self) -> bool {
        (*self.inner).has_finals()
    }
    fn has_pieces(&self) -> bool {
        (*self.inner).has_pieces()
    }
    fn has_join(&self) -> bool {
        (*self.inner).has_join()
    }
    fn has_preemption(&self) -> bool {
        (*self.inner).has_preemption()
    }
    fn has_embedding(&self) -> bool {
        (*self.inner).has_embedding()
    }
    fn has_readout_finish(&self) -> bool {
        (*self.inner).has_readout_finish()
    }
    fn has_score(&self) -> bool {
        (*self.inner).has_score()
    }
    fn has_decide(&self) -> bool {
        (*self.inner).has_decide()
    }
}

/// Copies the fake target's own continuation (it lands whole) whenever the
/// context's length is a multiple of three.
struct Copier {
    out: [u32; 3],
    matched: i64,
}

impl Proposer for Copier {
    fn propose(&mut self, context: &[u32], max_draft: i64) -> Result<&[u32], Error> {
        self.matched = 0;
        if context.len() % 3 != 0 || max_draft < 2 {
            return Ok(&[]);
        }
        let mut history = [0u32; 128];
        history[..context.len()].copy_from_slice(context);
        let n = 3usize.min(max_draft as usize);
        for k in 0..n {
            let t = fake::next(&history[..context.len() + k], None, 0);
            self.out[k] = t;
            history[context.len() + k] = t;
        }
        self.matched = 100;
        Ok(&self.out[..n])
    }

    fn last_match(&self) -> i64 {
        self.matched
    }

    fn observe(&mut self, _proposed: i64, _accepted: i64) {}
}

struct Run {
    tokens: Vec<Vec<u32>>,
    wasted: u32,
    copies: u32,
    wide: u32,
}

fn run(n: usize, drafts: bool, copy_first: bool, plain_streams: u32) -> Run {
    let watch = Rc::new(RefCell::new(WatchState::new()));
    let mut plain_backend = SharedBackend(Rc::new(RefCell::new(Fake::new())));
    let mut wrapped_backend = if drafts {
        let head = FakeDrafter::with_facts(Facts {
            depth: 4,
            step_ms: 0.5,
            batched: true,
            copy_first,
            ..Facts::default()
        });
        let shared = Shared::new(head);
        let drafter = WatchDrafter {
            inner: shared,
            watch: watch.clone(),
        };
        let target = SharedBackend(Rc::new(RefCell::new(Fake::new())));
        Some(SharedBackend(Rc::new(RefCell::new(
            Drafted::init(Box::new(target), Box::new(drafter)).unwrap(),
        ))))
    } else {
        None
    };
    let m = Model {
        exact_width: 16,
        gpu_tokens: true,
        hidden_rows: true,
        batch_rows: 32,
        max_streams: 4,
        plain_streams,
        ..Model::default()
    };
    let cfg = {
        let guard = wrapped_backend.as_ref().map(|w| w.0.borrow());
        let model = match &guard {
            Some(w) => w.facts(m),
            None => m,
        };
        Config::new(&model, 16, 15).unwrap()
    };
    let tokens = {
        let mut clock = FixedClock::default();
        let inner: &mut dyn DrafterBackend = match &mut wrapped_backend {
            Some(w) => w,
            None => &mut plain_backend,
        };
        let mut watch_backend = WatchBackend {
            inner,
            watch: watch.clone(),
        };
        let mut engine = Engine::init(&cfg, &mut watch_backend, &mut clock);
        let mut streams: Vec<Box<Stream<'_>>> = (0..n)
            .map(|i| {
                let mut spec = Spec::new("s", &harness::LONG[..12 + i], 40);
                spec.eos = &[96];
                spec.sampling = None::<Sampling>;
                spec.drafts = drafts;
                spec.proposer = Some(Box::new(Copier {
                    out: [0; 3],
                    matched: 0,
                }));
                Box::new(Stream::init(spec))
            })
            .collect();
        for s in &mut streams {
            let ptr = &mut **s as *mut Stream<'_>;
            // SAFETY: boxed, unmoved streams alive until the engine drops.
            unsafe { engine.add_stream(ptr) }.unwrap();
        }
        while engine.active_count() > 0 {
            engine.step().unwrap();
        }
        streams.iter().map(|s| s.emitted().to_vec()).collect()
    };
    let w = watch.borrow();
    Run {
        tokens,
        wasted: w.wasted,
        copies: w.copies,
        wide: w.wide,
    }
}

/// Upstream: `drafted_copy_test.zig:121  test "a copy ahead takes the round:
/// with copy_first no hold is asked for it, and replies equal one-token
/// decode"`.
#[test]
fn a_copy_ahead_takes_the_round_with_copy_first_no_hold_is_asked_for_it_and_replies_equal_one_token_decode() {
    for n in [1usize, 3] {
        let plain = run(n, false, false, 0);
        let before = run(n, true, false, 0);
        let after = run(n, true, true, 0);
        for i in 0..n {
            assert_eq!(plain.tokens[i], before.tokens[i]);
            assert_eq!(plain.tokens[i], after.tokens[i]);
        }
        assert!(before.copies > 0 && after.copies > 0);
        assert_eq!(0, after.wasted);
    }
}

/// Upstream: `drafted_copy_test.zig:135  test "plain_streams: rounds that wide
/// verify no copy, narrower ones still copy; replies equal one-token decode"`.
#[test]
fn plain_streams_rounds_that_wide_verify_no_copy_narrower_ones_still_copy() {
    let plain = run(3, false, false, 0);
    let wide = run(3, true, false, 3);
    let narrow = run(3, true, false, 4);
    for i in 0..3 {
        assert_eq!(plain.tokens[i], wide.tokens[i]);
        assert_eq!(plain.tokens[i], narrow.tokens[i]);
    }
    assert_eq!(0, wide.wide);
    assert!(narrow.wide > 0);
}

/// A row policy that keeps every window as planned (a family's trim in place of
/// the built-in allocation).
struct KeepAll;

impl Trim for KeepAll {
    fn choose(
        &mut self,
        _windows: &[TrimWindow],
        _alone: bool,
        _out: &mut [Choice],
    ) -> Result<(), Error> {
        Ok(())
    }
    fn commit(&mut self, _c: Commit<'_>) -> Result<(), Error> {
        Ok(())
    }
}

const COPIED: [u32; 7] = [5, 6, 7, 8, 9, 10, 11];

/// Upstream: `drafted_copy_test.zig:155  test "plain_streams: a family's row
/// policy keeps copies below the switch, and none from it on"`.
#[test]
fn plain_streams_a_familys_row_policy_keeps_copies_below_the_switch_and_none_from_it_on() {
    let cfg = Config::new(
        &Model {
            exact_width: 16,
            hidden_rows: true,
            batch_rows: 32,
            plain_streams: 3,
            ..Model::default()
        },
        16,
        15,
    )
    .unwrap();
    let mut target = Fake::new();
    let mut clock = FixedClock::default();
    let mut e = Engine::init(&cfg, &mut target, &mut clock);
    e.trim = Some(Box::new(KeepAll));
    let mut streams: Vec<Box<Stream<'_>>> = (0..3)
        .map(|_| Box::new(Stream::init(Spec::new("copied", &[1, 2], 64))))
        .collect();
    for n in [2usize, 3] {
        let mut plans: Vec<Plan<'_>> = streams[..n]
            .iter_mut()
            .map(|s| Plan {
                stream: &mut **s as *mut Stream<'_>,
                position: 2,
                kind: Kind::Copy,
                held: 0,
                cost_probe_rows: None,
                probe_rows: None,
                tokens: &COPIED,
                forced: &[],
                parents: None,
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
            })
            .collect();
        windows::allocate(&mut e, &mut plans).unwrap();
        for p in &plans {
            assert_eq!(if n < 3 { COPIED.len() } else { 0 }, p.count());
        }
    }
}
